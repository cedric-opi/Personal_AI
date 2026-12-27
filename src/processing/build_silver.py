
import hashlib
import json
import re
import unicodedata

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

BRONZE_FILE = (
    PROJECT_ROOT
    / "data/bronze/openassistant_oasst1/train.jsonl"
)

SILVER_DIR = (
    PROJECT_ROOT
    / "data/silver/openassistant_oasst1"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports/data_quality"
)

SILVER_FILE = SILVER_DIR / "train.parquet"
REPORT_FILE = REPORT_DIR / "train_quality_report.json"


ALLOWED_LANGUAGES = {"en", "vi"}

MIN_TEXT_LENGTH = 3
MAX_TEXT_LENGTH = 20000


def get_timestamp():
    return datetime.now(timezone.utc).isoformat()


def normalize_text(text):
    """
    Normalize Unicode and clean unnecessary whitespace.
    Preserve punctuation, Vietnamese accents and line breaks.
    """

    if not isinstance(text, str):
        return ""

    # Normalize Unicode.
    text = unicodedata.normalize("NFC", text)

    # Normalize line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove zero-width and other selected invisible characters.
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")

    # Remove control characters except newline and tab.
    text = "".join(
        char
        for char in text
        if char in "\n\t" or unicodedata.category(char)[0] != "C"
    )

    # Remove unnecessary spaces.
    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
    ]

    # Collapse excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))

    return text.strip()


def calculate_hash(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def calculate_quality_score(text, language):
    """
    Simple rule-based quality score.
    This is a heuristic, not an ML quality classifier.
    """

    score = 100
    flags = []

    if not text:
        return 0, ["empty_text"]

    if len(text) < MIN_TEXT_LENGTH:
        score -= 60
        flags.append("too_short")

    if len(text) > MAX_TEXT_LENGTH:
        score -= 40
        flags.append("too_long")

    # Detect suspiciously repetitive characters.
    if re.search(r"(.)\1{19,}", text):
        score -= 30
        flags.append("excessive_repeated_characters")

    if not language:
        score -= 30
        flags.append("missing_language")

    return max(score, 0), flags


def load_bronze_records():
    if not BRONZE_FILE.exists():
        raise FileNotFoundError(
            f"Bronze file not found: {BRONZE_FILE}"
        )

    records = []

    with BRONZE_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:
                print(
                    f"Invalid JSON at line {line_number}: {error}"
                )

    return records


def process_records(raw_records):

    accepted = []

    rejection_reasons = Counter()
    language_distribution = Counter()

    seen_ids = set()
    seen_content_hashes = set()

    duplicate_id_count = 0
    duplicate_content_count = 0

    for envelope in raw_records:

        record = envelope.get("record", {})

        message_id = record.get("message_id")
        language = record.get("lang")
        role = record.get("role")

        original_text = record.get("text", "")
        cleaned_text = normalize_text(original_text)

        # Language validation.
        if language not in ALLOWED_LANGUAGES:
            rejection_reasons["unsupported_language"] += 1
            continue

        # Required field validation.
        if not message_id:
            rejection_reasons["missing_message_id"] += 1
            continue

        if not role:
            rejection_reasons["missing_role"] += 1
            continue

        # Duplicate ID detection.
        if message_id in seen_ids:
            duplicate_id_count += 1
            rejection_reasons["duplicate_id"] += 1
            continue

        seen_ids.add(message_id)

        # Basic content validation.
        if not cleaned_text:
            rejection_reasons["empty_text"] += 1
            continue

        if len(cleaned_text) < MIN_TEXT_LENGTH:
            rejection_reasons["too_short"] += 1
            continue

        if len(cleaned_text) > MAX_TEXT_LENGTH:
            rejection_reasons["too_long"] += 1
            continue

        # Duplicate content detection.
        content_hash = calculate_hash(cleaned_text)

        is_duplicate_content = (
            content_hash in seen_content_hashes
        )

        if is_duplicate_content:
            duplicate_content_count += 1

        else:
            seen_content_hashes.add(content_hash)

        quality_score, quality_flags = (
            calculate_quality_score(
                cleaned_text,
                language
            )
        )

        # Reject records with low quality score.
        if quality_score < 50:
            rejection_reasons["low_quality"] += 1
            continue

        language_distribution[language] += 1

        # Preserve the original source record as JSON.
        row = {
            "message_id": message_id,
            "parent_id": record.get("parent_id"),
            "role": role,
            "lang": language,
            "text": cleaned_text,
            "text_hash": content_hash,
            "quality_score": quality_score,
            "quality_flags": quality_flags,
            "duplicate_content": is_duplicate_content,
            "source_id": envelope.get("source_id"),
            "source_repo": envelope.get("source_repo"),
            "license": envelope.get("license"),
            "ingested_at": envelope.get("ingested_at"),
            "record_json": json.dumps(
                record,
                ensure_ascii=False,
                default=str
            )
        }

        accepted.append(row)

    statistics = {
        "total_raw_records": len(raw_records),
        "total_accepted": len(accepted),
        "total_rejected": (
            len(raw_records) - len(accepted)
        ),
        "duplicate_id_count": duplicate_id_count,
        "duplicate_content_count": duplicate_content_count,
        "language_distribution": dict(
            language_distribution
        ),
        "rejection_reasons": dict(
            rejection_reasons
        )
    }

    return accepted, statistics


def save_silver(records):

    SILVER_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe = pd.DataFrame(records)

    dataframe.to_parquet(
        SILVER_FILE,
        index=False,
        engine="pyarrow"
    )

    return dataframe


def save_quality_report(statistics, dataframe):

    report = {
        "pipeline": "bronze_to_silver",
        "created_at": get_timestamp(),
        "source_file": str(
            BRONZE_FILE.relative_to(PROJECT_ROOT)
        ),
        "output_file": str(
            SILVER_FILE.relative_to(PROJECT_ROOT)
        ),
        **statistics,
        "quality_summary": {
            "average_quality_score": (
                round(
                    float(
                        dataframe["quality_score"].mean()
                    ),
                    2
                )
                if not dataframe.empty
                else 0
            ),
            "minimum_quality_score": (
                int(dataframe["quality_score"].min())
                if not dataframe.empty
                else 0
            ),
            "maximum_quality_score": (
                int(dataframe["quality_score"].max())
                if not dataframe.empty
                else 0
            )
        },
        "silver_file_size_bytes": (
            SILVER_FILE.stat().st_size
        )
    }

    with REPORT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    return report


def main():

    print("Starting Bronze -> Silver pipeline...")

    raw_records = load_bronze_records()

    print(f"Loaded {len(raw_records)} raw records")

    cleaned_records, statistics = process_records(
        raw_records
    )

    if not cleaned_records:
        raise ValueError(
            "No valid records found. Silver output was not created."
        )

    dataframe = save_silver(cleaned_records)

    report = save_quality_report(
        statistics,
        dataframe
    )

    print("\n===== PIPELINE SUMMARY =====")

    print(
        f"Raw records: "
        f"{report['total_raw_records']}"
    )

    print(
        f"Accepted: "
        f"{report['total_accepted']}"
    )

    print(
        f"Rejected: "
        f"{report['total_rejected']}"
    )

    print(
        f"Duplicate IDs: "
        f"{report['duplicate_id_count']}"
    )

    print(
        f"Duplicate content: "
        f"{report['duplicate_content_count']}"
    )

    print(
        f"Language distribution: "
        f"{report['language_distribution']}"
    )

    print(
        f"Rejection reasons: "
        f"{report['rejection_reasons']}"
    )

    print(f"\nSilver file: {SILVER_FILE}")
    print(f"Quality report: {REPORT_FILE}")

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
