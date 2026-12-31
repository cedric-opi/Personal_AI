import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data/gold/openassistant_oasst1/sft_samples.parquet"
)

REPORT_DIR = PROJECT_ROOT / "reports/conversation"
OUTPUT_FILE = REPORT_DIR / "sft_quality_audit.json"
DETAIL_FILE = REPORT_DIR / "sft_quality_details.parquet"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def parse_messages(value):
    """Safely parse JSON messages stored in Parquet."""

    if isinstance(value, list):
        return value

    if not isinstance(value, str):
        return []

    try:
        result = json.loads(value)
        return result if isinstance(result, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


def normalize_text(text):
    if not isinstance(text, str):
        return ""

    return re.sub(r"\s+", " ", text).strip()


def text_hash(text):
    normalized = normalize_text(text).casefold()

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def analyze_text(text):
    """Return diagnostic text-quality metrics."""

    if not isinstance(text, str):
        text = ""

    stripped = text.strip()

    char_count = len(stripped)
    word_count = len(stripped.split())

    flags = []

    if char_count == 0:
        flags.append("empty_text")

    elif char_count < 10:
        flags.append("very_short_text")

    if char_count > 10000:
        flags.append("very_long_text")

    # Detect excessive repeated characters.
    if char_count >= 20:
        repeated = re.search(
            r"(.)\1{9,}",
            stripped
        )

        if repeated:
            flags.append("long_repeated_character_sequence")

    # Detect unusually repetitive text blocks.
    words = stripped.split()

    if len(words) >= 20:
        word_counts = Counter(
            word.casefold() for word in words
        )

        most_common_count = (
            word_counts.most_common(1)[0][1]
        )

        if most_common_count / len(words) > 0.30:
            flags.append("high_word_repetition")

    # Diagnostic only: possible truncation indicators.
    if stripped.endswith(("...", "…")):
        flags.append("ends_with_ellipsis")

    if re.search(
        r"\b(comput|developm|inform|technolog)$",
        stripped,
        flags=re.IGNORECASE
    ):
        flags.append("possible_truncated_word")

    return {
        "char_count": char_count,
        "word_count": word_count,
        "flags": flags,
    }


def analyze_sample(row):

    sample_flags = []

    messages = parse_messages(row.get("messages"))
    prompt_messages = parse_messages(
        row.get("prompt_messages")
    )

    target = row.get("target_response", "")

    if not isinstance(target, str):
        target = ""

    # 1. Structure checks.
    if not messages:
        sample_flags.append("invalid_messages_json")

    roles = [
        message.get("role")
        for message in messages
    ]

    allowed_roles = {"user", "assistant"}

    if any(role not in allowed_roles for role in roles):
        sample_flags.append("unsupported_role")

    if roles and roles[0] != "user":
        sample_flags.append("conversation_not_starting_with_user")

    if roles and roles[-1] != "assistant":
        sample_flags.append("conversation_not_ending_with_assistant")

    # Check consecutive messages with the same role.
    same_role_pairs = []

    for index in range(1, len(roles)):
        if roles[index] == roles[index - 1]:
            same_role_pairs.append({
                "previous_index": index - 1,
                "current_index": index,
                "role": roles[index],
            })

    if same_role_pairs:
        sample_flags.append("consecutive_same_role")

    if not any(
        message.get("role") == "user"
        for message in prompt_messages
    ):
        sample_flags.append("missing_user_context")

    # 2. Target response checks.
    target_metrics = analyze_text(target)

    sample_flags.extend(
        target_metrics["flags"]
    )

    # 3. Prompt context checks.
    prompt_texts = [
        message.get("content", "")
        for message in prompt_messages
    ]

    invalid_prompt_messages = [
        message
        for message in prompt_messages
        if not isinstance(
            message.get("content"), str
        )
        or not message.get("content", "").strip()
    ]

    if invalid_prompt_messages:
        sample_flags.append("empty_prompt_message")

    prompt_char_count = sum(
        len(text)
        for text in prompt_texts
        if isinstance(text, str)
    )

    # 4. Language consistency.
    language_consistent = bool(
        row.get("language_consistent", False)
    )

    if not language_consistent:
        sample_flags.append("mixed_language_metadata")

    return {
        "sample_id": row.get("sample_id"),
        "conversation_id": row.get("conversation_id"),
        "target_lang": row.get("target_lang"),
        "message_count": len(messages),
        "prompt_message_count": len(prompt_messages),
        "prompt_char_count": prompt_char_count,
        "target_char_count": target_metrics["char_count"],
        "target_word_count": target_metrics["word_count"],
        "target_hash": text_hash(target),
        "flags": sample_flags,
        "flag_count": len(sample_flags),
        "same_role_pairs": same_role_pairs,
    }


def main():

    print("Starting SFT Quality Audit...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_parquet(INPUT_FILE)

    required_columns = {
        "sample_id",
        "conversation_id",
        "target_lang",
        "training_eligible",
        "prompt_messages",
        "target_response",
        "messages",
        "language_consistent",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    # Audit eligible samples only.
    eligible_df = df[
        df["training_eligible"].fillna(False)
    ].copy()

    print("Total SFT samples:", len(df))
    print("Eligible samples:", len(eligible_df))

    results = []

    for row in eligible_df.to_dict(orient="records"):
        results.append(analyze_sample(row))

    details = pd.DataFrame(results)

    # 5. Duplicate response analysis.
    duplicate_target_mask = details.duplicated(
        subset=["target_hash"],
        keep=False
    )

    duplicate_target_count = int(
        details["target_hash"].duplicated().sum()
    )

    # Count duplicate normalized target groups.
    duplicate_target_groups = int(
        details.loc[
            duplicate_target_mask,
            "target_hash"
        ].nunique()
    )

    # 6. Structural statistics.
    flag_counts = Counter()

    for flags in details["flags"]:
        flag_counts.update(flags)

    language_distribution = (
        eligible_df["target_lang"]
        .value_counts()
        .to_dict()
    )

    role_pair_count = int(
        flag_counts.get("consecutive_same_role", 0)
    )

    # 7. Length distribution.
    def describe(series):
        if series.empty:
            return {}

        return {
            "min": int(series.min()),
            "p25": float(series.quantile(0.25)),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "p75": float(series.quantile(0.75)),
            "p95": float(series.quantile(0.95)),
            "max": int(series.max()),
        }

    # 8. Sample-level summary.
    samples_with_flags = int(
        (details["flag_count"] > 0).sum()
    )

    clean_by_rules = int(
        (details["flag_count"] == 0).sum()
    )

    report = {
        "pipeline": "sft_quality_audit",
        "created_at": timestamp(),

        "input": {
            "source_file": str(
                INPUT_FILE.relative_to(PROJECT_ROOT)
            ),
            "total_sft_samples": len(df),
            "eligible_samples": len(eligible_df),
        },

        "structure": {
            "samples_with_flags": samples_with_flags,
            "samples_without_flags": clean_by_rules,
            "consecutive_same_role_samples": role_pair_count,
            "language_distribution": language_distribution,
        },

        "text_quality": {
            "target_character_length": describe(
                details["target_char_count"]
            ),
            "target_word_length": describe(
                details["target_word_count"]
            ),
            "prompt_character_length": describe(
                details["prompt_char_count"]
            ),
        },

        "duplicates": {
            "duplicate_target_samples_after_first": (
                duplicate_target_count
            ),
            "duplicate_target_groups": (
                duplicate_target_groups
            ),
        },

        "flag_counts": dict(flag_counts),

        "methodology": {
            "automatic_deletion": False,
            "note": (
                "Flags are diagnostic signals, not proof "
                "that a sample is bad. Manual review is "
                "required before filtering."
            ),
        },
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    details.to_parquet(
        DETAIL_FILE,
        index=False
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n===== SFT QUALITY AUDIT =====")

    print("Eligible samples:", len(eligible_df))
    print("Samples with flags:", samples_with_flags)
    print("Samples without flags:", clean_by_rules)

    print(
        "Consecutive same-role samples:",
        role_pair_count
    )

    print(
        "Duplicate target samples:",
        duplicate_target_count
    )

    print("\nFlag counts:")

    for flag, count in flag_counts.most_common():
        print(f"{flag}: {count}")

    print("\nTarget length:")
    print(describe(details["target_char_count"]))

    print("\nLanguage distribution:")
    print(language_distribution)

    print("\nAudit completed successfully!")


if __name__ == "__main__":
    main()
