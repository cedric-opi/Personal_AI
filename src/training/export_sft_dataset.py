import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = (
    PROJECT_ROOT
    / "data/splits/openassistant_oasst1"
)

SOURCE_FILE = (
    PROJECT_ROOT
    / "data/gold/openassistant_oasst1/sft_samples.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/training/openassistant_oasst1"
)

REPORT_FILE = OUTPUT_DIR / "export_manifest.json"

SPLITS = {
    "train": "train.parquet",
    "valid": "validation.parquet",
    "test": "test.parquet",
}

REQUIRED_COLUMNS = {
    "sample_id",
    "conversation_id",
    "target_lang",
    "prompt_messages",
    "target_response",
    "messages",
    "training_eligible",
}

ALLOWED_ROLES = {"user", "assistant"}


def parse_messages(value, field_name, sample_id):
    """Parse a JSON-serialized message list."""

    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {field_name}, sample={sample_id}"
            ) from exc

    if not isinstance(value, list) or not value:
        raise ValueError(
            f"{field_name} must be a non-empty list, "
            f"sample={sample_id}"
        )

    return value


def validate_messages(row):
    """Validate message structure and source consistency."""

    sample_id = row["sample_id"]

    messages = parse_messages(
        row["messages"],
        "messages",
        sample_id,
    )

    prompt_messages = parse_messages(
        row["prompt_messages"],
        "prompt_messages",
        sample_id,
    )

    target_response = row["target_response"]

    if not isinstance(target_response, str) or not target_response.strip():
        raise ValueError(
            f"Empty target_response, sample={sample_id}"
        )

    # Validate individual messages.
    for index, message in enumerate(messages):

        if not isinstance(message, dict):
            raise ValueError(
                f"Message must be a dictionary, "
                f"sample={sample_id}, index={index}"
            )

        role = message.get("role")
        content = message.get("content")

        if role not in ALLOWED_ROLES:
            raise ValueError(
                f"Unsupported role={role}, sample={sample_id}"
            )

        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"Empty or invalid message content, "
                f"sample={sample_id}, index={index}"
            )

    # The final message must be the assistant target.
    if messages[-1]["role"] != "assistant":
        raise ValueError(
            f"Last message is not assistant, sample={sample_id}"
        )

    if messages[-1]["content"] != target_response:
        raise ValueError(
            f"Target response mismatch, sample={sample_id}"
        )

    # All messages before the target must match prompt_messages.
    if messages[:-1] != prompt_messages:
        raise ValueError(
            f"Prompt messages mismatch, sample={sample_id}"
        )

    if not any(
        message["role"] == "user"
        for message in prompt_messages
    ):
        raise ValueError(
            f"No user context, sample={sample_id}"
        )

    # Validate role alternation.
    for previous, current in zip(messages, messages[1:]):
        if previous["role"] == current["role"]:
            raise ValueError(
                f"Consecutive same roles, sample={sample_id}"
            )

    return messages


def sha256_file(file_path):
    """Calculate SHA256 for an output file."""

    digest = hashlib.sha256()

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def export_split(name, df):
    """Export one split to MLX-LM chat JSONL."""

    output_file = OUTPUT_DIR / f"{name}.jsonl"

    language_counts = {}
    conversation_ids = set()
    sample_ids = set()

    with open(output_file, "w", encoding="utf-8") as f:

        for _, row in df.iterrows():

            messages = validate_messages(row)

            record = {
                "messages": messages,
                "sample_id": str(row["sample_id"]),
                "conversation_id": str(row["conversation_id"]),
                "target_lang": str(row["target_lang"]),
            }

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )

            language = str(row["target_lang"])

            language_counts[language] = (
                language_counts.get(language, 0) + 1
            )

            conversation_ids.add(str(row["conversation_id"]))
            sample_ids.add(str(row["sample_id"]))

    return {
        "file": str(output_file.relative_to(PROJECT_ROOT)),
        "samples": len(sample_ids),
        "conversations": len(conversation_ids),
        "language_distribution": language_counts,
        "size_bytes": output_file.stat().st_size,
        "sha256": sha256_file(output_file),
    }


def validate_split_integrity(split_dfs, source_df):
    """Check that splits partition the eligible source samples."""

    source_ids = set(source_df["sample_id"].astype(str))

    split_ids = {}

    for name, df in split_dfs.items():

        ids = df["sample_id"].astype(str)

        if ids.duplicated().any():
            raise ValueError(
                f"Duplicate sample_id found in {name}"
            )

        split_ids[name] = set(ids)

    # Check pairwise sample overlap.
    names = list(split_ids)

    for i in range(len(names)):
        for j in range(i + 1, len(names)):

            overlap = (
                split_ids[names[i]]
                & split_ids[names[j]]
            )

            if overlap:
                raise ValueError(
                    f"Sample overlap: {names[i]} and {names[j]}"
                )

    # Check conversation overlap.
    conversation_sets = {
        name: set(df["conversation_id"].astype(str))
        for name, df in split_dfs.items()
    }

    for i in range(len(names)):
        for j in range(i + 1, len(names)):

            overlap = (
                conversation_sets[names[i]]
                & conversation_sets[names[j]]
            )

            if overlap:
                raise ValueError(
                    f"Conversation overlap: "
                    f"{names[i]} and {names[j]}"
                )

    assigned_ids = set().union(*split_ids.values())

    missing_ids = source_ids - assigned_ids
    unexpected_ids = assigned_ids - source_ids

    if missing_ids:
        raise ValueError(
            f"Missing source samples: {len(missing_ids)}"
        )

    if unexpected_ids:
        raise ValueError(
            f"Unexpected samples: {len(unexpected_ids)}"
        )

    return {
        "sample_overlap": False,
        "conversation_overlap": False,
        "missing_source_samples": 0,
        "unexpected_samples": 0,
        "all_eligible_samples_exported": True,
    }


def main():

    print("Loading source SFT dataset...")

    source_df = pd.read_parquet(SOURCE_FILE)

    missing_columns = REQUIRED_COLUMNS - set(source_df.columns)

    if missing_columns:
        raise ValueError(
            f"Source is missing columns: {sorted(missing_columns)}"
        )

    eligible_source = source_df[
        source_df["training_eligible"] == True
    ].copy()

    split_dfs = {}

    for name, filename in SPLITS.items():

        file_path = SPLIT_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        df = pd.read_parquet(file_path)

        missing = REQUIRED_COLUMNS - set(df.columns)

        if missing:
            raise ValueError(
                f"{filename} is missing columns: {sorted(missing)}"
            )

        if not (df["training_eligible"] == True).all():
            raise ValueError(
                f"Non-eligible samples found in {filename}"
            )

        split_dfs[name] = df

    print("\n===== SPLIT INTEGRITY =====")

    integrity = validate_split_integrity(
        split_dfs,
        eligible_source,
    )

    for key, value in integrity.items():
        print(f"{key}: {value}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n===== EXPORTING JSONL =====")

    export_results = {}

    for name, df in split_dfs.items():

        print(f"\nExporting {name}...")

        result = export_split(name, df)
        export_results[name] = result

        print(f"Samples: {result['samples']}")
        print(f"Conversations: {result['conversations']}")
        print(f"Languages: {result['language_distribution']}")
        print(f"Size: {result['size_bytes']} bytes")

    # Verify output JSONL line counts and parseability.
    print("\n===== OUTPUT VALIDATION =====")

    for name, result in export_results.items():

        output_file = PROJECT_ROOT / result["file"]
        count = 0

        with open(output_file, "r", encoding="utf-8") as f:

            for line_number, line in enumerate(f, start=1):

                record = json.loads(line)

                if not isinstance(record.get("messages"), list):
                    raise ValueError(
                        f"Invalid messages at {name}:{line_number}"
                    )

                count += 1

        if count != result["samples"]:
            raise ValueError(
                f"Line count mismatch in {name}: "
                f"{count} != {result['samples']}"
            )

        print(f"{name}: {count} valid JSONL records")

    manifest = {
        "pipeline": "sft_dataset_export",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "source": str(
            SOURCE_FILE.relative_to(PROJECT_ROOT)
        ),

        "format": {
            "type": "jsonl",
            "schema": "mlx_lm_chat",
            "main_field": "messages",
            "metadata_fields": [
                "sample_id",
                "conversation_id",
                "target_lang",
            ],
        },

        "loss_masking": {
            "recommended": True,
            "mlx_lm_option": "--mask-prompt",
            "note": (
                "Apply during training so loss is computed "
                "on the final assistant response."
            ),
        },

        "integrity": integrity,
        "splits": export_results,
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            manifest,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n===== EXPORT COMPLETED =====")
    print(f"Manifest: {REPORT_FILE}")
    print("All splits exported and validated successfully!")


if __name__ == "__main__":
    main()
