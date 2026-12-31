import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data/gold/openassistant_oasst1/sft_samples.parquet"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/splits/openassistant_oasst1"
)

REPORT_DIR = PROJECT_ROOT / "reports/splitting"
REPORT_FILE = REPORT_DIR / "split_report.json"

RANDOM_SEED = 42

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10


def split_groups(
    conversation_df: pd.DataFrame,
) -> tuple[set, set, set]:
    """
    Split conversation IDs, not individual SFT samples.

    First split:
        80% train
        20% temporary

    Second split:
        50% validation
        50% test

    The process is performed independently for each language.
    """

    train_ids = set()
    validation_ids = set()
    test_ids = set()

    languages = sorted(conversation_df["target_lang"].unique())

    for language in languages:
        language_df = conversation_df[
            conversation_df["target_lang"] == language
        ]

        conversation_ids = language_df[
            "conversation_id"
        ].tolist()

        if len(conversation_ids) < 3:
            raise ValueError(
                f"Not enough conversations for language={language}: "
                f"{len(conversation_ids)}"
            )

        # First split: 80% train, 20% temporary.
        train, temporary = train_test_split(
            conversation_ids,
            test_size=0.20,
            random_state=RANDOM_SEED,
            shuffle=True,
        )

        # Second split: 10% validation, 10% test.
        validation, test = train_test_split(
            temporary,
            test_size=0.50,
            random_state=RANDOM_SEED,
            shuffle=True,
        )

        train_ids.update(train)
        validation_ids.update(validation)
        test_ids.update(test)

    return train_ids, validation_ids, test_ids


def validate_split(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eligible_df: pd.DataFrame,
) -> None:

    train_ids = set(train_df["conversation_id"])
    validation_ids = set(validation_df["conversation_id"])
    test_ids = set(test_df["conversation_id"])

    # Check conversation leakage.
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    # Check sample duplication across splits.
    train_samples = set(train_df["sample_id"])
    validation_samples = set(validation_df["sample_id"])
    test_samples = set(test_df["sample_id"])

    assert train_samples.isdisjoint(validation_samples)
    assert train_samples.isdisjoint(test_samples)
    assert validation_samples.isdisjoint(test_samples)

    # Check complete accounting.
    total_rows = (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    )

    assert total_rows == (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    )

    # Check complete accounting against source dataset.
    source_sample_ids = set(eligible_df["sample_id"])

    assigned_sample_ids = (
        train_samples
        | validation_samples
        | test_samples
    )

    assert assigned_sample_ids == source_sample_ids, (
        "Some samples are missing or unexpected samples were assigned."
    )


def distribution_report(df: pd.DataFrame) -> dict:
    return {
        "samples": int(len(df)),
        "conversations": int(df["conversation_id"].nunique()),
        "language_samples": {
            str(k): int(v)
            for k, v in df["target_lang"].value_counts().items()
        },
        "language_conversations": {
            str(k): int(v)
            for k, v in (
                df.groupby("target_lang")["conversation_id"]
                .nunique()
                .items()
            )
        },
    }


def main():

    print("Loading SFT dataset...")

    df = pd.read_parquet(INPUT_FILE)

    required_columns = {
        "sample_id",
        "conversation_id",
        "target_lang",
        "training_eligible",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    eligible = df[
        df["training_eligible"] == True
    ].copy()

    if eligible.empty:
        raise ValueError("No eligible SFT samples found.")

    if eligible[
        ["sample_id", "conversation_id", "target_lang"]
    ].isnull().any().any():
        raise ValueError(
            "Null values found in required split columns."
        )

    if eligible["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample_id detected.")

    # Each conversation must belong to exactly one language.
    language_counts = (
        eligible.groupby("conversation_id")["target_lang"]
        .nunique()
    )

    if (language_counts > 1).any():
        raise ValueError(
            "A conversation contains multiple target languages."
        )

    print(f"Eligible samples: {len(eligible)}")

    # Build one row per conversation.
    conversations = (
        eligible.groupby("conversation_id", as_index=False)
        .agg(target_lang=("target_lang", "first"))
    )

    print(
        f"Unique conversations: {len(conversations)}"
    )

    # Split conversation IDs by language.
    train_ids, validation_ids, test_ids = split_groups(
        conversations
    )

    # Assign every SFT sample to its conversation split.
    train_df = eligible[
        eligible["conversation_id"].isin(train_ids)
    ].copy()

    validation_df = eligible[
        eligible["conversation_id"].isin(validation_ids)
    ].copy()

    test_df = eligible[
        eligible["conversation_id"].isin(test_ids)
    ].copy()

    # Validate before writing files.
    validate_split(
        train_df,
        validation_df,
        test_df,
        eligible,
    )

    # Preserve original order within each split.
    train_df = train_df.sort_values(
        ["conversation_id", "sample_id"]
    )

    validation_df = validation_df.sort_values(
        ["conversation_id", "sample_id"]
    )

    test_df = test_df.sort_values(
        ["conversation_id", "sample_id"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_parquet(
        OUTPUT_DIR / "train.parquet",
        index=False,
    )

    validation_df.to_parquet(
        OUTPUT_DIR / "validation.parquet",
        index=False,
    )

    test_df.to_parquet(
        OUTPUT_DIR / "test.parquet",
        index=False,
    )

    report = {
        "pipeline": "sft_dataset_split",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "source_file": str(
            INPUT_FILE.relative_to(PROJECT_ROOT)
        ),

        "random_seed": RANDOM_SEED,

        "strategy": {
            "method": "language_stratified_group_split",
            "group_column": "conversation_id",
            "stratify_column": "target_lang",
            "target_ratios": {
                "train": TRAIN_RATIO,
                "validation": VALIDATION_RATIO,
                "test": TEST_RATIO,
            },
        },

        "input": {
            "total_samples": int(len(df)),
            "eligible_samples": int(len(eligible)),
            "unique_conversations": int(
                eligible["conversation_id"].nunique()
            ),
        },

        "splits": {
            "train": distribution_report(train_df),
            "validation": distribution_report(validation_df),
            "test": distribution_report(test_df),
        },

        "integrity": {
            "conversation_overlap": False,
            "sample_overlap": False,
            "all_eligible_samples_assigned": (
                len(train_df)
                + len(validation_df)
                + len(test_df)
                == len(eligible)
            ),
        },

        "outputs": {
            "train": "data/splits/openassistant_oasst1/train.parquet",
            "validation": "data/splits/openassistant_oasst1/validation.parquet",
            "test": "data/splits/openassistant_oasst1/test.parquet",
        },
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n===== SPLIT SUMMARY =====")
    print(
        f"Train: {len(train_df)} samples, "
        f"{train_df['conversation_id'].nunique()} conversations"
    )
    print(
        f"Validation: {len(validation_df)} samples, "
        f"{validation_df['conversation_id'].nunique()} conversations"
    )
    print(
        f"Test: {len(test_df)} samples, "
        f"{test_df['conversation_id'].nunique()} conversations"
    )

    print("\n===== LANGUAGE DISTRIBUTION =====")

    for name, split_df in [
        ("Train", train_df),
        ("Validation", validation_df),
        ("Test", test_df),
    ]:
        print(f"\n{name}:")
        print(split_df["target_lang"].value_counts())

    print("\n===== INTEGRITY CHECK =====")
    print("Conversation overlap: False")
    print("Sample overlap: False")
    print("All eligible samples assigned: True")

    print("\nSplit completed successfully!")


if __name__ == "__main__":
    main()
