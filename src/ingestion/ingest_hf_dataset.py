
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml 
from datasets import load_dataset

# 1. PROJECT CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"

BRONZE_PATH = PROJECT_ROOT / "data" / "bronze"

# 2. UTILITY FUNCTIONS

def get_timestamp():
    return datetime.now(timezone.utc).isoformat()


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)

# 3. DATA INGESTION

def ingest_dataset(source, max_records=None):

    source_id = source["source_id"]
    repo_id = source["repo_id"]
    split = source.get("split", "train")
    languages = set(source["languages"])
    revision = source.get("revision", "main")

    output_dir = BRONZE_PATH / source_id
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / f"{split}.jsonl"
    temp_file = output_dir / f"{split}.jsonl.tmp"
    manifest_file = output_dir / f"{split}.manifest.json"

    print("=" * 55)
    print("STARTING DATA INGESTION")
    print("=" * 55)

    print(f"Source: {source_id}")
    print(f"Repository: {repo_id}")
    print(f"Languages: {languages}")
    print(f"Split: {split}")

    # Load dataset in streaming mode

    dataset = load_dataset(
        repo_id,
        split=split,
        streaming=True,
        revision=revision
    )

    total_scanned = 0
    total_ingested = 0

    language_counts = Counter()
    seen_ids = set()
    duplicate_ids = 0

    started_at = get_timestamp()

    try:
        # Write records to temporary JSONL

        with open(temp_file, "w", encoding="utf-8") as file:

            for record in dataset:

                total_scanned += 1

                language = record.get("lang")

                if language not in languages:
                    continue

                if max_records and total_ingested >= max_records:
                    break

                message_id = record.get("message_id")

                if message_id:
                    if message_id in seen_ids:
                        duplicate_ids += 1

                    seen_ids.add(message_id)

                # Preserve original source record.
                output_record = {
                    "source_id": source_id,
                    "source_repo": repo_id,
                    "license": source["license"],
                    "ingested_at": started_at,
                    "record": dict(record)
                }

                file.write(
                    json.dumps(
                        output_record,
                        ensure_ascii=False,
                        default=str
                    ) + "\n"
                )

                total_ingested += 1
                language_counts[language] += 1

                if total_ingested % 10000 == 0:
                    print(
                        f"Ingested: {total_ingested:,} records"
                    )

        # Atomic replacement

        temp_file.replace(output_file)

    except Exception:
        if temp_file.exists():
            temp_file.unlink()
        raise

    # 4. GENERATE DATA MANIFEST

    finished_at = get_timestamp()

    manifest = {
        "source_id": source_id,
        "source_repo": repo_id,
        "revision": revision,
        "split": split,
        "license": source["license"],
        "languages": sorted(languages),
        "started_at": started_at,
        "finished_at": finished_at,
        "total_scanned": total_scanned,
        "total_ingested": total_ingested,
        "duplicate_ids": duplicate_ids,
        "language_distribution": dict(language_counts),
        "output_file": str(output_file.relative_to(PROJECT_ROOT)),
        "file_size_bytes": output_file.stat().st_size,
        "sha256": calculate_sha256(output_file)
    }

    with open(manifest_file, "w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=4
        )

    # 5. INGESTION SUMMARY

    print("\n" + "=" * 55)
    print("INGESTION COMPLETED")
    print("=" * 55)

    print(f"Scanned: {total_scanned:,}")
    print(f"Ingested: {total_ingested:,}")
    print(f"Duplicate IDs observed: {duplicate_ids}")
    print(f"Languages: {dict(language_counts)}")
    print(f"Output: {output_file}")
    print(f"Manifest: {manifest_file}")

    return manifest


# 6. MAIN

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source-id",
        default="openassistant_oasst1"
    )

    parser.add_argument(
        "--max-records",
        type=int,
        default=None
    )

    args = parser.parse_args()

    config = load_config()

    sources = config.get("sources", [])

    source = next(
        (
            item for item in sources
            if item["source_id"] == args.source_id
            and item.get("enabled", True)
        ),
        None
    )

    if source is None:
        raise ValueError(
            f"Enabled source not found: {args.source_id}"
        )

    ingest_dataset(
        source,
        max_records=args.max_records
    )


if __name__ == "__main__":
    main()
