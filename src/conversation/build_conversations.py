import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SILVER_FILE = (
    PROJECT_ROOT
    / "data/silver/openassistant_oasst1/train.parquet"
)

GOLD_DIR = (
    PROJECT_ROOT
    / "data/gold/openassistant_oasst1"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "reports/conversation"
)

OUTPUT_FILES = {
    "nodes": GOLD_DIR / "conversation_nodes.parquet",
    "edges": GOLD_DIR / "conversation_edges.parquet",
    "conversations": GOLD_DIR / "conversations.parquet",
    "paths": GOLD_DIR / "conversation_paths.parquet",
    "sft": GOLD_DIR / "sft_samples.parquet",
    "report": REPORT_DIR / "conversation_report.json",
    "unreachable": GOLD_DIR / "unreachable_nodes.parquet",
}


def get_timestamp():
    return datetime.now(timezone.utc).isoformat()


def make_path_id(message_ids):
    raw = "->".join(message_ids)

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()[:20]


def load_silver():
    if not SILVER_FILE.exists():
        raise FileNotFoundError(
            f"Silver file not found: {SILVER_FILE}"
        )

    df = pd.read_parquet(SILVER_FILE)

    required_columns = {
        "message_id",
        "parent_id",
        "role",
        "lang",
        "text",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if df["message_id"].isna().any():
        raise ValueError("Found null message_id values.")

    if df["message_id"].duplicated().any():
        raise ValueError("Found duplicate message_id values.")

    return df



def detect_cycles(parent_map, message_ids):
    """
    Detect actual cycles in a graph where each node
    has at most one parent.
    """

    completed = set()
    cycle_nodes = set()

    for start_id in message_ids:

        if start_id in completed:
            continue

        current_path = []
        path_positions = {}

        current_id = start_id

        while (
            current_id in parent_map
            and current_id not in completed
            and current_id not in path_positions
        ):

            path_positions[current_id] = len(current_path)
            current_path.append(current_id)

            parent_id = parent_map[current_id]

            # Reaching a root or missing parent terminates
            # this traversal. It is NOT a cycle.
            if parent_id not in message_ids:
                current_id = None
                break

            current_id = parent_id

        # A cycle exists only if traversal reaches a node
        # already visited in the current path.
        if (
            current_id is not None
            and current_id in path_positions
        ):

            cycle_start = path_positions[current_id]

            cycle_nodes.update(
                current_path[cycle_start:]
            )

        completed.update(current_path)

    return cycle_nodes



def reconstruct(df):

    records = df.to_dict(orient="records")

    node_map = {
        record["message_id"]: record
        for record in records
    }

    message_ids = set(node_map)

    parent_map = {
        record["message_id"]: record.get("parent_id")
        for record in records
    }

    children_map = defaultdict(list)

    roots = []
    edges = []

    missing_parent_count = 0

    for record in records:

        message_id = record["message_id"]
        parent_id = record.get("parent_id")

        if pd.isna(parent_id):
            roots.append(
                (message_id, "actual_root")
            )

        elif parent_id not in message_ids:

            missing_parent_count += 1

            roots.append(
                (message_id, "orphan_root")
            )

        else:

            children_map[parent_id].append(message_id)

            edges.append({
                "parent_id": parent_id,
                "child_id": message_id,
                "parent_role": node_map[parent_id]["role"],
                "child_role": record["role"],
                "parent_lang": node_map[parent_id]["lang"],
                "child_lang": record["lang"],
            })

    # Detect cyclic structures before traversal.
    cycle_nodes = detect_cycles(
        parent_map,
        message_ids
    )

    for parent_id in children_map:
        children_map[parent_id].sort()

    roots.sort(key=lambda item: item[0])

    node_rows = []
    conversation_rows = []
    path_rows = []
    sft_rows = []

    visited = set()

    actual_root_count = 0
    orphan_root_count = 0

    # Each stack item contains:
    # current node, root ID, root type, and full path.
    for root_id, root_type in roots:

        if root_type == "actual_root":
            actual_root_count += 1
        else:
            orphan_root_count += 1

        stack = [
            (root_id, [root_id])
        ]

        conversation_nodes = []
        leaf_paths = []

        branch_count = 0
        max_depth = 0

        while stack:

            current_id, path_ids = stack.pop()

            if current_id in visited:
                continue

            visited.add(current_id)

            record = node_map[current_id]

            current_children = [
                child_id
                for child_id in children_map.get(
                    current_id, []
                )
                if child_id not in cycle_nodes
            ]

            depth = len(path_ids)

            max_depth = max(
                max_depth,
                depth
            )

            if len(current_children) > 1:
                branch_count += 1

            conversation_nodes.append(current_id)

            # Store node-level metadata.
            node_rows.append({
                "message_id": current_id,
                "conversation_id": root_id,
                "root_type": root_type,
                "parent_id": record.get("parent_id"),
                "role": record["role"],
                "lang": record["lang"],
                "depth": depth,
                "child_count": len(current_children),
                "context_complete": (
                    root_type == "actual_root"
                ),
            })

            # Build the complete root-to-current path.
            path_records = [
                node_map[node_id]
                for node_id in path_ids
            ]

            # Convert OASST1 roles into common chat roles.
            chat_messages = []

            for path_record in path_records:

                role = path_record["role"]

                if role == "prompter":
                    chat_role = "user"
                elif role == "assistant":
                    chat_role = "assistant"
                else:
                    chat_role = role

                chat_messages.append({
                    "role": chat_role,
                    "content": path_record["text"],
                })

            current_role = record["role"]

            # Create one candidate SFT sample for
            # every assistant message.
            if current_role == "assistant":

                prompt_messages = chat_messages[:-1]
                target_message = chat_messages[-1]

                has_user_context = any(
                    message["role"] == "user"
                    for message in prompt_messages
                )

                path_languages = {
                    item["lang"]
                    for item in path_records
                }

                language_consistent = (
                    len(path_languages) == 1
                )

                valid_roles = all(
                    item["role"] in {
                        "prompter",
                        "assistant"
                    }
                    for item in path_records
                )

                context_complete = (
                    root_type == "actual_root"
                )

                eligible = (
                    context_complete
                    and has_user_context
                    and language_consistent
                    and valid_roles
                )

                sft_rows.append({
                    "sample_id": current_id,
                    "conversation_id": root_id,
                    "target_lang": record["lang"],
                    "context_complete": context_complete,
                    "language_consistent": language_consistent,
                    "has_user_context": has_user_context,
                    "training_eligible": eligible,
                    "prompt_messages": json.dumps(
                        prompt_messages,
                        ensure_ascii=False
                    ),
                    "target_response": (
                        target_message["content"]
                    ),
                    "messages": json.dumps(
                        chat_messages,
                        ensure_ascii=False
                    ),
                })

            # A leaf has no children.
            if not current_children:

                leaf_paths.append(path_ids)

                path_rows.append({
                    "path_id": make_path_id(path_ids),
                    "conversation_id": root_id,
                    "root_type": root_type,
                    "context_complete": (
                        root_type == "actual_root"
                    ),
                    "message_count": len(path_ids),
                    "languages": sorted(
                        {
                            node_map[node_id]["lang"]
                            for node_id in path_ids
                        }
                    ),
                    "message_ids": json.dumps(path_ids),
                    "messages": json.dumps(
                        chat_messages,
                        ensure_ascii=False
                    ),
                })

            # Reverse sorting keeps traversal deterministic.
            for child_id in reversed(current_children):

                stack.append((
                    child_id,
                    path_ids + [child_id]
                ))

        conversation_rows.append({
            "conversation_id": root_id,
            "root_type": root_type,
            "context_complete": (
                root_type == "actual_root"
            ),
            "node_count": len(conversation_nodes),
            "leaf_count": len(leaf_paths),
            "branch_count": branch_count,
            "max_depth": max_depth,
        })

    # Nodes not reached from a root cannot be safely
    # reconstructed as ordinary conversation trees.
    unreachable_ids = message_ids - visited

    cycle_rows = [
        {
            "message_id": message_id,
            "parent_id": parent_map[message_id],
            "role": node_map[message_id]["role"],
            "lang": node_map[message_id]["lang"],
            "text": node_map[message_id]["text"],
            "is_cycle_member": (
                message_id in cycle_nodes
            ),
        }
        for message_id in sorted(unreachable_ids)
    ]

    return {
        "nodes": node_rows,
        "edges": edges,
        "conversations": conversation_rows,
        "paths": path_rows,
        "sft": sft_rows,
        "cycle_rows": cycle_rows,
        "cycle_nodes": cycle_nodes,
        "unreachable_ids": unreachable_ids,
        "visited_ids": visited,
        "actual_root_count": actual_root_count,
        "orphan_root_count": orphan_root_count,
        "missing_parent_count": missing_parent_count,
    }


def save_outputs(result, total_records):

    GOLD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    nodes_df = pd.DataFrame(result["nodes"])
    edges_df = pd.DataFrame(result["edges"])
    conversations_df = pd.DataFrame(
        result["conversations"]
    )
    paths_df = pd.DataFrame(result["paths"])
    sft_df = pd.DataFrame(result["sft"])

    # Write derived datasets.
    nodes_df.to_parquet(
        OUTPUT_FILES["nodes"],
        index=False
    )

    edges_df.to_parquet(
        OUTPUT_FILES["edges"],
        index=False
    )

    conversations_df.to_parquet(
        OUTPUT_FILES["conversations"],
        index=False
    )

    paths_df.to_parquet(
        OUTPUT_FILES["paths"],
        index=False
    )

    sft_df.to_parquet(
        OUTPUT_FILES["sft"],
        index=False
    )

    unreachable_df = pd.DataFrame(
        result["cycle_rows"],
        columns=[
            "message_id",
            "parent_id",
            "role",
            "lang",
            "text",
            "is_cycle_member",
        ],
    )

    unreachable_df.to_parquet(
        OUTPUT_FILES["unreachable"],
        index=False,
    )

    # SFT eligibility statistics.
    eligible_count = (
        int(sft_df["training_eligible"].sum())
        if not sft_df.empty
        else 0
    )

    sft_language_distribution = (
        sft_df.loc[
            sft_df["training_eligible"],
            "target_lang"
        ].value_counts().to_dict()
        if not sft_df.empty
        else {}
    )

    role_distribution = Counter(
        row["role"]
        for row in result["nodes"]
    )

    report = {
        "pipeline": "silver_to_conversation_gold",
        "created_at": get_timestamp(),

        "input": {
            "source_file": str(
                SILVER_FILE.relative_to(PROJECT_ROOT)
            ),
            "total_messages": total_records,
        },

        "graph": {
            "total_nodes": len(result["nodes"]),
            "total_edges": len(result["edges"]),
            "actual_roots": result["actual_root_count"],
            "orphan_roots": result["orphan_root_count"],
            "missing_parent_references": (
                result["missing_parent_count"]
            ),
            "cycle_members": len(
                result["cycle_nodes"]
            ),
            "unreachable_nodes": len(
                result["unreachable_ids"]
            ),
            "reconstructed_nodes": len(
                result["visited_ids"]
            ),
        },

        "conversations": {
            "total": len(result["conversations"]),
            "complete": int(
                conversations_df["context_complete"].sum()
            ),
            "partial": int(
                (~conversations_df["context_complete"]).sum()
            ),
            "total_paths": len(result["paths"]),
        },

        "messages": {
            "role_distribution": dict(role_distribution),
        },

        "sft": {
            "total_assistant_samples": len(sft_df),
            "training_eligible_samples": eligible_count,
            "excluded_samples": (
                len(sft_df) - eligible_count
            ),
            "eligible_language_distribution": (
                sft_language_distribution
            ),
        },

        "outputs": {
            key: str(
                path.relative_to(PROJECT_ROOT)
            )
            for key, path in OUTPUT_FILES.items()
            if key != "report"
        },
    }

    with OUTPUT_FILES["report"].open(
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

    print("Starting Silver -> Conversation Gold pipeline...")

    df = load_silver()

    print("Loaded messages:", len(df))

    result = reconstruct(df)

    report = save_outputs(
        result,
        len(df)
    )

    print("\n===== CONVERSATION PIPELINE SUMMARY =====")

    print("Total nodes:", report["graph"]["total_nodes"])
    print("Total edges:", report["graph"]["total_edges"])

    print(
        "Actual roots:",
        report["graph"]["actual_roots"]
    )

    print(
        "Orphan roots:",
        report["graph"]["orphan_roots"]
    )

    print(
        "Missing parent references:",
        report["graph"]["missing_parent_references"]
    )

    print(
        "Cycle members:",
        report["graph"]["cycle_members"]
    )

    print(
        "Unreachable nodes:",
        report["graph"]["unreachable_nodes"]
    )

    print(
        "Reconstructed nodes:",
        report["graph"]["reconstructed_nodes"]
    )

    print(
        "Total conversations:",
        report["conversations"]["total"]
    )

    print(
        "Total root-to-leaf paths:",
        report["conversations"]["total_paths"]
    )

    print(
        "Assistant SFT samples:",
        report["sft"]["total_assistant_samples"]
    )

    print(
        "Training eligible samples:",
        report["sft"]["training_eligible_samples"]
    )

    print(
        "Eligible language distribution:",
        report["sft"]["eligible_language_distribution"]
    )

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
