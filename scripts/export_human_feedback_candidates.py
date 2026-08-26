from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT_FOR_IMPORT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

from config import DB_TARGET, PROJECT_ROOT
from review_store import ensure_human_feedback_table, query_table


TOPIC_COLUMNS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]


def parse_json_list(value: Any) -> list[str]:
    if value is None or pd.isna(value):
        return []
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [item.strip() for item in text.split(";") if item.strip()]
    if isinstance(parsed, list):
        return [str(item) for item in parsed if str(item).strip()]
    return []


def labels_to_multihot(labels: list[str]) -> dict[str, int]:
    label_set = set(labels)
    return {topic: int(topic in label_set) for topic in TOPIC_COLUMNS}


def load_feedback(db_target: str) -> pd.DataFrame:
    ensure_human_feedback_table(db_target)
    return query_table(
        db_target,
        """
        SELECT
            feedback_id,
            review_uid,
            review_text,
            model_version,
            gate_prediction,
            complaint_probability,
            predicted_labels,
            corrected_labels,
            topic_scores,
            user_decision,
            correction_reason,
            user_role,
            reviewer_name,
            created_at,
            updated_at
        FROM human_feedback
        ORDER BY created_at ASC
        """,
    )


def build_candidates(feedback: pd.DataFrame, include_accepted: bool) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in feedback.to_dict(orient="records"):
        decision = str(row.get("user_decision") or "").strip()
        if not include_accepted and decision == "accept_prediction":
            continue

        corrected = parse_json_list(row.get("corrected_labels"))
        predicted = parse_json_list(row.get("predicted_labels"))
        final_labels = predicted if decision == "accept_prediction" else corrected
        multi_hot = labels_to_multihot(final_labels)

        record = {
            "feedback_id": row.get("feedback_id"),
            "review_uid": row.get("review_uid"),
            "text": row.get("review_text"),
            "model_version": row.get("model_version"),
            "user_decision": decision,
            "candidate_status": "needs_adjudication",
            "candidate_reason": row.get("correction_reason"),
            "predicted_label_set": ";".join(predicted),
            "corrected_label_set": ";".join(corrected),
            "final_label_set_for_review": ";".join(final_labels),
            "gate_prediction": row.get("gate_prediction"),
            "complaint_probability": row.get("complaint_probability"),
            "user_role": row.get("user_role"),
            "reviewer_name": row.get("reviewer_name"),
            "created_at": row.get("created_at"),
        }
        record.update(multi_hot)
        records.append(record)

    columns = [
        "feedback_id",
        "review_uid",
        "text",
        "model_version",
        "user_decision",
        "candidate_status",
        "candidate_reason",
        "predicted_label_set",
        "corrected_label_set",
        "final_label_set_for_review",
        *TOPIC_COLUMNS,
        "gate_prediction",
        "complaint_probability",
        "user_role",
        "reviewer_name",
        "created_at",
    ]
    return pd.DataFrame.from_records(records, columns=columns)


def default_output_path() -> Path:
    return (
        PROJECT_ROOT
        / "P2人机交互"
        / "hitl_learning"
        / f"human_feedback_retraining_candidates_export_{date.today().isoformat()}.csv"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export human feedback records into retraining candidate rows."
    )
    parser.add_argument("--db", default=DB_TARGET, help="SQLite path or DATABASE_URL target.")
    parser.add_argument(
        "--out",
        default=str(default_output_path()),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--include-accepted",
        action="store_true",
        help="Also export accepted predictions. By default only corrections and uncertain cases are exported.",
    )
    args = parser.parse_args()

    feedback = load_feedback(args.db)
    candidates = build_candidates(feedback, include_accepted=args.include_accepted)

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Human feedback records: {len(feedback)}")
    print(f"Exported candidate rows: {len(candidates)}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
