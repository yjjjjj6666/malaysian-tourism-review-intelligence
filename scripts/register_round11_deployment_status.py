from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DB_TARGET, PROJECT_ROOT


ROUND11_TOPIC_METRICS = (
    PROJECT_ROOT
    / "models"
    / "round11_multilabel_my_tourxlm_r_ml_seed42"
    / "seed_42"
    / "metrics.json"
)
ROUND11_GATE_METRICS = (
    PROJECT_ROOT
    / "models"
    / "round11_no_complaint_gate_my_tourxlm_r_seed42"
    / "seed_42"
    / "metrics.json"
)


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    topic_metrics = load_json(ROUND11_TOPIC_METRICS)
    gate_metrics = load_json(ROUND11_GATE_METRICS)

    rows = [
        (
            "round11_positioning",
            "deployment_upgrade_not_main_statistical_claim",
            "Round 9 remains the main statistically secure comparison; Round 11 is the deployed two-stage prototype.",
        ),
        (
            "round11_topic_test_macro_f1_seed42",
            str(topic_metrics.get("test", {}).get("macro_f1", "")),
            "Seed 42 Round 11 MY-TourXLM-R-ML topic model test macro-F1.",
        ),
        (
            "round11_topic_audit_macro_f1_seed42",
            str(topic_metrics.get("natural_audit", {}).get("macro_f1", "")),
            "Seed 42 Round 11 MY-TourXLM-R-ML topic model natural-audit macro-F1.",
        ),
        (
            "round11_gate_test_f1_seed42",
            str(gate_metrics.get("test", {}).get("f1", "")),
            "Seed 42 Round 11 no-complaint gate test F1.",
        ),
        (
            "round11_gate_external_complaint_recall_seed42",
            str(gate_metrics.get("natural_audit", {}).get("recall", "")),
            "Gate recall on Round 10 complaint-only external audit-like stress set; use as caution, not as main success claim.",
        ),
    ]

    db_path = Path(DB_TARGET)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS thesis_round11_deployment_status (
                key TEXT PRIMARY KEY,
                value TEXT,
                note TEXT
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO thesis_round11_deployment_status(key, value, note)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                note = excluded.note
            """,
            rows,
        )
        conn.commit()

    print(f"Registered {len(rows)} Round 11 deployment status rows in {db_path}")


if __name__ == "__main__":
    main()
