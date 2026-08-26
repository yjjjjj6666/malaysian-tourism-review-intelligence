"""Sync P2 user study and Round 10 external audit-like artifacts to SQLite.

This script does not change the deployed model. It only stores analysis tables
so the Streamlit prototype can show the current P2 evidence package.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DB_PATH

USER_DIR = ROOT / "results" / "round9_user_study"
ROUND10_DIR = ROOT / "results" / "round10_new_audit_like_eval"
ROUND10_GOLD = ROOT / "data" / "new_audit_like_2026" / "annotation" / "round10_new_audit_like_gold.csv"


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def load_json(path: Path) -> dict:
    return json.loads(require(path).read_text(encoding="utf-8"))


def main() -> None:
    require(DB_PATH)
    backup = DB_PATH.with_suffix(f".p2_evidence_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db")
    shutil.copy2(DB_PATH, backup)

    round10_report = load_json(ROUND10_DIR / "round10_new_audit_like_eval_report.json")
    user_summary = load_json(USER_DIR / "round9_user_study_summary.json")

    evidence_rows = [
        {"key": "active_model", "value": "MY-TourXLM-R-ML v2 seed-42 topic checkpoint"},
        {"key": "active_model_path", "value": "models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42"},
        {"key": "active_gate_model", "value": "MY-TourXLM-R v2 seed-42 no-complaint gate"},
        {"key": "active_gate_model_path", "value": "models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42"},
        {"key": "active_pipeline", "value": "complete v2 gate + v2 topic pipeline"},
        {
            "key": "v2_main_claim",
            "value": "Controlled-test macro-F1 0.7122 versus 0.6924; delta +0.0198; 95% CI [0.0074, 0.0322]; 5/5 matched seeds favour MY-TourXLM-R-ML.",
        },
        {"key": "historical_round9_model", "value": "MY-TourXLM-R-ML Round 9 len256 ep12 seed42"},
        {"key": "historical_round9_model_path", "value": "models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42"},
        {"key": "round9_main_claim", "value": "Controlled-test macro-F1 significantly improves over XLM-R-ML; natural-audit macro-F1 remains tied."},
        {"key": "round9_user_study_questionnaire_records", "value": str(user_summary["questionnaire_responses"])},
        {"key": "round9_user_study_task_judgements", "value": str(user_summary["task_judgements"])},
        {"key": "round9_user_study_model_reasonable_mean", "value": str(user_summary["mean_model_prediction_reasonable"])},
        {"key": "round9_user_study_multilabel_useful_task_mean", "value": str(user_summary["mean_multilabel_output_useful_task_level"])},
        {"key": "round10_external_rows", "value": str(round10_report["n"])},
        {"key": "round10_external_macro_f1", "value": f"{round10_report['metrics']['macro_f1']:.4f}"},
        {"key": "round10_external_supported_label_macro_f1", "value": f"{round10_report['supported_label_macro_f1']:.4f}"},
        {"key": "round10_external_note", "value": "External audit-like stress test only. Do not train or tune on Round 10."},
        {"key": "synced_at", "value": datetime.now().isoformat(timespec="seconds")},
    ]

    tables = {
        "thesis_round9_user_study_likert_summary": pd.read_csv(require(USER_DIR / "round9_user_study_likert_summary.csv")),
        "thesis_round9_user_study_task_score_summary": pd.read_csv(require(USER_DIR / "round9_user_study_task_score_summary.csv")),
        "thesis_round9_user_study_role_summary": pd.read_csv(require(USER_DIR / "round9_user_study_role_summary.csv")),
        "thesis_round10_new_audit_like_gold": pd.read_csv(require(ROUND10_GOLD)),
        "thesis_round10_new_audit_like_predictions": pd.read_csv(require(ROUND10_DIR / "round10_new_audit_like_predictions_seed42.csv")),
        "thesis_round10_new_audit_like_per_label": pd.read_csv(require(ROUND10_DIR / "round10_new_audit_like_per_label.csv")),
        "thesis_round10_new_audit_like_by_platform": pd.read_csv(require(ROUND10_DIR / "round10_new_audit_like_by_platform.csv")),
        "thesis_round10_new_audit_like_by_language": pd.read_csv(require(ROUND10_DIR / "round10_new_audit_like_by_language.csv")),
        "thesis_p2_evidence_status": pd.DataFrame(evidence_rows),
    }

    with sqlite3.connect(DB_PATH) as conn:
        for name, frame in tables.items():
            frame.to_sql(name, conn, if_exists="replace", index=False)

    print(f"Backed up database to: {backup}")
    print("Synced tables:")
    for name, frame in tables.items():
        print(f"- {name}: {len(frame)} rows")


if __name__ == "__main__":
    main()
