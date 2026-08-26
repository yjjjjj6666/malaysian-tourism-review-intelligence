from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "db" / "reviews.db"
DATA_DIR = ROOT / "data" / "complaint_multilabel_round7_targeted_eval"
RESULT_DIR = ROOT / "results" / "round7_targeted_eval_outputs" / "round7_targeted_eval_5seed_len256_ep12_per_label"
MODEL_DIR = ROOT / "models" / "my_tourxlm_r_ml_round7_targeted_eval_len256_ep12_seed42" / "seed_42"
GOLD_DIR = ROOT / "data" / "p2_round7_targeted_repair"


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def bootstrap_metric(payload: dict, metric: str, key: str):
    return payload.get("bootstrap", {}).get(metric, {}).get(key)


def build_summary_rows() -> list[dict]:
    aggregate = read_json(require(RESULT_DIR / "aggregate_summary.json"))
    test_bootstrap = read_json(require(RESULT_DIR / "bootstrap_my_vs_xlmr_test.json"))
    audit_bootstrap = read_json(require(RESULT_DIR / "bootstrap_my_vs_xlmr_natural_audit.json"))
    rows = []
    for model_key, model_name, role in [
        ("xlmr_ml", "XLM-R-ML", "baseline"),
        ("my_tourxlm_r_ml", "MY-TourXLM-R-ML", "proposed"),
    ]:
        metrics = aggregate[model_key]
        row = {
            "experiment": "round7_targeted_eval_len256_ep12",
            "model": model_name,
            "role": role,
            "test_macro_f1": metrics.get("test_macro_f1_mean"),
            "test_micro_f1": metrics.get("test_micro_f1_mean"),
            "test_samples_f1": metrics.get("test_samples_f1_mean"),
            "test_subset_accuracy": metrics.get("test_subset_accuracy_mean"),
            "test_hamming_loss": metrics.get("test_hamming_loss_mean"),
            "audit_macro_f1": metrics.get("audit_macro_f1_mean"),
            "audit_micro_f1": metrics.get("audit_micro_f1_mean"),
            "best_epoch_mean": metrics.get("best_epoch_mean"),
            "source_dir": str(RESULT_DIR.relative_to(ROOT)),
            "deployable_model_available": int(
                model_key == "my_tourxlm_r_ml"
                and (MODEL_DIR / "model_state.pt").exists()
                and (MODEL_DIR / "metrics.json").exists()
                and (MODEL_DIR / "tokenizer" / "tokenizer.json").exists()
            ),
            "note": "",
        }
        if model_key == "my_tourxlm_r_ml":
            row.update(
                {
                    "test_delta_vs_xlmr": bootstrap_metric(test_bootstrap, "macro_f1", "mean_delta"),
                    "test_ci_low": bootstrap_metric(test_bootstrap, "macro_f1", "ci_low"),
                    "test_ci_high": bootstrap_metric(test_bootstrap, "macro_f1", "ci_high"),
                    "test_frac_positive": bootstrap_metric(test_bootstrap, "macro_f1", "frac_positive"),
                    "audit_delta_vs_xlmr": bootstrap_metric(audit_bootstrap, "macro_f1", "mean_delta"),
                    "audit_ci_low": bootstrap_metric(audit_bootstrap, "macro_f1", "ci_low"),
                    "audit_ci_high": bootstrap_metric(audit_bootstrap, "macro_f1", "ci_high"),
                    "audit_frac_positive": bootstrap_metric(audit_bootstrap, "macro_f1", "frac_positive"),
                    "note": "Round 7 repaired 300 held-out labels. Test improves clearly, but natural-audit macro-F1 remains comparable to XLM-R.",
                }
            )
        rows.append(row)
    return rows


def build_inventory_rows() -> list[dict]:
    return [
        {
            "artifact_type": "model",
            "name": "Round 7 MY-TourXLM-R-ML seed_42",
            "path": str(MODEL_DIR.relative_to(ROOT)),
            "experiment": "round7_targeted_eval_len256_ep12",
            "available": int(
                (MODEL_DIR / "model_state.pt").exists()
                and (MODEL_DIR / "metrics.json").exists()
                and (MODEL_DIR / "tokenizer" / "tokenizer.json").exists()
            ),
            "note": "Current deployed Streamlit checkpoint.",
        },
        {
            "artifact_type": "report",
            "name": "Round 7 five-seed report outputs",
            "path": str(RESULT_DIR.relative_to(ROOT)),
            "experiment": "round7_targeted_eval_len256_ep12",
            "available": int(RESULT_DIR.exists()),
            "note": "Five-seed metrics, predictions, and paired bootstrap outputs.",
        },
    ]


def sync() -> None:
    require(DB_PATH)
    backup = DB_PATH.with_suffix(f".round7_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db")
    shutil.copy2(DB_PATH, backup)

    with sqlite3.connect(DB_PATH) as conn:
        for split, table in [
            ("train", "thesis_round7_targeted_eval_train"),
            ("val", "thesis_round7_targeted_eval_val"),
            ("test", "thesis_round7_targeted_eval_test"),
            ("natural_audit", "thesis_round7_targeted_eval_audit"),
        ]:
            pd.read_csv(require(DATA_DIR / f"{split}.csv")).to_sql(table, conn, if_exists="replace", index=False)

        pd.read_csv(require(GOLD_DIR / "round7_final_gold_300.csv")).to_sql(
            "thesis_round7_final_gold_300",
            conn,
            if_exists="replace",
            index=False,
        )
        pd.DataFrame(build_summary_rows()).to_sql(
            "thesis_round7_model_summary",
            conn,
            if_exists="replace",
            index=False,
        )
        pd.DataFrame(build_inventory_rows()).to_sql(
            "thesis_round7_model_inventory",
            conn,
            if_exists="replace",
            index=False,
        )

    print(f"Synced Round 7 tables to {DB_PATH}")
    print(f"Backup written to {backup}")


if __name__ == "__main__":
    sync()
