from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "db" / "reviews.db"
DATA_DIR = ROOT / "data" / "complaint_multilabel_round6_targeted_eval"
GOLD_DIR = ROOT / "data" / "p2_targeted_adjudication" / "round6_candidate_gold_2026-05-16"
RESULT_DIR = ROOT / "results" / "round6_targeted_eval_outputs"
MODEL_DIR = ROOT / "models" / "my_tourxlm_r_ml_round6_targeted_eval_seed42" / "seed_42"
MODEL_DIR_LEN256 = ROOT / "models" / "my_tourxlm_r_ml_round6_targeted_eval_len256_ep12_seed42" / "seed_42"


SPLIT_TABLES = {
    "train": "thesis_round6_targeted_eval_train",
    "val": "thesis_round6_targeted_eval_val",
    "test": "thesis_round6_targeted_eval_test",
    "natural_audit": "thesis_round6_targeted_eval_audit",
}


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return path


def bootstrap_metric(payload: dict, metric: str, key: str):
    if key in payload:
        return payload.get(key)
    return payload.get("bootstrap", {}).get(metric, {}).get(key)


def build_summary_rows() -> list[dict]:
    experiments = [
        {
            "experiment": "round6_targeted_eval_len192",
            "dir": RESULT_DIR / "round6_targeted_eval_5seed_len192_per_label",
            "model_dir": MODEL_DIR,
            "note": "Downloaded seed_42 weights are available for this setting. Test gain is positive but CI crosses zero; audit is slightly lower than XLM-R.",
        },
        {
            "experiment": "round6_targeted_eval_len256_ep12",
            "dir": RESULT_DIR / "round6_targeted_eval_5seed_len256_ep12_per_label",
            "model_dir": MODEL_DIR_LEN256,
            "note": "Best balanced Round 6 deployable setting. Test and audit trends are positive but CIs cross zero.",
        },
    ]

    rows: list[dict] = []
    for exp in experiments:
        exp_dir = require(exp["dir"])
        aggregate = read_json(require(exp_dir / "aggregate_summary.json"))
        test_bootstrap = read_json(require(exp_dir / "bootstrap_my_vs_xlmr_test.json"))
        audit_bootstrap = read_json(require(exp_dir / "bootstrap_my_vs_xlmr_natural_audit.json"))

        for model_key, model_name, role in [
            ("xlmr_ml", "XLM-R-ML", "baseline"),
            ("my_tourxlm_r_ml", "MY-TourXLM-R-ML", "proposed"),
        ]:
            metrics = aggregate[model_key]
            row = {
                "experiment": exp["experiment"],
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
                "source_dir": str(exp_dir.relative_to(ROOT)),
                "deployable_model_available": int(
                    model_key == "my_tourxlm_r_ml"
                    and (exp["model_dir"] / "model_state.pt").exists()
                    and (exp["model_dir"] / "metrics.json").exists()
                    and (exp["model_dir"] / "tokenizer" / "tokenizer.json").exists()
                ),
                "note": exp["note"] if model_key == "my_tourxlm_r_ml" else "",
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
                    }
                )
            rows.append(row)
    return rows


def build_inventory_rows() -> list[dict]:
    rows = []
    for experiment, model_dir, note in [
        (
            "round6_targeted_eval_len192",
            MODEL_DIR,
            "Earlier deployable seed_42 checkpoint. Kept for traceability.",
        ),
        (
            "round6_targeted_eval_len256_ep12",
            MODEL_DIR_LEN256,
            "Current deployed Streamlit checkpoint. Uses max_len=256, epochs=12, patience=3.",
        ),
    ]:
        model_state = model_dir / "model_state.pt"
        metrics = model_dir / "metrics.json"
        tokenizer = model_dir / "tokenizer" / "tokenizer.json"
        rows.append(
            {
                "artifact_type": "model",
                "name": f"Round 6 MY-TourXLM-R-ML seed_42 ({experiment})",
                "path": str(model_dir.relative_to(ROOT)),
                "experiment": experiment,
                "available": int(model_state.exists() and metrics.exists() and tokenizer.exists()),
                "note": note,
            }
        )
    rows.append(
        {
            "artifact_type": "report",
            "name": "Round 6 len256 ep12 report-only results",
            "path": str((RESULT_DIR / "round6_targeted_eval_5seed_len256_ep12_per_label").relative_to(ROOT)),
            "experiment": "round6_targeted_eval_len256_ep12",
            "available": int((RESULT_DIR / "round6_targeted_eval_5seed_len256_ep12_per_label").exists()),
            "note": "Five-seed metrics, predictions, and paired bootstrap outputs.",
        }
    )
    return rows


def sync() -> None:
    require(DB_PATH)
    backup = DB_PATH.with_suffix(f".round6_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db")
    shutil.copy2(DB_PATH, backup)

    with sqlite3.connect(DB_PATH) as conn:
        for split_name, table_name in SPLIT_TABLES.items():
            csv_path = require(DATA_DIR / f"{split_name}.csv")
            pd.read_csv(csv_path).to_sql(table_name, conn, if_exists="replace", index=False)

        gold_candidates = list(GOLD_DIR.glob("*.csv"))
        if gold_candidates:
            pd.read_csv(gold_candidates[0]).to_sql(
                "thesis_round6_candidate_gold",
                conn,
                if_exists="replace",
                index=False,
            )

        pd.DataFrame(build_summary_rows()).to_sql(
            "thesis_round6_model_summary",
            conn,
            if_exists="replace",
            index=False,
        )
        pd.DataFrame(build_inventory_rows()).to_sql(
            "thesis_round6_model_inventory",
            conn,
            if_exists="replace",
            index=False,
        )

    print(f"Synced Round 6 tables to {DB_PATH}")
    print(f"Backup written to {backup}")


if __name__ == "__main__":
    sync()
