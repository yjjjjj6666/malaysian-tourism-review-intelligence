from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "sentiment_grouped_v1_5seed_20260624"
DB_PATH = ROOT / "data" / "db" / "reviews.db"
BACKUP_DIR = ROOT / "data" / "db" / "backups"


def main() -> int:
    required = [
        RESULTS / "aggregate_summary.csv",
        RESULTS / "per_run_summary.csv",
        RESULTS / "by_language_metrics.csv",
        RESULTS / "paired_bootstrap_mbert_minus_xlmr.json",
        RESULTS / "mbert" / "seed_42" / "test_predictions.csv",
        RESULTS / "xlmr" / "seed_42" / "test_predictions.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing grouped sentiment artifacts: {missing}")

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"reviews_before_grouped_sentiment_sync_{stamp}.db"
    shutil.copy2(DB_PATH, backup_path)

    aggregate = pd.read_csv(required[0])
    per_run = pd.read_csv(required[1])
    by_language = pd.read_csv(required[2])
    bootstrap = json.loads(required[3].read_text(encoding="utf-8"))
    mbert_predictions = pd.read_csv(required[4], low_memory=False)
    xlmr_predictions = pd.read_csv(required[5], low_memory=False)

    status = pd.DataFrame(
        [
            ["benchmark", "sentiment_grouped_v1", "Final leakage-safe grouped sentiment benchmark."],
            ["final_rows", "15025", "Unique, nonempty, label-consistent standardised texts."],
            ["split_rows", "10517/2254/2254", "Train, validation, and test rows."],
            ["cross_split_overlap", "0/0/0", "Normalised text overlap across all split pairs."],
            ["active_sentiment_model", "XLM-R grouped v1 seed 42", "Deployment sentiment model."],
            ["active_sentiment_model_path", "models/xlmr_sentiment_grouped_v1_seed42", "Local model path."],
            ["xlmr_five_seed_macro_f1_mean", "0.7018839712475292", "Final grouped test macro-F1 mean."],
            ["mbert_five_seed_macro_f1_mean", "0.6840819020671299", "Final grouped test macro-F1 mean."],
            ["xlmr_seed_wins", "5/5", "Matched seed comparison against mBERT."],
            ["xlmr_minus_mbert_ensemble_delta", "0.016868063828224367", "Five-seed ensemble test macro-F1 difference."],
            ["xlmr_minus_mbert_bootstrap_ci", "[-0.0095452563, 0.0468976971]", "95% CI crosses zero; numerical trend only."],
            ["historical_mbert_07668_status", "superseded", "Historical row-level split result; not the final grouped benchmark."],
            ["synced_at", datetime.now().isoformat(timespec="seconds"), "Local sync time."],
        ],
        columns=["key", "value", "note"],
    )

    with sqlite3.connect(DB_PATH) as connection:
        aggregate.to_sql("thesis_sentiment_grouped_v1_model_summary", connection, if_exists="replace", index=False)
        per_run.to_sql("thesis_sentiment_grouped_v1_per_run", connection, if_exists="replace", index=False)
        by_language.to_sql("thesis_sentiment_grouped_v1_by_language", connection, if_exists="replace", index=False)
        mbert_predictions.to_sql(
            "thesis_sentiment_grouped_v1_mbert_seed42_test_predictions",
            connection,
            if_exists="replace",
            index=False,
        )
        xlmr_predictions.to_sql(
            "thesis_sentiment_grouped_v1_xlmr_seed42_test_predictions",
            connection,
            if_exists="replace",
            index=False,
        )
        pd.DataFrame([bootstrap]).to_sql(
            "thesis_sentiment_grouped_v1_bootstrap",
            connection,
            if_exists="replace",
            index=False,
        )
        status.to_sql("thesis_sentiment_grouped_v1_status", connection, if_exists="replace", index=False)

        final_summary = pd.read_sql_query("SELECT * FROM thesis_final_model_summary", connection)
        historical_mask = final_summary["task"].eq("sentiment")
        final_summary.loc[historical_mask, "role"] = "historical row-level sentiment result"
        final_summary.loc[historical_mask, "note"] = (
            "Superseded by sentiment_grouped_v1 because exact standardised texts crossed the historical split."
        )
        final_summary = final_summary[~final_summary["task"].eq("sentiment_grouped_v1")]
        grouped_rows = pd.DataFrame(
            [
                ["sentiment_grouped_v1", "TF-IDF + MultinomialNB", 0.5633821491789258, None, "secondary classical baseline", "Leakage-safe grouped split."],
                ["sentiment_grouped_v1", "TF-IDF + LinearSVC", 0.6170197186797131, None, "primary classical baseline", "Leakage-safe grouped split."],
                ["sentiment_grouped_v1", "mBERT", 0.6840819020671299, None, "five-seed transformer baseline", "Mean test macro-F1; std 0.0116."],
                ["sentiment_grouped_v1", "XLM-R", 0.7018839712475292, None, "final grouped sentiment model", "Mean test macro-F1; std 0.0056; 5/5 seed wins vs mBERT; bootstrap CI crosses zero."],
            ],
            columns=final_summary.columns,
        )
        pd.concat([final_summary, grouped_rows], ignore_index=True).to_sql(
            "thesis_final_model_summary", connection, if_exists="replace", index=False
        )

        evidence = pd.read_sql_query("SELECT * FROM thesis_p2_evidence_status", connection)
        evidence = evidence[~evidence["key"].isin(status["key"])]
        pd.concat([evidence, status[["key", "value"]]], ignore_index=True).to_sql(
            "thesis_p2_evidence_status", connection, if_exists="replace", index=False
        )

    print(f"Database: {DB_PATH}")
    print(f"Backup: {backup_path}")
    print(f"Grouped model rows: {len(aggregate)}")
    print(f"Prediction rows per seed-42 model: {len(mbert_predictions)} / {len(xlmr_predictions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
