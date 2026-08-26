"""
Audit-only diagnostic for Round-4 complaint-topic models.

This script does not train anything. It reads existing seed-level
`test_predictions.csv` and `natural_audit_predictions.csv` files, then reports
mean/std macro-F1 for each model on both splits.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_CSV = ROOT / "results" / "complaint_topic_training_round4" / "audit_only_model_diagnostic.csv"
DEFAULT_OUT_JSON = ROOT / "results" / "complaint_topic_training_round4" / "audit_only_model_diagnostic.json"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]

DEFAULT_MODELS = {
    "mbert_baseline": ROOT / "journal_gpu_results" / "G1_mbert_complaint_round4_5seed" / "mbert_baseline",
    "xlmr_baseline": ROOT
    / "results"
    / "complaint_topic_training_round4"
    / "complaint_topic_round4_multiseed_results_20260424_060226"
    / "xlmr_baseline",
    "xlmr_focal": ROOT
    / "results"
    / "complaint_topic_training_round4"
    / "complaint_topic_round4_multiseed_results_20260424_060226"
    / "xlmr_focal",
    "domain_gated_v1": ROOT / "journal_gpu_results" / "G3_domain_gated_xlmr_round4_5seed" / "xlmr_domain_gated",
    "tapt_xlmr": ROOT / "p2_tapt_xlmr_outputs_REPORTS" / "p2_tapt_xlmr_results" / "tapt_xlmr",
}


def macro_f1(path: Path) -> tuple[float, int]:
    df = pd.read_csv(path)
    required = {"label", "pred_complaint_topic"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    return (
        float(
            f1_score(
                df["label"].astype(str),
                df["pred_complaint_topic"].astype(str),
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        int(len(df)),
    )


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.stdev(values))


def evaluate_model(model_key: str, model_dir: Path) -> dict[str, object]:
    seed_rows: list[dict[str, object]] = []
    for seed_dir in sorted(model_dir.glob("seed_*")):
        try:
            seed = int(seed_dir.name.split("_", 1)[1])
        except ValueError:
            continue
        row: dict[str, object] = {"model_key": model_key, "seed": seed}
        for split_name, filename in [
            ("test", "test_predictions.csv"),
            ("audit", "natural_audit_predictions.csv"),
        ]:
            path = seed_dir / filename
            if not path.exists():
                row[f"{split_name}_macro_f1"] = None
                row[f"{split_name}_n"] = 0
                continue
            score, n_rows = macro_f1(path)
            row[f"{split_name}_macro_f1"] = score
            row[f"{split_name}_n"] = n_rows
        test_score = row.get("test_macro_f1")
        audit_score = row.get("audit_macro_f1")
        row["audit_minus_test"] = (
            float(audit_score) - float(test_score)
            if test_score is not None and audit_score is not None
            else None
        )
        seed_rows.append(row)

    test_values = [float(row["test_macro_f1"]) for row in seed_rows if row.get("test_macro_f1") is not None]
    audit_values = [float(row["audit_macro_f1"]) for row in seed_rows if row.get("audit_macro_f1") is not None]
    gap_values = [float(row["audit_minus_test"]) for row in seed_rows if row.get("audit_minus_test") is not None]
    test_mean, test_std = mean_std(test_values)
    audit_mean, audit_std = mean_std(audit_values)
    gap_mean, gap_std = mean_std(gap_values)

    return {
        "model_key": model_key,
        "model_dir": str(model_dir),
        "n_seeds": len(seed_rows),
        "test_n": int(seed_rows[0]["test_n"]) if seed_rows else 0,
        "audit_n": int(seed_rows[0]["audit_n"]) if seed_rows else 0,
        "test_macro_f1_mean": test_mean,
        "test_macro_f1_std": test_std,
        "audit_macro_f1_mean": audit_mean,
        "audit_macro_f1_std": audit_std,
        "audit_minus_test_mean": gap_mean,
        "audit_minus_test_std": gap_std,
        "seed_rows": seed_rows,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summaries = []
    for model_key, model_dir in DEFAULT_MODELS.items():
        if not model_dir.exists():
            raise FileNotFoundError(f"Missing model directory for {model_key}: {model_dir}")
        summaries.append(evaluate_model(model_key, model_dir))

    rows = [
        {
            key: value
            for key, value in summary.items()
            if key not in {"seed_rows", "model_dir"}
        }
        for summary in summaries
    ]
    df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"models": summaries}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(df.to_string(index=False))
    print(f"\nWrote {args.out_csv}")
    print(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
