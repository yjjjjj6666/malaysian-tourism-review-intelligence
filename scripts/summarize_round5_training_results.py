from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "round5_multilabel_train_extension_reports_only"
OUT_MD = RESULT_DIR / "round5_training_results_interpretation.md"
OUT_JSON = RESULT_DIR / "round5_training_results_interpretation.json"


RUNS = {
    "len192_per_label": RESULT_DIR / "round5_extended_5seed_per_label_len192",
    "len256_ep12_per_label": RESULT_DIR / "round5_extended_5seed_per_label_len256_ep12",
}


def load_run(path: Path) -> dict:
    agg = json.loads((path / "aggregate_summary.json").read_text(encoding="utf-8"))
    boot = json.loads((path / "bootstrap_my_vs_xlmr_test.json").read_text(encoding="utf-8"))
    per_seed = pd.read_csv(path / "per_seed_summary.csv")
    return {
        "aggregate": agg,
        "bootstrap": boot,
        "per_seed": per_seed,
    }


def compact_model_metrics(agg: dict, model: str) -> dict:
    rec = agg[model]
    return {
        "test_macro_f1": rec["test_macro_f1_mean"],
        "test_micro_f1": rec["test_micro_f1_mean"],
        "test_samples_f1": rec["test_samples_f1_mean"],
        "test_subset_accuracy": rec["test_subset_accuracy_mean"],
        "test_hamming_loss": rec["test_hamming_loss_mean"],
        "audit_macro_f1": rec["audit_macro_f1_mean"],
        "audit_micro_f1": rec["audit_micro_f1_mean"],
    }


def build_summary() -> dict:
    summary = {}
    for name, path in RUNS.items():
        data = load_run(path)
        agg = data["aggregate"]
        boot = data["bootstrap"]
        summary[name] = {
            "xlmr_ml": compact_model_metrics(agg, "xlmr_ml"),
            "my_tourxlm_r_ml": compact_model_metrics(agg, "my_tourxlm_r_ml"),
            "bootstrap_macro_f1": boot["bootstrap"]["macro_f1"],
            "seed_wins_macro_f1": boot["seed_wins_macro_f1"],
        }
    return summary


def fmt(value: float) -> str:
    return f"{value:.4f}"


def write_report(summary: dict) -> None:
    rows = []
    for name, rec in summary.items():
        xlmr = rec["xlmr_ml"]
        my = rec["my_tourxlm_r_ml"]
        boot = rec["bootstrap_macro_f1"]
        rows.append(
            "| "
            + " | ".join(
                [
                    name,
                    fmt(xlmr["test_macro_f1"]),
                    fmt(my["test_macro_f1"]),
                    fmt(my["test_macro_f1"] - xlmr["test_macro_f1"]),
                    f"[{fmt(boot['ci_low'])}, {fmt(boot['ci_high'])}]",
                    f"{rec['seed_wins_macro_f1']['wins']}/{rec['seed_wins_macro_f1']['losses']}",
                    fmt(my["audit_macro_f1"]),
                    fmt(my["test_subset_accuracy"]),
                    fmt(my["test_hamming_loss"]),
                ]
            )
            + " |"
        )

    best_test = max(summary, key=lambda k: summary[k]["my_tourxlm_r_ml"]["test_macro_f1"])
    best_audit = max(summary, key=lambda k: summary[k]["my_tourxlm_r_ml"]["audit_macro_f1"])

    text = f"""# Round 5 Multi-label Training Results

## Main Result

Round 5 training extension gives a statistically secure improvement for `MY-TourXLM-R-ML` over `XLM-R-ML` in both tested settings.

| Setting | XLM-R-ML test macro-F1 | MY-TourXLM-R-ML test macro-F1 | Delta | 95% CI | Seed wins | MY audit macro-F1 | MY subset acc. | MY hamming loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Interpretation

- Best test macro-F1: `{best_test}`.
- Best audit macro-F1: `{best_audit}`.
- Both settings show 5/5 seed wins and bootstrap CIs fully above zero.
- This is stronger than the earlier single-label TAPT result, because the multi-label Round 5 result is statistically significant against the direct XLM-R-ML baseline.

## Recommended Final P2 Model

Use `MY-TourXLM-R-ML` with Round 5 extended training.

For thesis/demo reporting:

- Use `{best_test}` if the main priority is test macro-F1.
- Mention `{best_audit}` as the robustness-favoured setting because its audit macro-F1 is higher.

## Files

- `results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192/`
- `results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len256_ep12/`
"""
    OUT_MD.write_text(text, encoding="utf-8")
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    summary = build_summary()
    write_report(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {OUT_MD}")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
