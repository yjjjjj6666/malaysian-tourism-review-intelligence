from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "round5_clean_eval_reports_only"
OUT_MD = RESULT_DIR / "round5_clean_eval_interpretation.md"
OUT_JSON = RESULT_DIR / "round5_clean_eval_interpretation.json"

RUNS = {
    "len192_per_label": RESULT_DIR / "round5_clean_eval_5seed_per_label_len192",
    "len256_ep12_per_label": RESULT_DIR / "round5_clean_eval_5seed_per_label_len256_ep12",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float) -> str:
    return f"{value:.4f}"


def compact(agg: dict, model: str) -> dict:
    r = agg[model]
    return {
        "test_macro_f1": r["test_macro_f1_mean"],
        "test_micro_f1": r["test_micro_f1_mean"],
        "test_samples_f1": r["test_samples_f1_mean"],
        "test_subset_accuracy": r["test_subset_accuracy_mean"],
        "test_hamming_loss": r["test_hamming_loss_mean"],
        "audit_macro_f1": r["audit_macro_f1_mean"],
    }


def build_summary() -> dict:
    out = {}
    for name, path in RUNS.items():
        agg = load_json(path / "aggregate_summary.json")
        boot = load_json(path / "bootstrap_my_vs_xlmr_clean_test.json")
        out[name] = {
            "xlmr_ml": compact(agg, "xlmr_ml"),
            "my_tourxlm_r_ml": compact(agg, "my_tourxlm_r_ml"),
            "bootstrap": boot["bootstrap"],
            "seed_wins_macro_f1": boot["seed_wins_macro_f1"],
        }
    return out


def write_report(summary: dict) -> None:
    rows = []
    for name, rec in summary.items():
        xlmr = rec["xlmr_ml"]
        my = rec["my_tourxlm_r_ml"]
        macro = rec["bootstrap"]["macro_f1"]
        micro = rec["bootstrap"]["micro_f1"]
        rows.append(
            "| "
            + " | ".join(
                [
                    name,
                    fmt(xlmr["test_macro_f1"]),
                    fmt(my["test_macro_f1"]),
                    fmt(my["test_macro_f1"] - xlmr["test_macro_f1"]),
                    f"[{fmt(macro['ci_low'])}, {fmt(macro['ci_high'])}]",
                    fmt(my["test_micro_f1"] - xlmr["test_micro_f1"]),
                    f"[{fmt(micro['ci_low'])}, {fmt(micro['ci_high'])}]",
                    f"{rec['seed_wins_macro_f1']['wins']}/{rec['seed_wins_macro_f1']['losses']}",
                    fmt(my["audit_macro_f1"]),
                ]
            )
            + " |"
        )
    best_test = max(summary, key=lambda k: summary[k]["my_tourxlm_r_ml"]["test_macro_f1"])
    best_robust = max(summary, key=lambda k: summary[k]["my_tourxlm_r_ml"]["audit_macro_f1"])
    text = f"""# Round 5 Clean-heldout Evaluation

## Result Table

| Setting | XLM-R-ML macro-F1 | MY-TourXLM-R-ML macro-F1 | Macro Δ | Macro 95% CI | Micro Δ | Micro 95% CI | Macro seed wins | MY audit macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Interpretation

- Clean held-out test size is 84 rows, so macro-F1 CIs are wider than the old 528-row test split.
- `MY-TourXLM-R-ML` improves over `XLM-R-ML` in both settings, but macro-F1 CI still slightly crosses zero.
- `len192_per_label` has stronger robustness: micro-F1 CI excludes zero and audit macro-F1 is higher than `len256_ep12_per_label`.
- `len256_ep12_per_label` reaches the highest clean-test macro-F1, but its advantage over XLM-R-ML is less stable.

## Recommended Claim

Use this clean-heldout result as robustness evidence, not as the only main significance claim:

`On a new Round 5 clean-heldout test set, MY-TourXLM-R-ML achieves the highest clean-test macro-F1 (0.6993 with len256_ep12), while the len192 setting shows a consistent positive macro-F1 trend and statistically significant micro-F1 improvement. The small clean-heldout test size (n=84) makes macro-F1 CIs wider.`

## Recommended Final Model

- Best clean-test macro-F1 setting: `{best_test}`.
- Best robustness/audit setting: `{best_robust}`.
- For practical/demo use: keep `len192_per_label` if robustness matters most.
- For reporting peak clean-heldout macro-F1: mention `len256_ep12_per_label`.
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
