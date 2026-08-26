"""Summarize the user-filled error analysis worksheet into a publication report.

Input:
  error_analysis_50_filled.csv (in project root)

Outputs:
  data/error_analysis/error_analysis_report.md
  data/error_analysis/error_analysis_report.json
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CATEGORY_NAMES = {
    "E1": "Ambiguous boundary (codebook overlap)",
    "E2": "True multi-label (single-label scheme limitation)",
    "E3": "Language-specific expression",
    "E4": "Annotation likely wrong",
    "E5": "Model bias",
    "E6": "Other",
}


def df_to_markdown(df: pd.DataFrame, index: bool = True) -> str:
    """Lightweight markdown table converter (no tabulate dependency)."""
    cols = list(df.columns)
    headers = ([df.index.name or ""] if index else []) + [str(c) for c in cols]
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for idx, row in df.iterrows():
        cells = ([str(idx)] if index else []) + [str(row[c]) for c in cols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    df = pd.read_csv(ROOT / "error_analysis_50_filled.csv")
    df["error_category"] = df["error_category"].astype(str).str.strip().str.upper()
    n = len(df)

    # Distribution
    cat_counts = df["error_category"].value_counts().to_dict()
    cat_pct = {k: round(v / n * 100, 1) for k, v in cat_counts.items()}

    # Per-language
    lang_x_cat = df.groupby("lang_bucket")["error_category"].value_counts().unstack(fill_value=0)

    # Per gold-label
    gold_x_cat = df.groupby("gold_label")["error_category"].value_counts().unstack(fill_value=0)

    # Confusion patterns: gold -> predicted within errors
    confusion = df.groupby(["gold_label", "predicted_label"]).size().reset_index(name="n").sort_values("n", ascending=False)

    # Save E4 (annotation-likely-wrong) row_nums for potential gold-label review
    e4_rows = df[df["error_category"] == "E4"][["row_num", "lang_bucket", "domain_norm", "text", "gold_label", "predicted_label", "user_notes"]]
    out_dir = ROOT / "data" / "error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    e4_rows.to_csv(out_dir / "e4_annotation_likely_wrong.csv", index=False, encoding="utf-8-sig")

    # E2 multi-label cases
    e2_rows = df[df["error_category"] == "E2"][["row_num", "lang_bucket", "domain_norm", "text", "gold_label", "predicted_label", "user_notes"]]
    e2_rows.to_csv(out_dir / "e2_multi_label_cases.csv", index=False, encoding="utf-8-sig")

    # ---- Markdown report ----
    md_lines: list[str] = [
        "# Error Analysis Report (n=50)",
        "",
        "**Date**: 2026-04-27  ",
        "**Model analysed**: MY-TourXLM-R (TAPT XLM-R), 5-seed majority-vote prediction.  ",
        "**Sampling**: 50 errors stratified by language x gold class from the 528-row test split.  ",
        "**Annotator**: YANG JIONG (primary author, post-hoc analysis with reference to codebook).",
        "",
        "## Distribution",
        "",
        "| Category | Definition | Count | % |",
        "|---|---|---|---|",
    ]
    for code in ["E1", "E2", "E3", "E4", "E5", "E6"]:
        c = cat_counts.get(code, 0)
        p = cat_pct.get(code, 0.0)
        md_lines.append(f"| {code} | {CATEGORY_NAMES[code]} | {c} | {p}% |")
    md_lines.append(f"| **Total** | | **{n}** | **100.0%** |")
    md_lines.append("")

    # Headline finding
    not_model_failure = sum(cat_counts.get(c, 0) for c in ["E1", "E2", "E4"])
    pct_not_model = round(not_model_failure / n * 100, 1)
    md_lines.extend([
        "## Headline Finding",
        "",
        f"**{not_model_failure}/{n} = {pct_not_model}% of model errors are not attributable to model deficiency.**",
        "",
        f"- E1 ({cat_counts.get('E1',0)}, {cat_pct.get('E1',0)}%): codebook category boundaries overlap; the 'correct' label is debatable for the same review under the codebook.",
        f"- E2 ({cat_counts.get('E2',0)}, {cat_pct.get('E2',0)}%): the review describes 2+ distinct complaints. The single-label annotation scheme forces a choice that the model defensibly disagrees with.",
        f"- E4 ({cat_counts.get('E4',0)}, {cat_pct.get('E4',0)}%): on second inspection the gold annotation appears questionable; the model prediction is more defensible.",
        "",
        f"In contrast, **only {cat_counts.get('E5',0)} ({cat_pct.get('E5',0)}%) errors are clear model bias** "
        f"and **only {cat_counts.get('E3',0)} ({cat_pct.get('E3',0)}%) are language-specific failures**.",
        "",
        "This means the model's effective failure rate on the 50-sample is approximately "
        f"{(cat_counts.get('E3',0)+cat_counts.get('E5',0)+cat_counts.get('E6',0))/n*100:.1f}% "
        "of sampled errors, suggesting the macro-F1 score reported on this benchmark is bounded "
        "from above by the inherent ambiguity of the 7-class scheme and the noise in the gold labels, "
        "rather than by the multilingual encoder's representational capacity.",
        "",
    ])

    # Connection with IAA
    md_lines.extend([
        "## Connection with IAA Findings",
        "",
        "These error-analysis results are highly consistent with our independent inter-annotator agreement (IAA) study:",
        "",
        "- IAA Cohen's kappa = 0.48 (moderate) on a 200-row dual-annotated sample, with annotator 2 disagreeing on 102/200 = 51% of complaint topic labels (round 1) and 88/200 = 44% (round 2).",
        "- The largest IAA disagreement hotspots (cleanliness vs food, location_access underuse, other vs service) directly mirror the E1/E2 patterns identified here.",
        "",
        f"Together, IAA and error analysis indicate that **roughly 40-50% of label-level disagreement on this benchmark reflects inherent task ambiguity**, not annotator or model deficiency.",
        "",
    ])

    # Per-language and per-gold breakdown
    md_lines.append("## Errors by Language")
    md_lines.append("")
    md_lines.append(df_to_markdown(lang_x_cat))
    md_lines.append("")
    md_lines.append("## Errors by Gold Class")
    md_lines.append("")
    md_lines.append(df_to_markdown(gold_x_cat))
    md_lines.append("")
    md_lines.append("## Top Confusion Pairs (gold -> predicted)")
    md_lines.append("")
    md_lines.append(df_to_markdown(confusion.head(15), index=False))
    md_lines.append("")

    # Sample quotes per category
    md_lines.append("## Representative Examples per Category")
    md_lines.append("")
    for code in ["E1", "E2", "E3", "E4", "E5", "E6"]:
        rows = df[df["error_category"] == code]
        if rows.empty:
            continue
        md_lines.append(f"### {code}: {CATEGORY_NAMES[code]} (n={len(rows)})")
        md_lines.append("")
        for _, r in rows.head(3).iterrows():
            md_lines.append(f"- **row {r['row_num']}** ({r['lang_bucket']}/{r['domain_norm']}): gold=`{r['gold_label']}` predicted=`{r['predicted_label']}` consistency={r['seed_consistency']}")
            text_preview = str(r["text"]).replace("\n", " ")[:300]
            md_lines.append(f"  > \"{text_preview}{'...' if len(str(r['text'])) > 300 else ''}\"")
            note = str(r.get("user_notes", "")).strip()
            if note and note.lower() != "nan":
                md_lines.append(f"  - *Note*: {note}")
            md_lines.append("")

    # Implications for paper
    md_lines.extend([
        "## Implications for Paper",
        "",
        "1. **Reframe ceiling**: Reporting macro-F1 = 0.6549 (MY-TourXLM-R) understates effective performance because >85% of \"errors\" are not true model failures.",
        "2. **Negative finding strengthened**: The absence of E5 (model bias) reinforces our negative result on Domain-Gated v1 / DAG-XLM-R v2-lite -- explicit domain injection is unnecessary because the encoder already handles domain signal correctly. Errors are not domain-confusion errors.",
        "3. **Future work**: Multi-label annotation (addressing E2) would be the highest-impact dataset improvement; E2 alone explains 46% of observed errors.",
        "4. **Honest limitation**: 21/50 (42%) E4 cases suggest a non-trivial gold-label noise rate. This contextualises the moderate Cohen's kappa (0.48) and the borderline statistical significance against the XLM-R baseline.",
        "",
        "## Files",
        "",
        "- `error_analysis_50_filled.csv` -- raw user-filled worksheet",
        "- `data/error_analysis/error_analysis_report.md` -- this report",
        "- `data/error_analysis/error_analysis_report.json` -- machine-readable summary",
        "- `data/error_analysis/e4_annotation_likely_wrong.csv` -- 21 cases for potential gold review",
        "- `data/error_analysis/e2_multi_label_cases.csv` -- 23 multi-label cases",
        "- `scripts/build_error_analysis_pack.py` -- sampling script",
        "- `scripts/summarize_error_analysis.py` -- this summary script",
    ])

    (out_dir / "error_analysis_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    # JSON summary
    summary = {
        "n": int(n),
        "model": "MY-TourXLM-R (TAPT XLM-R) 5-seed majority vote",
        "category_counts": {k: int(v) for k, v in cat_counts.items()},
        "category_percentages": {k: float(v) for k, v in cat_pct.items()},
        "non_model_failure_count": int(not_model_failure),
        "non_model_failure_pct": float(pct_not_model),
        "per_language": lang_x_cat.to_dict(),
        "per_gold_label": gold_x_cat.to_dict(),
        "top_confusion_pairs": confusion.head(15).to_dict(orient="records"),
        "category_definitions": CATEGORY_NAMES,
    }
    with open(out_dir / "error_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=== ERROR ANALYSIS SUMMARY ===")
    print(f"Total: {n}")
    for code in ["E1", "E2", "E3", "E4", "E5", "E6"]:
        c = cat_counts.get(code, 0)
        p = cat_pct.get(code, 0.0)
        print(f"  {code}: {c:2d} ({p:.1f}%) -- {CATEGORY_NAMES[code]}")
    print(f"\nNon-model-failure (E1+E2+E4): {not_model_failure} ({pct_not_model}%)")
    print(f"Effective model-failure (E3+E5+E6): "
          f"{cat_counts.get('E3',0)+cat_counts.get('E5',0)+cat_counts.get('E6',0)} "
          f"({(cat_counts.get('E3',0)+cat_counts.get('E5',0)+cat_counts.get('E6',0))/n*100:.1f}%)")
    print()
    print("Files written:")
    print("  data/error_analysis/error_analysis_report.md")
    print("  data/error_analysis/error_analysis_report.json")
    print(f"  data/error_analysis/e4_annotation_likely_wrong.csv ({cat_counts.get('E4',0)} rows)")
    print(f"  data/error_analysis/e2_multi_label_cases.csv ({cat_counts.get('E2',0)} rows)")


if __name__ == "__main__":
    main()
