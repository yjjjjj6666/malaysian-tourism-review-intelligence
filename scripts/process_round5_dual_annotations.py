from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ANNOTATOR_A_FILE = ROOT / "round5_multilabel_annotation_filled 1.xlsx"
ANNOTATOR_B_FILE = ROOT / "round5_multilabel_annotation_filled 2.xlsx"
ANNOTATOR_A_CSV = ROOT / "round5_multilabel_annotation_filled_worksheet 1.csv"
OUT_DIR = ROOT / "data" / "round5_multilabel_annotation" / "review_2026-05-12"

VALID_SENTIMENT = {"negative", "neutral", "positive", "unclear"}
VALID_TOPICS = {
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
}
EMPTY_TOPIC = {"", "nan", "none", "no_secondary", "no secondary", "no-secondary"}
VALID_MULTI = {"yes", "no", "unclear"}
VALID_CONFIDENCE = {"high", "medium", "low", ""}
VALID_ADJUDICATION = {"yes", "no", "unclear", ""}


BASE_COLS = [
    "round5_id",
    "sampling_bucket",
    "text",
    "lang_group_final",
    "domain",
    "rating",
    "source",
    "item_name",
    "city",
    "sampling_reason",
    "cue_label_count",
    "cue_labels_detected",
]

ANNOTATION_COLS = [
    "round5_sentiment",
    "round5_primary_topic",
    "round5_secondary_topic_optional",
    "round5_third_topic_optional",
    "is_multi_label",
    "annotation_confidence",
    "needs_adjudication",
    "annotator_notes",
]


def norm(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def read_worksheet(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, dtype=str).fillna("")
    return pd.read_excel(path, sheet_name="Worksheet", dtype=str).fillna("")


def topic_set(row: pd.Series) -> tuple[str, ...]:
    topics: list[str] = []
    for col in [
        "round5_primary_topic",
        "round5_secondary_topic_optional",
        "round5_third_topic_optional",
    ]:
        value = norm(row.get(col, ""))
        if value in VALID_TOPICS and value not in topics:
            topics.append(value)
    return tuple(sorted(topics))


def validate_row(row: pd.Series) -> list[str]:
    issues: list[str] = []
    sentiment = norm(row.get("round5_sentiment", ""))
    primary = norm(row.get("round5_primary_topic", ""))
    secondary = norm(row.get("round5_secondary_topic_optional", ""))
    third = norm(row.get("round5_third_topic_optional", ""))
    multi = norm(row.get("is_multi_label", ""))
    confidence = norm(row.get("annotation_confidence", ""))
    adjudication = norm(row.get("needs_adjudication", ""))
    topics = topic_set(row)

    if sentiment not in VALID_SENTIMENT:
        issues.append("invalid_or_missing_sentiment")
    if primary not in VALID_TOPICS:
        issues.append("invalid_or_missing_primary_topic")
    for col_name, value in [("secondary", secondary), ("third", third)]:
        if value not in VALID_TOPICS and value not in EMPTY_TOPIC:
            issues.append(f"invalid_{col_name}_topic")
    if multi not in VALID_MULTI:
        issues.append("invalid_or_missing_is_multi_label")
    if confidence not in VALID_CONFIDENCE:
        issues.append("invalid_confidence")
    if adjudication not in VALID_ADJUDICATION:
        issues.append("invalid_needs_adjudication")

    if multi == "yes" and len(topics) < 2:
        issues.append("multi_yes_but_less_than_two_topics")
    if multi == "no" and len(topics) > 1:
        issues.append("multi_no_but_multiple_topics")
    if primary in EMPTY_TOPIC:
        issues.append("primary_cannot_be_no_secondary")
    return issues


def cohen_kappa(labels_a: list[str], labels_b: list[str], labels: list[str]) -> float | None:
    n = len(labels_a)
    if n == 0:
        return None
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    pa = {label: labels_a.count(label) / n for label in labels}
    pb = {label: labels_b.count(label) / n for label in labels}
    expected = sum(pa[label] * pb[label] for label in labels)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def jaccard(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    set_a = set(a)
    set_b = set(b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def build_review_outputs(
    annotator_a_file: Path = ANNOTATOR_A_FILE,
    annotator_b_file: Path = ANNOTATOR_B_FILE,
    annotator_a_csv: Path = ANNOTATOR_A_CSV,
    out_dir: Path = OUT_DIR,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    a = read_worksheet(annotator_a_file)
    b = read_worksheet(annotator_b_file)
    a_csv = read_worksheet(annotator_a_csv)

    a = a.drop_duplicates("round5_id").copy()
    b = b.drop_duplicates("round5_id").copy()
    a_csv = a_csv.drop_duplicates("round5_id").copy()

    if set(a["round5_id"]) != set(b["round5_id"]):
        missing_a = sorted(set(b["round5_id"]) - set(a["round5_id"]))
        missing_b = sorted(set(a["round5_id"]) - set(b["round5_id"]))
        raise ValueError(f"Annotator row id mismatch. Missing in A={missing_a[:5]}, missing in B={missing_b[:5]}")

    csv_matches_a = a[ANNOTATION_COLS].fillna("").astype(str).reset_index(drop=True).equals(
        a_csv[ANNOTATION_COLS].fillna("").astype(str).reset_index(drop=True)
    )

    for prefix, df in [("a", a), ("b", b)]:
        df[f"{prefix}_topic_set"] = df.apply(topic_set, axis=1)
        df[f"{prefix}_topic_set_str"] = df[f"{prefix}_topic_set"].map(lambda x: ";".join(x))
        df[f"{prefix}_issues"] = df.apply(validate_row, axis=1)
        df[f"{prefix}_issues_str"] = df[f"{prefix}_issues"].map(lambda x: ";".join(x))

    a_renamed = a[["round5_id"] + ANNOTATION_COLS + ["a_topic_set", "a_topic_set_str", "a_issues", "a_issues_str"]].copy()
    b_renamed = b[["round5_id"] + ANNOTATION_COLS + ["b_topic_set", "b_topic_set_str", "b_issues", "b_issues_str"]].copy()
    a_renamed = a_renamed.rename(columns={col: f"a_{col}" for col in ANNOTATION_COLS})
    b_renamed = b_renamed.rename(columns={col: f"b_{col}" for col in ANNOTATION_COLS})

    base = a[[c for c in BASE_COLS if c in a.columns]].copy()
    merged = base.merge(a_renamed, on="round5_id", how="left").merge(b_renamed, on="round5_id", how="left")

    merged["sentiment_match"] = merged["a_round5_sentiment"].map(norm) == merged["b_round5_sentiment"].map(norm)
    merged["primary_topic_match"] = merged["a_round5_primary_topic"].map(norm) == merged["b_round5_primary_topic"].map(norm)
    merged["topic_set_match"] = merged["a_topic_set_str"] == merged["b_topic_set_str"]
    merged["topic_jaccard"] = [
        jaccard(a_set, b_set) for a_set, b_set in zip(merged["a_topic_set"], merged["b_topic_set"])
    ]
    merged["any_quality_issue"] = (merged["a_issues_str"] != "") | (merged["b_issues_str"] != "")
    merged["any_adjudication_flag"] = (
        merged["a_needs_adjudication"].map(norm).isin({"yes", "unclear"})
        | merged["b_needs_adjudication"].map(norm).isin({"yes", "unclear"})
        | merged["a_annotation_confidence"].map(norm).eq("low")
        | merged["b_annotation_confidence"].map(norm).eq("low")
    )
    merged["needs_final_adjudication"] = (
        ~merged["sentiment_match"]
        | ~merged["topic_set_match"]
        | merged["any_quality_issue"]
        | merged["any_adjudication_flag"]
    )

    auto_agree = merged[~merged["needs_final_adjudication"]].copy()
    adjudication = merged[merged["needs_final_adjudication"]].copy()

    final_cols = [
        "final_sentiment",
        "final_primary_topic",
        "final_secondary_topic_optional",
        "final_third_topic_optional",
        "final_is_multi_label",
        "final_annotation_confidence",
        "final_notes",
    ]
    for col in final_cols:
        adjudication[col] = ""

    sentiment_labels = ["negative", "neutral", "positive", "unclear", ""]
    sentiment_a = merged["a_round5_sentiment"].map(norm).tolist()
    sentiment_b = merged["b_round5_sentiment"].map(norm).tolist()

    per_label_stats = {}
    for label in sorted(VALID_TOPICS):
        a_binary = [label in x for x in merged["a_topic_set"]]
        b_binary = [label in x for x in merged["b_topic_set"]]
        n = len(a_binary)
        agree = sum(x == y for x, y in zip(a_binary, b_binary))
        per_label_stats[label] = {
            "raw_agreement": agree / n,
            "kappa": cohen_kappa(
                ["yes" if x else "no" for x in a_binary],
                ["yes" if x else "no" for x in b_binary],
                ["yes", "no"],
            ),
            "annotator_a_positive": int(sum(a_binary)),
            "annotator_b_positive": int(sum(b_binary)),
        }

    summary = {
        "n_rows": int(len(merged)),
        "annotator_a_file": str(annotator_a_file.relative_to(ROOT)),
        "annotator_b_file": str(annotator_b_file.relative_to(ROOT)),
        "annotator_a_csv_duplicate_matches_xlsx": bool(csv_matches_a),
        "annotator_a_missing_sentiment": int((merged["a_round5_sentiment"].map(norm) == "").sum()),
        "annotator_b_missing_sentiment": int((merged["b_round5_sentiment"].map(norm) == "").sum()),
        "annotator_a_rows_with_quality_issues": int((merged["a_issues_str"] != "").sum()),
        "annotator_b_rows_with_quality_issues": int((merged["b_issues_str"] != "").sum()),
        "sentiment_raw_agreement": float(merged["sentiment_match"].mean()),
        "sentiment_kappa": cohen_kappa(sentiment_a, sentiment_b, sentiment_labels),
        "primary_topic_raw_agreement": float(merged["primary_topic_match"].mean()),
        "topic_set_exact_agreement": float(merged["topic_set_match"].mean()),
        "topic_set_mean_jaccard": float(merged["topic_jaccard"].mean()),
        "auto_agree_rows": int(len(auto_agree)),
        "needs_final_adjudication_rows": int(len(adjudication)),
        "annotator_a_sentiment_distribution": merged["a_round5_sentiment"].replace("", "<blank>").value_counts().to_dict(),
        "annotator_b_sentiment_distribution": merged["b_round5_sentiment"].replace("", "<blank>").value_counts().to_dict(),
        "annotator_a_multi_distribution": merged["a_is_multi_label"].replace("", "<blank>").value_counts().to_dict(),
        "annotator_b_multi_distribution": merged["b_is_multi_label"].replace("", "<blank>").value_counts().to_dict(),
        "per_label_topic_binary_agreement": per_label_stats,
    }

    all_csv = out_dir / "round5_annotator_comparison_all.csv"
    auto_csv = out_dir / "round5_auto_agreement_rows.csv"
    adjudication_csv = out_dir / "round5_adjudication_worksheet.csv"
    b_fix_csv = out_dir / "round5_annotator_b_fix_required.csv"
    summary_json = out_dir / "round5_dual_annotation_summary.json"
    report_md = out_dir / "round5_dual_annotation_report.md"
    xlsx_path = out_dir / "round5_adjudication_worksheet.xlsx"
    b_fix_xlsx = out_dir / "round5_annotator_b_fix_required.xlsx"

    export_all = merged.copy()
    export_all["a_topic_set"] = export_all["a_topic_set_str"]
    export_all["b_topic_set"] = export_all["b_topic_set_str"]
    export_all.drop(columns=["a_issues", "b_issues"], errors="ignore").to_csv(all_csv, index=False, encoding="utf-8-sig")
    auto_agree.drop(columns=["a_issues", "b_issues"], errors="ignore").to_csv(auto_csv, index=False, encoding="utf-8-sig")
    adjudication.drop(columns=["a_issues", "b_issues"], errors="ignore").to_csv(adjudication_csv, index=False, encoding="utf-8-sig")
    b_fix = merged[merged["b_issues_str"] != ""].copy()
    b_fix["fix_instruction"] = b_fix["b_issues_str"].map(build_b_fix_instruction)
    b_fix.drop(columns=["a_issues", "b_issues"], errors="ignore").to_csv(b_fix_csv, index=False, encoding="utf-8-sig")
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report_md.write_text(build_markdown_report(summary), encoding="utf-8")
    write_adjudication_excel(xlsx_path, adjudication, summary)
    write_fix_excel(b_fix_xlsx, b_fix)

    return {
        "summary": summary,
        "all_csv": all_csv,
        "auto_csv": auto_csv,
        "adjudication_csv": adjudication_csv,
        "b_fix_csv": b_fix_csv,
        "b_fix_xlsx": b_fix_xlsx,
        "summary_json": summary_json,
        "report_md": report_md,
        "xlsx_path": xlsx_path,
    }


def build_markdown_report(summary: dict) -> str:
    label_lines = []
    for label, stats in summary["per_label_topic_binary_agreement"].items():
        label_lines.append(
            f"| {label} | {stats['raw_agreement']:.3f} | "
            f"{stats['kappa'] if stats['kappa'] is not None else 'NA'} | "
            f"{stats['annotator_a_positive']} | {stats['annotator_b_positive']} |"
        )

    return f"""# Round 5 Dual Annotation Review

## Files

- Annotator A: `{summary['annotator_a_file']}`
- Annotator B: `{summary['annotator_b_file']}`
- Annotator A CSV duplicate matches XLSX: `{summary['annotator_a_csv_duplicate_matches_xlsx']}`

## Overall

| Metric | Value |
|---|---:|
| Rows | {summary['n_rows']} |
| Sentiment raw agreement | {summary['sentiment_raw_agreement']:.3f} |
| Sentiment Cohen's kappa | {summary['sentiment_kappa'] if summary['sentiment_kappa'] is not None else 'NA'} |
| Primary topic raw agreement | {summary['primary_topic_raw_agreement']:.3f} |
| Topic-set exact agreement | {summary['topic_set_exact_agreement']:.3f} |
| Topic-set mean Jaccard | {summary['topic_set_mean_jaccard']:.3f} |
| Auto-agree rows | {summary['auto_agree_rows']} |
| Rows needing final adjudication | {summary['needs_final_adjudication_rows']} |

## Quality Issues

| Item | Count |
|---|---:|
| Annotator A missing sentiment | {summary['annotator_a_missing_sentiment']} |
| Annotator B missing sentiment | {summary['annotator_b_missing_sentiment']} |
| Annotator A rows with quality issues | {summary['annotator_a_rows_with_quality_issues']} |
| Annotator B rows with quality issues | {summary['annotator_b_rows_with_quality_issues']} |

## Distributions

Annotator A sentiment: `{summary['annotator_a_sentiment_distribution']}`

Annotator B sentiment: `{summary['annotator_b_sentiment_distribution']}`

Annotator A multi-label: `{summary['annotator_a_multi_distribution']}`

Annotator B multi-label: `{summary['annotator_b_multi_distribution']}`

## Per-label Binary Agreement

| Label | Raw agreement | Cohen's kappa | A positive | B positive |
|---|---:|---:|---:|---:|
{chr(10).join(label_lines)}

## Decision

    Use `round5_adjudication_worksheet.xlsx` for final manual adjudication. Rows in `round5_auto_agreement_rows.csv` can be accepted automatically if you agree with both annotators.

Before final adjudication, ask Annotator B to repair `round5_annotator_b_fix_required.xlsx`, because many rows have structural issues such as missing primary topic or `is_multi_label=no` while multiple topics were filled.
"""


def build_b_fix_instruction(issue_str: str) -> str:
    issues = set(x for x in issue_str.split(";") if x)
    messages: list[str] = []
    if "invalid_or_missing_sentiment" in issues:
        messages.append("Fill round5_sentiment as negative/neutral/positive/unclear.")
    if "invalid_or_missing_primary_topic" in issues or "primary_cannot_be_no_secondary" in issues:
        messages.append("Fill round5_primary_topic with one real topic, not blank/no_secondary.")
    if "multi_no_but_multiple_topics" in issues:
        messages.append("You filled more than one topic; change is_multi_label to yes or remove extra topics.")
    if "multi_yes_but_less_than_two_topics" in issues:
        messages.append("You marked multi-label yes but only one topic is filled; add another topic or change is_multi_label to no.")
    if "invalid_or_missing_is_multi_label" in issues:
        messages.append("Fill is_multi_label as yes/no/unclear.")
    if "invalid_confidence" in issues:
        messages.append("Fill annotation_confidence as high/medium/low.")
    if not messages:
        messages.append("Review this row and correct the listed issue.")
    return " ".join(messages)


def write_adjudication_excel(path: Path, adjudication: pd.DataFrame, summary: dict) -> None:
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        adjudication.to_excel(writer, sheet_name="Adjudication", index=False)
        pd.DataFrame(
            [{"metric": key, "value": json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value}
             for key, value in summary.items() if key != "per_label_topic_binary_agreement"]
        ).to_excel(writer, sheet_name="Summary", index=False)
        pd.DataFrame([
            ["negative", "negative sentiment"],
            ["neutral", "neutral or mixed sentiment"],
            ["positive", "positive sentiment"],
            ["unclear", "cannot decide"],
            ["food", "food quality, taste, menu, drinks"],
            ["service", "staff, queue, waiting, communication"],
            ["facility_condition", "room, building, equipment, broken items"],
            ["cleanliness", "dirty, stains, pests, hygiene"],
            ["value", "price, expensive, value for money"],
            ["location_access", "location, parking, transport, hard to find"],
            ["other", "booking, ticket, refund, rules, other"],
            ["no_secondary", "use only when no secondary/third topic exists"],
        ], columns=["label", "meaning"]).to_excel(writer, sheet_name="Codebook", index=False)

        workbook = writer.book
        ws = writer.sheets["Adjudication"]
        header = workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1})
        final_fmt = workbook.add_format({"bg_color": "#FFF2CC", "border": 1})
        text_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})

        for col_idx, col_name in enumerate(adjudication.columns):
            ws.write(0, col_idx, col_name, header)
            if col_name == "text":
                ws.set_column(col_idx, col_idx, 65, text_fmt)
            elif col_name.startswith("final_"):
                ws.set_column(col_idx, col_idx, 24, final_fmt)
            elif col_name.endswith("notes"):
                ws.set_column(col_idx, col_idx, 36, text_fmt)
            else:
                ws.set_column(col_idx, col_idx, 18)
        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, len(adjudication), max(0, len(adjudication.columns) - 1))


def write_fix_excel(path: Path, b_fix: pd.DataFrame) -> None:
    cols = [
        "round5_id",
        "text",
        "lang_group_final",
        "domain",
        "b_round5_sentiment",
        "b_round5_primary_topic",
        "b_round5_secondary_topic_optional",
        "b_round5_third_topic_optional",
        "b_is_multi_label",
        "b_annotation_confidence",
        "b_needs_adjudication",
        "b_annotator_notes",
        "b_issues_str",
        "fix_instruction",
    ]
    cols = [c for c in cols if c in b_fix.columns]
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        b_fix[cols].to_excel(writer, sheet_name="Fix_Required", index=False)
        workbook = writer.book
        ws = writer.sheets["Fix_Required"]
        header = workbook.add_format({"bold": True, "bg_color": "#F4CCCC", "border": 1})
        text_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})
        editable_fmt = workbook.add_format({"bg_color": "#FFF2CC", "border": 1})
        for col_idx, col_name in enumerate(cols):
            ws.write(0, col_idx, col_name, header)
            if col_name == "text":
                ws.set_column(col_idx, col_idx, 65, text_fmt)
            elif col_name.startswith("b_round5") or col_name.startswith("b_is") or col_name.startswith("b_annotation") or col_name.startswith("b_needs") or col_name.startswith("b_annotator"):
                ws.set_column(col_idx, col_idx, 24, editable_fmt)
            else:
                ws.set_column(col_idx, col_idx, 32, text_fmt)
        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, len(b_fix), max(0, len(cols) - 1))


def main() -> None:
    outputs = build_review_outputs()
    print(json.dumps(outputs["summary"], ensure_ascii=False, indent=2))
    print("Wrote:")
    for key in ["xlsx_path", "adjudication_csv", "auto_csv", "all_csv", "summary_json", "report_md"]:
        print(f"- {outputs[key]}")
    print(f"- {outputs['b_fix_xlsx']}")
    print(f"- {outputs['b_fix_csv']}")


if __name__ == "__main__":
    main()
