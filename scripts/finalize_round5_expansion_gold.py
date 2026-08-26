from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ADJUDICATION_FINAL_XLSX = ROOT / "round5_expansion_adjudication_worksheet_final.xlsx"
EXPANSION_REVIEW_DIR = ROOT / "data" / "round5_multilabel_annotation" / "expansion_review_2026-05-13"
PROVISIONAL_CSV = EXPANSION_REVIEW_DIR / "round5_expansion_provisional_majority_gold_all_rows.csv"
COMPARISON_CSV = EXPANSION_REVIEW_DIR / "round5_expansion_five_annotator_comparison_all.csv"
KEYS_CSV = ROOT / "data" / "round5_multilabel_annotation" / "expansion_2026-05-13" / "round5_expansion_annotation_keys_do_not_share.csv"
OUT_DIR = ROOT / "data" / "round5_multilabel_annotation" / "expansion_final_gold_2026-05-13"

ROUND4_ML_DIR = ROOT / "data" / "complaint_multilabel_round4"
SPLIT_FILES = {
    "train": ROUND4_ML_DIR / "train.csv",
    "val": ROUND4_ML_DIR / "val.csv",
    "test": ROUND4_ML_DIR / "test.csv",
    "natural_audit": ROUND4_ML_DIR / "natural_audit.csv",
}

ID_COL = "round5_expansion_id"
LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
VALID_SENTIMENT = {"negative", "neutral", "positive", "unclear"}
EMPTY_TOPIC = {"", "no_secondary", "nan", "none"}
VALID_CONFIDENCE = {"high", "medium", "low", "auto_high", "auto_medium"}


def norm(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def norm_lower(value: object) -> str:
    return norm(value).lower()


def text_hash(text: object) -> str:
    normalized = re.sub(r"\s+", " ", norm(text)).strip().lower()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def clean_topic(value: object) -> str:
    value = norm_lower(value)
    return "no_secondary" if value in EMPTY_TOPIC else value


def ordered_topics(row: pd.Series, prefix: str = "final") -> list[str]:
    topics: list[str] = []
    for col in [
        f"{prefix}_primary_topic",
        f"{prefix}_secondary_topic_optional",
        f"{prefix}_third_topic_optional",
    ]:
        value = clean_topic(row.get(col, ""))
        if value in LABELS and value not in topics:
            topics.append(value)
    return topics


def validate_final_row(row: pd.Series) -> list[str]:
    issues: list[str] = []
    sentiment = norm_lower(row.get("final_sentiment", ""))
    primary = clean_topic(row.get("final_primary_topic", ""))
    secondary = clean_topic(row.get("final_secondary_topic_optional", ""))
    third = clean_topic(row.get("final_third_topic_optional", ""))
    is_multi = norm_lower(row.get("final_is_multi_label", ""))
    confidence = norm_lower(row.get("final_confidence", ""))
    topics = ordered_topics(row)

    if sentiment not in VALID_SENTIMENT:
        issues.append("invalid_final_sentiment")
    if primary not in LABELS:
        issues.append("invalid_final_primary_topic")
    if secondary not in LABELS and secondary != "no_secondary":
        issues.append("invalid_final_secondary_topic")
    if third not in LABELS and third != "no_secondary":
        issues.append("invalid_final_third_topic")
    if is_multi not in {"yes", "no"}:
        issues.append("invalid_final_is_multi_label")
    if confidence not in VALID_CONFIDENCE:
        issues.append("invalid_final_confidence")
    if is_multi == "yes" and len(topics) < 2:
        issues.append("multi_yes_but_less_than_two_topics")
    if is_multi == "no" and len(topics) > 1:
        issues.append("multi_no_but_multiple_topics")
    return issues


def build_split_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for split, path in SPLIT_FILES.items():
        if not path.exists():
            continue
        df = pd.read_csv(path, dtype=str).fillna("")
        for _, row in df.iterrows():
            lookup[text_hash(row.get("text", ""))] = split
    return lookup


def count_issues(series: pd.Series) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in series.fillna("").astype(str):
        for issue in [part for part in value.split(";") if part]:
            counts[issue] = counts.get(issue, 0) + 1
    return counts


def write_final_xlsx(path: Path, final: pd.DataFrame) -> None:
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        final.to_excel(writer, sheet_name="FinalGold", index=False)
        summary = pd.DataFrame(
            [
                ["n_rows", len(final)],
                ["validation_issue_rows", int((final["validation_issues_str"] != "").sum())],
                ["safe_for_train_extension_rows", int(final["safe_for_train_extension"].sum())],
                ["safe_for_complaint_training_rows", int(final["safe_for_complaint_training"].sum())],
            ],
            columns=["item", "value"],
        )
        summary.to_excel(writer, sheet_name="Summary", index=False)
        workbook = writer.book
        for sheet_name, df in [("FinalGold", final), ("Summary", summary)]:
            ws = writer.sheets[sheet_name]
            header_fmt = workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1})
            text_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})
            for col_idx, col_name in enumerate(df.columns):
                ws.write(0, col_idx, col_name, header_fmt)
                width = 70 if col_name == "text" else min(max(len(str(col_name)) + 4, 16), 35)
                ws.set_column(col_idx, col_idx, width, text_fmt)
            ws.freeze_panes(1, 0)
            ws.autofilter(0, 0, len(df), max(len(df.columns) - 1, 0))


def build_report(summary: dict[str, object]) -> str:
    lines = [
        "# Round 5 Expansion Final Gold Report",
        "",
        f"- Final rows: {summary['n_final_rows']}",
        f"- Manual adjudicated rows: {summary['n_manual_adjudicated']}",
        f"- Auto-majority rows: {summary['n_auto_majority']}",
        f"- Validation issue rows: {summary['n_validation_issue_rows']}",
        f"- Safe complaint-training rows: {summary['safe_for_complaint_training_rows']}",
        f"- Positive/unclear excluded from complaint training: {summary['positive_or_unclear_excluded_from_complaint_training']}",
        "",
        "## Sentiment Distribution",
    ]
    for label, count in summary["sentiment_distribution"].items():
        lines.append(f"- {label}: {count}")
    lines.extend(["", "## Topic Positive Counts"])
    for label, count in summary["topic_label_positive_counts"].items():
        lines.append(f"- {label}: {count}")
    return "\n".join(lines) + "\n"


def build_final_gold() -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    provisional = pd.read_csv(PROVISIONAL_CSV, dtype=str).fillna("")
    comparison = pd.read_csv(COMPARISON_CSV, dtype=str).fillna("")
    keys = pd.read_csv(KEYS_CSV, dtype=str).fillna("")
    adjudicated = pd.read_excel(ADJUDICATION_FINAL_XLSX, sheet_name="Adjudication", dtype=str).fillna("")

    required = [
        ID_COL,
        "final_sentiment",
        "final_primary_topic",
        "final_secondary_topic_optional",
        "final_third_topic_optional",
        "final_is_multi_label",
        "final_confidence",
        "final_notes",
    ]
    missing = [col for col in required if col not in adjudicated.columns]
    if missing:
        raise ValueError(f"Missing final adjudication columns: {missing}")

    final = provisional.copy()
    final = final.merge(keys.drop(columns=["text"], errors="ignore"), on=ID_COL, how="left")
    comparison_cols = [
        ID_COL,
        "sentiment_votes",
        "topic_vote_counts",
        "majority_topic_set",
        "borderline_topics_2_votes",
        "issue_flags",
        "adjudication_flags",
    ]
    final = final.merge(comparison[[col for col in comparison_cols if col in comparison.columns]], on=ID_COL, how="left")

    final["final_sentiment"] = final["final_sentiment_candidate"]
    final["final_primary_topic"] = final["final_primary_topic_candidate"]
    final["final_secondary_topic_optional"] = final["final_secondary_topic_optional_candidate"].replace("", "no_secondary")
    final["final_third_topic_optional"] = final["final_third_topic_optional_candidate"].replace("", "no_secondary")
    final["final_is_multi_label"] = final["final_is_multi_label_candidate"]
    final["final_confidence"] = "auto_high"
    final["final_notes"] = "accepted from five-annotator majority; no final adjudication needed"
    final["final_source"] = "five_annotator_auto_majority"

    adjudicated = adjudicated[required].set_index(ID_COL)
    final = final.set_index(ID_COL, drop=False)
    for row_id, row in adjudicated.iterrows():
        if row_id not in final.index:
            raise ValueError(f"Adjudication row ID not found in provisional data: {row_id}")
        for col in required:
            if col == ID_COL:
                continue
            final.loc[row_id, col] = row[col]
        final.loc[row_id, "final_source"] = "manual_final_adjudication"
    final = final.reset_index(drop=True)

    for col in [
        "final_sentiment",
        "final_primary_topic",
        "final_secondary_topic_optional",
        "final_third_topic_optional",
        "final_is_multi_label",
        "final_confidence",
    ]:
        final[col] = final[col].map(norm_lower)
    final["final_secondary_topic_optional"] = final["final_secondary_topic_optional"].map(clean_topic)
    final["final_third_topic_optional"] = final["final_third_topic_optional"].map(clean_topic)
    final["final_notes"] = final["final_notes"].map(norm)

    final["final_topic_set"] = final.apply(lambda row: ";".join(ordered_topics(row)), axis=1)
    final["final_label_count"] = final["final_topic_set"].map(lambda value: 0 if not value else len(value.split(";")))
    for label in LABELS:
        final[f"ml_{label}"] = final["final_topic_set"].map(lambda value, label=label: int(label in value.split(";")))

    final["validation_issues"] = final.apply(validate_final_row, axis=1)
    final["validation_issues_str"] = final["validation_issues"].map(lambda issues: ";".join(issues))

    split_lookup = build_split_lookup()
    final["text_hash"] = final["text"].map(text_hash)
    final["original_round4_split_by_text"] = final["text_hash"].map(split_lookup).fillna("not_in_round4_multilabel_split")
    final["do_not_train_reason"] = final["original_round4_split_by_text"].map(
        lambda split: "" if split in {"train", "not_in_round4_multilabel_split"} else f"overlaps_original_{split}"
    )
    final["safe_for_train_extension"] = final["do_not_train_reason"].eq("")
    final["safe_for_complaint_training"] = final["safe_for_train_extension"] & final["final_sentiment"].isin(["negative", "neutral"])
    final = final.drop(columns=["validation_issues"], errors="ignore")

    final_csv = OUT_DIR / "round5_expansion_final_gold_1000.csv"
    final_xlsx = OUT_DIR / "round5_expansion_final_gold_1000.xlsx"
    train_extension_csv = OUT_DIR / "round5_expansion_train_extension_safe_only.csv"
    do_not_train_csv = OUT_DIR / "round5_expansion_do_not_train_overlap_or_positive.csv"
    summary_json = OUT_DIR / "round5_expansion_final_gold_summary.json"
    report_md = OUT_DIR / "round5_expansion_final_gold_report.md"

    final.to_csv(final_csv, index=False, encoding="utf-8-sig")
    final[final["safe_for_complaint_training"]].to_csv(train_extension_csv, index=False, encoding="utf-8-sig")
    final[~final["safe_for_complaint_training"]].to_csv(do_not_train_csv, index=False, encoding="utf-8-sig")
    write_final_xlsx(final_xlsx, final)

    summary = {
        "n_final_rows": int(len(final)),
        "n_manual_adjudicated": int((final["final_source"] == "manual_final_adjudication").sum()),
        "n_auto_majority": int((final["final_source"] == "five_annotator_auto_majority").sum()),
        "n_validation_issue_rows": int((final["validation_issues_str"] != "").sum()),
        "validation_issue_counts": count_issues(final["validation_issues_str"]),
        "sentiment_distribution": final["final_sentiment"].value_counts().sort_index().to_dict(),
        "topic_label_positive_counts": {label: int(final[f"ml_{label}"].sum()) for label in LABELS},
        "label_count_distribution": final["final_label_count"].value_counts().sort_index().to_dict(),
        "multi_label_distribution": final["final_is_multi_label"].value_counts().sort_index().to_dict(),
        "language_distribution": final["lang_group_final"].value_counts().sort_index().to_dict(),
        "domain_distribution": final["domain"].value_counts().sort_index().to_dict(),
        "original_split_overlap": final["original_round4_split_by_text"].value_counts().sort_index().to_dict(),
        "safe_for_train_extension_rows": int(final["safe_for_train_extension"].sum()),
        "safe_for_complaint_training_rows": int(final["safe_for_complaint_training"].sum()),
        "positive_or_unclear_excluded_from_complaint_training": int(
            (final["safe_for_train_extension"] & ~final["final_sentiment"].isin(["negative", "neutral"])).sum()
        ),
        "outputs": {
            "final_csv": str(final_csv.relative_to(ROOT)),
            "final_xlsx": str(final_xlsx.relative_to(ROOT)),
            "train_extension_csv": str(train_extension_csv.relative_to(ROOT)),
            "do_not_train_csv": str(do_not_train_csv.relative_to(ROOT)),
        },
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report_md.write_text(build_report(summary), encoding="utf-8")

    return {
        "summary": summary,
        "final_csv": str(final_csv),
        "final_xlsx": str(final_xlsx),
        "train_extension_csv": str(train_extension_csv),
        "do_not_train_csv": str(do_not_train_csv),
        "summary_json": str(summary_json),
        "report_md": str(report_md),
    }


def main() -> None:
    outputs = build_final_gold()
    print(json.dumps(outputs["summary"], ensure_ascii=False, indent=2))
    print("Wrote:")
    for key in ["final_csv", "final_xlsx", "train_extension_csv", "do_not_train_csv", "summary_json", "report_md"]:
        print(f"- {outputs[key]}")


if __name__ == "__main__":
    main()
