from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE_WORKSHEET = ROOT / "data" / "round5_multilabel_annotation" / "expansion_2026-05-13" / "round5_expansion_annotation_worksheet_1000.csv"
OUT_DIR = ROOT / "data" / "round5_multilabel_annotation" / "expansion_review_2026-05-13"

ANNOTATOR_FILES = {
    "a1": ROOT / "round5_expansion_annotation_filled_1000.xlsx",
    "a2": ROOT / "round5_expansion_annotation_filled_1000 的第二个人.xlsx",
    "a3": ROOT / "round5_expansion_annotation_filled_1000的第3个人.xlsx",
    "a4": ROOT / "round5_expansion_annotation_filled_1000的第四个人.txt",
    "a5": ROOT / "round5_expansion_annotation_filled_1000的第五个人的.xlsx",
}

ID_COL = "round5_expansion_id"
BASE_COLS = [
    ID_COL,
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
    "text_len",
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

VALID_SENTIMENTS = ["negative", "neutral", "positive", "unclear"]
VALID_TOPICS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
EMPTY_TOPICS = {"", "nan", "none", "no_secondary", "no secondary", "no-secondary"}
VALID_MULTI = {"yes", "no", "unclear"}
VALID_CONFIDENCE = {"high", "medium", "low", ""}
VALID_ADJUDICATION = {"yes", "no", "unclear", ""}


def norm(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def read_worksheet(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".txt":
        return read_loose_txt_export(path)
    xl = pd.ExcelFile(path)
    sheet = "Worksheet" if "Worksheet" in xl.sheet_names else xl.sheet_names[0]
    return pd.read_excel(path, sheet_name=sheet, dtype=str).fillna("")


def read_loose_txt_export(path: Path) -> pd.DataFrame:
    rows = []
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        return pd.DataFrame()
    expected_header = [
        ID_COL,
        "text",
        "round5_sentiment",
        "round5_primary_topic",
        "round5_secondary_topic_optional",
        "round5_third_topic_optional",
        "is_multi_label",
        "annotation_confidence",
        "needs_adjudication",
        "annotator_notes",
    ]
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) < len(expected_header):
            continue
        row_id = parts[0].strip()
        annotation_values = [item.strip() for item in parts[-8:]]
        text_value = ",".join(parts[1:-8]).strip()
        rows.append([row_id, text_value] + annotation_values)
    return pd.DataFrame(rows, columns=expected_header).fillna("")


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
    return tuple(label for label in VALID_TOPICS if label in topics)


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

    if sentiment not in VALID_SENTIMENTS:
        issues.append("invalid_or_missing_sentiment")
    if primary not in VALID_TOPICS:
        issues.append("invalid_or_missing_primary_topic")
    for col_name, value in [("secondary", secondary), ("third", third)]:
        if value not in VALID_TOPICS and value not in EMPTY_TOPICS:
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
    return issues


def jaccard(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    set_a = set(a)
    set_b = set(b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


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


def most_common(values: list[str]) -> tuple[str, int, bool]:
    counts = Counter(values)
    if not counts:
        return "", 0, True
    max_count = max(counts.values())
    winners = sorted([value for value, count in counts.items() if count == max_count])
    return winners[0], max_count, len(winners) > 1


def label_votes(topic_sets: list[tuple[str, ...]]) -> dict[str, int]:
    return {label: sum(label in item for item in topic_sets) for label in VALID_TOPICS}


def read_all() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    base = pd.read_csv(BASE_WORKSHEET, dtype=str).fillna("")
    base = base[[col for col in BASE_COLS if col in base.columns]].drop_duplicates(ID_COL)

    frames: dict[str, pd.DataFrame] = {}
    expected_ids = set(base[ID_COL])
    for name, path in ANNOTATOR_FILES.items():
        df = read_worksheet(path)
        if ID_COL not in df.columns:
            raise ValueError(f"{name} missing {ID_COL}: {path}")
        df = df.drop_duplicates(ID_COL).copy()
        missing_cols = [col for col in ANNOTATION_COLS if col not in df.columns]
        if missing_cols:
            raise ValueError(f"{name} missing columns {missing_cols}: {path}")
        ids = set(df[ID_COL])
        if ids != expected_ids:
            # Some spreadsheet-to-text exports lose rows when review text contains line breaks.
            # Keep processing by aligning to the base worksheet; missing rows become blank labels
            # and are automatically routed to final adjudication.
            df = base[[ID_COL]].merge(df, on=ID_COL, how="left").fillna("")
            if ids - expected_ids:
                df = df[df[ID_COL].isin(expected_ids)].copy()
        for col in ANNOTATION_COLS:
            df[col] = df[col].map(norm)
        df[f"{name}_topic_set"] = df.apply(topic_set, axis=1)
        df[f"{name}_topic_set_str"] = df[f"{name}_topic_set"].map(lambda item: ";".join(item))
        df[f"{name}_issues"] = df.apply(validate_row, axis=1)
        df[f"{name}_issues_str"] = df[f"{name}_issues"].map(lambda item: ";".join(item))
        frames[name] = df
    return base, frames


def build_outputs() -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base, frames = read_all()

    merged = base.copy()
    for name, df in frames.items():
        cols = [ID_COL] + ANNOTATION_COLS + [
            f"{name}_topic_set",
            f"{name}_topic_set_str",
            f"{name}_issues",
            f"{name}_issues_str",
        ]
        part = df[cols].copy()
        part = part.rename(columns={col: f"{name}_{col}" for col in ANNOTATION_COLS})
        merged = merged.merge(part, on=ID_COL, how="left")

    vote_rows = []
    for _, row in merged.iterrows():
        sentiments = [norm(row[f"{name}_round5_sentiment"]) for name in ANNOTATOR_FILES]
        sentiment_winner, sentiment_vote_count, sentiment_tie = most_common(sentiments)
        topic_sets = [row[f"{name}_topic_set"] for name in ANNOTATOR_FILES]
        votes = label_votes(topic_sets)
        majority_topics = tuple(label for label in VALID_TOPICS if votes[label] >= 3)
        borderline_topics = tuple(label for label in VALID_TOPICS if votes[label] == 2)
        issue_flags = []
        adjudication_flags = []
        for name in ANNOTATOR_FILES:
            issue_value = row[f"{name}_issues_str"]
            if issue_value:
                issue_flags.append(f"{name}:{issue_value}")
            if norm(row[f"{name}_needs_adjudication"]) in {"yes", "unclear"}:
                adjudication_flags.append(f"{name}:needs_adjudication={row[f'{name}_needs_adjudication']}")
            if norm(row[f"{name}_annotation_confidence"]) == "low":
                adjudication_flags.append(f"{name}:confidence=low")

        needs_final = (
            sentiment_vote_count < 3
            or sentiment_tie
            or len(majority_topics) == 0
            or len(borderline_topics) > 0
            or len(issue_flags) > 0
            or len(adjudication_flags) > 0
        )

        vote_rows.append(
            {
                ID_COL: row[ID_COL],
                "sentiment_votes": ";".join(sentiments),
                "majority_sentiment": sentiment_winner,
                "majority_sentiment_vote_count": sentiment_vote_count,
                "sentiment_tie": sentiment_tie,
                "topic_vote_counts": json.dumps(votes, ensure_ascii=False),
                "majority_topic_set": ";".join(majority_topics),
                "borderline_topics_2_votes": ";".join(borderline_topics),
                "max_topic_vote": max(votes.values()) if votes else 0,
                "issue_flags": " | ".join(issue_flags),
                "adjudication_flags": " | ".join(adjudication_flags),
                "needs_final_adjudication": needs_final,
            }
        )

    votes_df = pd.DataFrame(vote_rows)
    merged = merged.merge(votes_df, on=ID_COL, how="left")

    provisional = build_provisional_gold(merged)
    auto = provisional[~provisional["needs_final_adjudication"]].copy()
    adjudication = build_adjudication_worksheet(merged)
    summary = build_summary(merged, frames, auto, adjudication)

    all_csv = OUT_DIR / "round5_expansion_five_annotator_comparison_all.csv"
    provisional_csv = OUT_DIR / "round5_expansion_provisional_majority_gold_all_rows.csv"
    auto_csv = OUT_DIR / "round5_expansion_auto_accept_rows.csv"
    adjudication_csv = OUT_DIR / "round5_expansion_adjudication_worksheet.csv"
    adjudication_xlsx = OUT_DIR / "round5_expansion_adjudication_worksheet.xlsx"
    summary_json = OUT_DIR / "round5_expansion_five_annotator_summary.json"
    report_md = OUT_DIR / "round5_expansion_five_annotator_report.md"

    export_all = merged.copy()
    for name in ANNOTATOR_FILES:
        export_all[f"{name}_topic_set"] = export_all[f"{name}_topic_set_str"]
        export_all = export_all.drop(columns=[f"{name}_issues"], errors="ignore")
    export_all.to_csv(all_csv, index=False, encoding="utf-8-sig")
    provisional.to_csv(provisional_csv, index=False, encoding="utf-8-sig")
    auto.to_csv(auto_csv, index=False, encoding="utf-8-sig")
    adjudication.to_csv(adjudication_csv, index=False, encoding="utf-8-sig")
    write_adjudication_xlsx(adjudication_xlsx, adjudication)
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report_md.write_text(build_report(summary), encoding="utf-8")

    return {
        "summary": summary,
        "all_csv": str(all_csv),
        "provisional_csv": str(provisional_csv),
        "auto_csv": str(auto_csv),
        "adjudication_csv": str(adjudication_csv),
        "adjudication_xlsx": str(adjudication_xlsx),
        "summary_json": str(summary_json),
        "report_md": str(report_md),
    }


def build_provisional_gold(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in merged.iterrows():
        topics = [item for item in str(row["majority_topic_set"]).split(";") if item]
        rows.append(
            {
                ID_COL: row[ID_COL],
                "text": row.get("text", ""),
                "lang_group_final": row.get("lang_group_final", ""),
                "domain": row.get("domain", ""),
                "final_sentiment_candidate": row["majority_sentiment"],
                "final_primary_topic_candidate": topics[0] if len(topics) >= 1 else "",
                "final_secondary_topic_optional_candidate": topics[1] if len(topics) >= 2 else "no_secondary",
                "final_third_topic_optional_candidate": topics[2] if len(topics) >= 3 else "no_secondary",
                "final_is_multi_label_candidate": "yes" if len(topics) >= 2 else "no",
                "needs_final_adjudication": bool(row["needs_final_adjudication"]),
                "topic_vote_counts": row["topic_vote_counts"],
                "borderline_topics_2_votes": row["borderline_topics_2_votes"],
                "issue_flags": row["issue_flags"],
                "adjudication_flags": row["adjudication_flags"],
            }
        )
    return pd.DataFrame(rows)


def build_adjudication_worksheet(merged: pd.DataFrame) -> pd.DataFrame:
    subset = merged[merged["needs_final_adjudication"]].copy()
    for col in [
        "final_sentiment",
        "final_primary_topic",
        "final_secondary_topic_optional",
        "final_third_topic_optional",
        "final_is_multi_label",
        "final_confidence",
        "final_notes",
    ]:
        subset[col] = ""
    keep_cols = [
        ID_COL,
        "text",
        "lang_group_final",
        "domain",
        "majority_sentiment",
        "majority_sentiment_vote_count",
        "topic_vote_counts",
        "majority_topic_set",
        "borderline_topics_2_votes",
        "issue_flags",
        "adjudication_flags",
        "final_sentiment",
        "final_primary_topic",
        "final_secondary_topic_optional",
        "final_third_topic_optional",
        "final_is_multi_label",
        "final_confidence",
        "final_notes",
    ]
    return subset[[col for col in keep_cols if col in subset.columns]].copy()


def build_summary(
    merged: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    auto: pd.DataFrame,
    adjudication: pd.DataFrame,
) -> dict[str, object]:
    pairwise = {}
    for left, right in itertools.combinations(ANNOTATOR_FILES.keys(), 2):
        sentiments_left = merged[f"{left}_round5_sentiment"].map(norm).tolist()
        sentiments_right = merged[f"{right}_round5_sentiment"].map(norm).tolist()
        topic_jaccards = [
            jaccard(a, b) for a, b in zip(merged[f"{left}_topic_set"], merged[f"{right}_topic_set"])
        ]
        pairwise[f"{left}_vs_{right}"] = {
            "sentiment_raw_agreement": sum(a == b for a, b in zip(sentiments_left, sentiments_right)) / len(merged),
            "sentiment_kappa": cohen_kappa(sentiments_left, sentiments_right, VALID_SENTIMENTS + [""]),
            "topic_set_exact_agreement": (merged[f"{left}_topic_set_str"] == merged[f"{right}_topic_set_str"]).mean(),
            "topic_set_mean_jaccard": sum(topic_jaccards) / len(topic_jaccards),
        }

    issue_counts = {
        name: int((df[f"{name}_issues_str"] != "").sum()) for name, df in frames.items()
    }
    sentiment_distributions = {
        name: df["round5_sentiment"].replace("", "<blank>").value_counts().to_dict()
        for name, df in frames.items()
    }
    multi_label_distributions = {
        name: df["is_multi_label"].replace("", "<blank>").value_counts().to_dict()
        for name, df in frames.items()
    }

    return {
        "n_rows": int(len(merged)),
        "n_annotators": len(ANNOTATOR_FILES),
        "annotator_files": {name: str(path.relative_to(ROOT)) for name, path in ANNOTATOR_FILES.items()},
        "quality_issue_rows_by_annotator": issue_counts,
        "sentiment_distributions": sentiment_distributions,
        "multi_label_distributions": multi_label_distributions,
        "auto_accept_rows": int(len(auto)),
        "needs_final_adjudication_rows": int(len(adjudication)),
        "needs_final_adjudication_ratio": float(len(adjudication) / len(merged)),
        "majority_sentiment_distribution": merged["majority_sentiment"].value_counts().to_dict(),
        "majority_topic_set_distribution_top20": merged["majority_topic_set"].value_counts().head(20).to_dict(),
        "pairwise_agreement": pairwise,
    }


def build_report(summary: dict[str, object]) -> str:
    lines = [
        "# Round 5 Expansion Five-Annotator Review",
        "",
        f"- Rows: {summary['n_rows']}",
        f"- Annotators: {summary['n_annotators']}",
        f"- Auto-accept rows: {summary['auto_accept_rows']}",
        f"- Needs final adjudication: {summary['needs_final_adjudication_rows']} ({summary['needs_final_adjudication_ratio']:.1%})",
        "",
        "## Quality Issue Rows by Annotator",
    ]
    for name, count in summary["quality_issue_rows_by_annotator"].items():
        lines.append(f"- {name}: {count}")
    lines.extend(["", "## Pairwise Agreement"])
    for pair, values in summary["pairwise_agreement"].items():
        lines.append(
            f"- {pair}: sentiment_agreement={values['sentiment_raw_agreement']:.3f}, "
            f"sentiment_kappa={values['sentiment_kappa']:.3f}, "
            f"topic_exact={values['topic_set_exact_agreement']:.3f}, "
            f"topic_jaccard={values['topic_set_mean_jaccard']:.3f}"
        )
    return "\n".join(lines) + "\n"


def write_adjudication_xlsx(path: Path, adjudication: pd.DataFrame) -> None:
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        adjudication.to_excel(writer, sheet_name="Adjudication", index=False)
        workbook = writer.book
        ws = writer.sheets["Adjudication"]
        header_fmt = workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1})
        fill_fmt = workbook.add_format({"bg_color": "#FFF2CC", "border": 1, "text_wrap": True, "valign": "top"})
        text_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})
        for col_idx, col_name in enumerate(adjudication.columns):
            ws.write(0, col_idx, col_name, header_fmt)
            if col_name == "text":
                ws.set_column(col_idx, col_idx, 70, text_fmt)
            elif col_name.startswith("final_"):
                ws.set_column(col_idx, col_idx, 24, fill_fmt)
            else:
                ws.set_column(col_idx, col_idx, 22, text_fmt)
        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, len(adjudication), len(adjudication.columns) - 1)


def main() -> None:
    outputs = build_outputs()
    print(json.dumps(outputs["summary"], ensure_ascii=False, indent=2))
    print("Wrote:")
    for key in ["all_csv", "provisional_csv", "auto_csv", "adjudication_csv", "adjudication_xlsx", "summary_json", "report_md"]:
        print(f"- {outputs[key]}")


if __name__ == "__main__":
    main()
