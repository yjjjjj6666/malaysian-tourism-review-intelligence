from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from process_round5_dual_annotations import (
    ANNOTATION_COLS,
    ROOT,
    VALID_TOPICS,
    cohen_kappa,
    jaccard,
    norm,
    topic_set,
    validate_row,
)

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]


ANNOTATORS = {
    "a1": ROOT / "round5_multilabel_annotation_filled 1.xlsx",
    "a2": ROOT
    / "data"
    / "round5_multilabel_annotation"
    / "review_2026-05-12_after_b_txt_fix"
    / "round5_annotator_b_corrected_from_txt.xlsx",
    "a3": ROOT / "round5_multilabel_annotation_filled 3.xlsx",
    "a4": ROOT / "round5_multilabel_annotation_filled 4.xlsx",
}

OUT_DIR = ROOT / "data" / "round5_multilabel_annotation" / "four_annotator_review_2026-05-12"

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

VALID_SENTIMENTS = ["negative", "neutral", "positive", "unclear"]


def read_any_workbook(path: Path) -> pd.DataFrame:
    xl = pd.ExcelFile(path)
    sheet = "Worksheet" if "Worksheet" in xl.sheet_names else xl.sheet_names[0]
    return pd.read_excel(path, sheet_name=sheet, dtype=str).fillna("")


def label_votes(topic_sets: list[tuple[str, ...]]) -> dict[str, int]:
    return {label: sum(label in topic_set_value for topic_set_value in topic_sets) for label in LABELS}


def most_common_with_count(values: list[str]) -> tuple[str, int, bool]:
    counts = Counter(values)
    if not counts:
        return "", 0, True
    max_count = max(counts.values())
    winners = sorted([value for value, count in counts.items() if count == max_count])
    return winners[0], max_count, len(winners) > 1


def majority_topic_set(votes: dict[str, int], threshold: int = 3) -> tuple[str, ...]:
    return tuple(label for label in LABELS if votes[label] >= threshold)


def load_all() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    frames: dict[str, pd.DataFrame] = {}
    for name, path in ANNOTATORS.items():
        df = read_any_workbook(path).drop_duplicates("round5_id").copy()
        df[f"{name}_topic_set"] = df.apply(topic_set, axis=1)
        df[f"{name}_topic_set_str"] = df[f"{name}_topic_set"].map(lambda x: ";".join(x))
        df[f"{name}_issues"] = df.apply(validate_row, axis=1)
        df[f"{name}_issues_str"] = df[f"{name}_issues"].map(lambda x: ";".join(x))
        frames[name] = df

    id_sets = {name: set(df["round5_id"]) for name, df in frames.items()}
    first_ids = next(iter(id_sets.values()))
    for name, ids in id_sets.items():
        if ids != first_ids:
            raise ValueError(f"{name} row ids do not match the other annotators")

    base_source = frames["a1"]
    base = base_source[[c for c in BASE_COLS if c in base_source.columns]].copy()

    merged = base
    for name, df in frames.items():
        cols = ["round5_id"] + ANNOTATION_COLS + [
            f"{name}_topic_set",
            f"{name}_topic_set_str",
            f"{name}_issues",
            f"{name}_issues_str",
        ]
        part = df[cols].copy()
        part = part.rename(columns={col: f"{name}_{col}" for col in ANNOTATION_COLS})
        merged = merged.merge(part, on="round5_id", how="left")
    return merged, frames


def build_outputs() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    merged, frames = load_all()

    rows = []
    for _, row in merged.iterrows():
        sentiments = [norm(row[f"{name}_round5_sentiment"]) for name in ANNOTATORS]
        sentiment_winner, sentiment_votes, sentiment_tie = most_common_with_count(sentiments)
        topic_sets = [row[f"{name}_topic_set"] for name in ANNOTATORS]
        votes = label_votes(topic_sets)
        majority_topics = majority_topic_set(votes, threshold=3)
        label_ties = [label for label, count in votes.items() if count == 2]
        max_topic_vote = max(votes.values()) if votes else 0
        issue_flags = []
        for name in ANNOTATORS:
            issue_value = row[f"{name}_issues_str"]
            if issue_value:
                issue_flags.append(f"{name}:{issue_value}")
        adjudication_flags = []
        for name in ANNOTATORS:
            needs = norm(row[f"{name}_needs_adjudication"])
            conf = norm(row[f"{name}_annotation_confidence"])
            if needs in {"yes", "unclear"}:
                adjudication_flags.append(f"{name}:needs_adjudication={needs}")
            if conf == "low":
                adjudication_flags.append(f"{name}:confidence=low")

        needs_final = (
            sentiment_votes < 3
            or sentiment_tie
            or len(label_ties) > 0
            or len(majority_topics) == 0
            or len(issue_flags) > 0
            or len(adjudication_flags) > 0
        )

        rows.append(
            {
                "round5_id": row["round5_id"],
                "sentiment_votes": ";".join(sentiments),
                "majority_sentiment": sentiment_winner,
                "majority_sentiment_vote_count": sentiment_votes,
                "sentiment_tie": sentiment_tie,
                "topic_vote_counts": json.dumps(votes, ensure_ascii=False),
                "majority_topic_set": ";".join(majority_topics),
                "topic_labels_with_2_2_tie": ";".join(label_ties),
                "max_topic_vote": max_topic_vote,
                "issue_flags": " | ".join(issue_flags),
                "adjudication_flags": " | ".join(adjudication_flags),
                "needs_final_adjudication": needs_final,
            }
        )

    majority = pd.DataFrame(rows)
    merged = merged.merge(majority, on="round5_id", how="left")

    for col in [
        "final_sentiment",
        "final_primary_topic",
        "final_secondary_topic_optional",
        "final_third_topic_optional",
        "final_is_multi_label",
        "final_confidence",
        "final_notes",
    ]:
        merged[col] = ""

    auto = merged[~merged["needs_final_adjudication"]].copy()
    adjudication = merged[merged["needs_final_adjudication"]].copy()
    provisional = build_provisional_gold(merged)

    summary = build_summary(merged, frames, auto, adjudication)

    all_csv = OUT_DIR / "round5_four_annotator_comparison_all.csv"
    provisional_csv = OUT_DIR / "round5_provisional_majority_gold_all_rows.csv"
    auto_csv = OUT_DIR / "round5_four_annotator_auto_accept_rows.csv"
    adjudication_csv = OUT_DIR / "round5_four_annotator_adjudication_worksheet.csv"
    adjudication_xlsx = OUT_DIR / "round5_four_annotator_adjudication_worksheet.xlsx"
    summary_json = OUT_DIR / "round5_four_annotator_summary.json"
    report_md = OUT_DIR / "round5_four_annotator_report.md"

    export_all = merged.copy()
    for name in ANNOTATORS:
        export_all[f"{name}_topic_set"] = export_all[f"{name}_topic_set_str"]
        export_all = export_all.drop(columns=[f"{name}_issues"], errors="ignore")
    export_all.to_csv(all_csv, index=False, encoding="utf-8-sig")
    provisional.to_csv(provisional_csv, index=False, encoding="utf-8-sig")
    auto.to_csv(auto_csv, index=False, encoding="utf-8-sig")
    adjudication.to_csv(adjudication_csv, index=False, encoding="utf-8-sig")
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report_md.write_text(build_report(summary), encoding="utf-8")
    write_adjudication_xlsx(adjudication_xlsx, adjudication, summary)

    return {
        "summary": summary,
        "all_csv": all_csv,
        "provisional_csv": provisional_csv,
        "auto_csv": auto_csv,
        "adjudication_csv": adjudication_csv,
        "adjudication_xlsx": adjudication_xlsx,
        "summary_json": summary_json,
        "report_md": report_md,
    }


def build_provisional_gold(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in merged.iterrows():
        topics = [x for x in str(row["majority_topic_set"]).split(";") if x]
        rows.append(
            {
                "round5_id": row["round5_id"],
                "text": row["text"],
                "lang_group_final": row["lang_group_final"],
                "domain": row["domain"],
                "final_sentiment_candidate": row["majority_sentiment"],
                "final_primary_topic_candidate": topics[0] if len(topics) >= 1 else "",
                "final_secondary_topic_optional_candidate": topics[1] if len(topics) >= 2 else "no_secondary",
                "final_third_topic_optional_candidate": topics[2] if len(topics) >= 3 else "no_secondary",
                "final_is_multi_label_candidate": "yes" if len(topics) >= 2 else "no",
                "needs_final_adjudication": row["needs_final_adjudication"],
                "topic_vote_counts": row["topic_vote_counts"],
                "issue_flags": row["issue_flags"],
                "adjudication_flags": row["adjudication_flags"],
            }
        )
    return pd.DataFrame(rows)


def build_summary(merged: pd.DataFrame, frames: dict[str, pd.DataFrame], auto: pd.DataFrame, adjudication: pd.DataFrame) -> dict:
    issue_counts = {}
    sentiment_distributions = {}
    multi_distributions = {}
    for name, df in frames.items():
        issue_counts[name] = int((df[f"{name}_issues_str"] != "").sum())
        sentiment_distributions[name] = df["round5_sentiment"].replace("", "<blank>").value_counts().to_dict()
        multi_distributions[name] = df["is_multi_label"].replace("", "<blank>").value_counts().to_dict()

    pairwise = {}
    for left, right in itertools.combinations(ANNOTATORS.keys(), 2):
        sentiments_left = merged[f"{left}_round5_sentiment"].map(norm).tolist()
        sentiments_right = merged[f"{right}_round5_sentiment"].map(norm).tolist()
        topic_jaccards = [
            jaccard(a, b) for a, b in zip(merged[f"{left}_topic_set"], merged[f"{right}_topic_set"])
        ]
        pairwise[f"{left}_vs_{right}"] = {
            "sentiment_raw_agreement": sum(a == b for a, b in zip(sentiments_left, sentiments_right)) / len(merged),
            "sentiment_kappa": cohen_kappa(sentiments_left, sentiments_right, VALID_SENTIMENTS + [""]),
            "topic_set_exact_agreement": (
                merged[f"{left}_topic_set_str"] == merged[f"{right}_topic_set_str"]
            ).mean(),
            "topic_set_mean_jaccard": sum(topic_jaccards) / len(topic_jaccards),
        }

    return {
        "n_rows": int(len(merged)),
        "annotator_files": {name: str(path.relative_to(ROOT)) for name, path in ANNOTATORS.items()},
        "quality_issue_rows_by_annotator": issue_counts,
        "sentiment_distributions": sentiment_distributions,
        "multi_label_distributions": multi_distributions,
        "auto_accept_rows": int(len(auto)),
        "needs_final_adjudication_rows": int(len(adjudication)),
        "auto_accept_rate": float(len(auto) / len(merged)),
        "majority_sentiment_vote_counts": merged["majority_sentiment_vote_count"].value_counts().sort_index().to_dict(),
        "rows_with_topic_2_2_tie": int((merged["topic_labels_with_2_2_tie"] != "").sum()),
        "rows_with_no_majority_topic": int((merged["majority_topic_set"] == "").sum()),
        "pairwise_agreement": pairwise,
    }


def build_report(summary: dict) -> str:
    pairwise_lines = []
    for key, stats in summary["pairwise_agreement"].items():
        pairwise_lines.append(
            f"| {key} | {stats['sentiment_raw_agreement']:.3f} | "
            f"{stats['sentiment_kappa'] if stats['sentiment_kappa'] is not None else 'NA'} | "
            f"{stats['topic_set_exact_agreement']:.3f} | {stats['topic_set_mean_jaccard']:.3f} |"
        )
    return f"""# Round 5 Four-Annotator Review

## Overall

| Metric | Value |
|---|---:|
| Rows | {summary['n_rows']} |
| Auto-accept rows | {summary['auto_accept_rows']} |
| Needs final adjudication | {summary['needs_final_adjudication_rows']} |
| Auto-accept rate | {summary['auto_accept_rate']:.3f} |
| Rows with topic 2-2 tie | {summary['rows_with_topic_2_2_tie']} |
| Rows with no majority topic | {summary['rows_with_no_majority_topic']} |

## Quality Issue Rows

`{summary['quality_issue_rows_by_annotator']}`

## Multi-label Distribution

`{summary['multi_label_distributions']}`

## Pairwise Agreement

| Pair | Sentiment raw | Sentiment kappa | Topic exact | Topic Jaccard |
|---|---:|---:|---:|---:|
{chr(10).join(pairwise_lines)}

## Decision

Use `round5_four_annotator_adjudication_worksheet.xlsx` for final manual adjudication. Use `round5_provisional_majority_gold_all_rows.csv` only as a candidate file, not as final gold, until adjudication is finished.
"""


def write_adjudication_xlsx(path: Path, adjudication: pd.DataFrame, summary: dict) -> None:
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        adjudication.to_excel(writer, sheet_name="Adjudication", index=False)
        pd.DataFrame(
            [{"metric": key, "value": json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value}
             for key, value in summary.items()]
        ).to_excel(writer, sheet_name="Summary", index=False)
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
            elif col_name.endswith("notes") or col_name in {"topic_vote_counts", "issue_flags", "adjudication_flags"}:
                ws.set_column(col_idx, col_idx, 40, text_fmt)
            else:
                ws.set_column(col_idx, col_idx, 18)
        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, len(adjudication), max(0, len(adjudication.columns) - 1))


def main() -> None:
    outputs = build_outputs()
    print(json.dumps(outputs["summary"], ensure_ascii=False, indent=2))
    print("Wrote:")
    for key in [
        "adjudication_xlsx",
        "adjudication_csv",
        "provisional_csv",
        "auto_csv",
        "all_csv",
        "summary_json",
        "report_md",
    ]:
        print(f"- {outputs[key]}")


if __name__ == "__main__":
    main()
