"""Summarize the Round 9 prototype user study workbook.

Expected input:
    data/user_study_round9/round9_user_study_task_and_questionnaire.xlsx

The workbook can be filled manually after user testing. This script reads the
Questionnaire and Task_Reviews sheets and writes compact CSV/Markdown summaries.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


LIKERT_COLUMNS = [
    "Q1_topics_are_clear_1_to_5",
    "Q2_multilabel_more_useful_than_single_label_1_to_5",
    "Q3_management_response_is_useful_1_to_5",
    "Q4_dashboard_is_easy_to_use_1_to_5",
    "Q5_response_time_is_acceptable_1_to_5",
    "Q6_would_use_or_recommend_1_to_5",
]


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a small DataFrame as a Markdown table without optional deps."""
    if frame.empty:
        return "_No rows available._"
    cols = list(frame.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for col in cols:
            value = row[col]
            if pd.isna(value):
                values.append("")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _clean_likert(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


def summarize(workbook: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    questionnaire = pd.read_excel(workbook, sheet_name="Questionnaire")
    tasks = pd.read_excel(workbook, sheet_name="Task_Reviews")

    q_filled = questionnaire.dropna(how="all")
    q_filled = q_filled[q_filled["participant_id"].notna()].copy()
    response_columns = [
        col
        for col in q_filled.columns
        if col != "participant_id"
    ]
    if response_columns:
        has_response = q_filled[response_columns].notna().any(axis=1)
        q_filled = q_filled[has_response]

    rows = []
    for col in LIKERT_COLUMNS:
        values = _clean_likert(q_filled.get(col, pd.Series(dtype=float)))
        rows.append(
            {
                "question": col,
                "n": int(values.count()),
                "mean": round(float(values.mean()), 3) if not values.empty else None,
                "std": round(float(values.std(ddof=1)), 3) if values.count() > 1 else None,
                "min": int(values.min()) if not values.empty else None,
                "max": int(values.max()) if not values.empty else None,
            }
        )
    likert_summary = pd.DataFrame(rows)
    likert_summary.to_csv(out_dir / "round9_user_study_likert_summary.csv", index=False)

    task_filled = tasks[tasks["participant_id"].notna()].copy()
    task_count = int(task_filled.shape[0])
    participant_count = int(q_filled["participant_id"].nunique())

    comments = []
    for col in ["most_useful_part", "most_confusing_part", "one_improvement"]:
        if col in q_filled.columns:
            for value in q_filled[col].dropna().astype(str):
                value = value.strip()
                if value:
                    comments.append({"field": col, "comment": value})
    pd.DataFrame(comments).to_csv(out_dir / "round9_user_study_open_comments.csv", index=False)

    md = [
        "# Round 9 User Study Summary",
        "",
        f"- Participants with questionnaire rows: {participant_count}",
        f"- Filled task rows: {task_count}",
        "",
        "## Likert Summary",
        "",
        _markdown_table(likert_summary),
        "",
        "## Notes",
        "",
        "Treat this as a small prototype usability study. Do not claim broad deployment validation unless the participant sample is large and industry-specific.",
        "",
    ]
    (out_dir / "round9_user_study_summary.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workbook",
        type=Path,
        default=Path("data/user_study_round9/round9_user_study_task_and_questionnaire.xlsx"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/round9_user_study"),
    )
    args = parser.parse_args()
    summarize(args.workbook, args.out_dir)


if __name__ == "__main__":
    main()
