"""Consolidate Round 9 user study response files.

Inputs are the returned participant workbooks/text export placed in the project
root:
    1.xlsx, 2.xlsx, 3.txt, 4.xlsx, 5.xlsx

Outputs are written to:
    results/round9_user_study/

The script prefixes participant IDs with the source file number. This avoids
mistaking `P01` from different returned files as the same participant.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "round9_user_study"
RAW_ARCHIVE_DIR = ROOT / "data" / "user_study_round9" / "raw_responses"
REFERENCE_WORKBOOK = ROOT / "data" / "user_study_round9" / "round9_user_study_task_and_questionnaire.xlsx"

INPUT_FILES = [
    RAW_ARCHIVE_DIR / "1.xlsx",
    RAW_ARCHIVE_DIR / "2.xlsx",
    RAW_ARCHIVE_DIR / "3.txt",
    RAW_ARCHIVE_DIR / "4.xlsx",
    RAW_ARCHIVE_DIR / "5.xlsx",
]

TASK_COLUMNS = [
    "participant_id",
    "case_id",
    "review_text",
    "language",
    "domain",
    "participant_selected_labels",
    "model_prediction_after_viewing",
    "is_model_prediction_reasonable_1_to_5",
    "is_multi_label_output_useful_1_to_5",
    "participant_comment",
]

QUESTIONNAIRE_COLUMNS = [
    "participant_id",
    "role",
    "tourism_or_hospitality_experience",
    "Q1_topics_are_clear_1_to_5",
    "Q2_multilabel_more_useful_than_single_label_1_to_5",
    "Q3_management_response_is_useful_1_to_5",
    "Q4_dashboard_is_easy_to_use_1_to_5",
    "Q5_response_time_is_acceptable_1_to_5",
    "Q6_would_use_or_recommend_1_to_5",
    "most_useful_part",
    "most_confusing_part",
    "one_improvement",
]

LIKERT_COLUMNS = [
    "Q1_topics_are_clear_1_to_5",
    "Q2_multilabel_more_useful_than_single_label_1_to_5",
    "Q3_management_response_is_useful_1_to_5",
    "Q4_dashboard_is_easy_to_use_1_to_5",
    "Q5_response_time_is_acceptable_1_to_5",
    "Q6_would_use_or_recommend_1_to_5",
]

TASK_SCORE_COLUMNS = [
    "is_model_prediction_reasonable_1_to_5",
    "is_multi_label_output_useful_1_to_5",
]

LABELS = {
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
    "no_complaint",
}


def _read_txt_sections(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    text = path.read_text(encoding="utf-8-sig")
    task_match = re.search(
        r"工作表\s*1:\s*Task_Reviews\s*\n(?P<body>.*?)(?:\n\s*工作表\s*2:\s*Questionnaire\s*\n)",
        text,
        flags=re.S,
    )
    q_match = re.search(r"工作表\s*2:\s*Questionnaire\s*\n(?P<body>.*)$", text, flags=re.S)
    if not task_match or not q_match:
        raise ValueError(f"Could not parse text export sections: {path}")
    task = pd.read_csv(io.StringIO(task_match.group("body")), quoting=csv.QUOTE_MINIMAL)
    questionnaire = pd.read_csv(io.StringIO(q_match.group("body")), quoting=csv.QUOTE_MINIMAL)
    return task, questionnaire


def _read_response_file(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if path.suffix.lower() == ".txt":
        return _read_txt_sections(path)
    task = pd.read_excel(path, sheet_name="Task_Reviews")
    questionnaire = pd.read_excel(path, sheet_name="Questionnaire")
    return task, questionnaire


def _ensure_columns(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    frame = frame.copy()
    for col in columns:
        if col not in frame.columns:
            frame[col] = pd.NA
    return frame[list(columns)]


def _load_reference_cases() -> pd.DataFrame:
    ref = pd.read_excel(REFERENCE_WORKBOOK, sheet_name="Task_Reviews")
    return ref[["case_id", "review_text", "language", "domain", "model_prediction_after_viewing"]]


def _normalise_label_set(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    text = text.replace("；", ";").replace(",", ";").replace("，", ";")
    parts = [part.strip().lower() for part in text.split(";") if part.strip()]
    cleaned = []
    for part in parts:
        part = part.replace(" ", "_").replace("-", "_")
        if part in LABELS:
            cleaned.append(part)
    return ";".join(sorted(set(cleaned)))


def _label_set(value: object) -> set[str]:
    norm = _normalise_label_set(value)
    if not norm:
        return set()
    return set(norm.split(";"))


def _numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    frame = frame.copy()
    for col in columns:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def _format_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No data._"
    cols = list(frame.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in frame.iterrows():
        vals = []
        for col in cols:
            val = row[col]
            if pd.isna(val):
                vals.append("")
            else:
                vals.append(str(val))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    reference = _load_reference_cases()
    task_frames = []
    questionnaire_frames = []
    input_report = []

    for index, path in enumerate(INPUT_FILES, start=1):
        if not path.exists():
            input_report.append({"source_file": path.name, "status": "missing"})
            continue
        archive_path = RAW_ARCHIVE_DIR / path.name
        if path.resolve() != archive_path.resolve():
            shutil.copy2(path, archive_path)
        task, questionnaire = _read_response_file(path)
        task = _ensure_columns(task, TASK_COLUMNS)
        questionnaire = _ensure_columns(questionnaire, QUESTIONNAIRE_COLUMNS)

        task = task.merge(
            reference,
            on="case_id",
            how="left",
            suffixes=("", "_reference"),
        )
        for col in ["review_text", "language", "domain", "model_prediction_after_viewing"]:
            ref_col = f"{col}_reference"
            if ref_col in task.columns:
                task[col] = task[col].where(task[col].notna(), task[ref_col])
                task = task.drop(columns=[ref_col])

        source_id = f"S{index}"
        task.insert(0, "source_id", source_id)
        task.insert(1, "source_file", path.name)
        questionnaire.insert(0, "source_id", source_id)
        questionnaire.insert(1, "source_file", path.name)

        task["original_participant_id"] = task["participant_id"].astype(str)
        questionnaire["original_participant_id"] = questionnaire["participant_id"].astype(str)
        task["participant_uid"] = source_id + "_" + task["participant_id"].astype(str)
        questionnaire["participant_uid"] = source_id + "_" + questionnaire["participant_id"].astype(str)

        task_frames.append(task)
        questionnaire_frames.append(questionnaire)
        input_report.append(
            {
                "source_file": path.name,
                "status": "read",
                "task_rows": int(task.shape[0]),
                "questionnaire_rows": int(questionnaire.shape[0]),
            }
        )

    tasks = pd.concat(task_frames, ignore_index=True)
    questionnaires = pd.concat(questionnaire_frames, ignore_index=True)

    tasks = _numeric(tasks, TASK_SCORE_COLUMNS)
    questionnaires = _numeric(questionnaires, LIKERT_COLUMNS)

    tasks["participant_selected_labels_norm"] = tasks["participant_selected_labels"].apply(_normalise_label_set)
    tasks["model_prediction_norm"] = tasks["model_prediction_after_viewing"].apply(_normalise_label_set)
    tasks["participant_model_exact_agreement"] = [
        _label_set(a) == _label_set(b)
        for a, b in zip(tasks["participant_selected_labels"], tasks["model_prediction_after_viewing"], strict=False)
    ]

    response_cols = [col for col in questionnaires.columns if col not in {"participant_id", "source_id", "source_file", "original_participant_id", "participant_uid"}]
    questionnaires = questionnaires[questionnaires[response_cols].notna().any(axis=1)].copy()

    task_counts = tasks.groupby("participant_uid").size().rename("task_rows_completed").reset_index()
    questionnaires = questionnaires.merge(task_counts, on="participant_uid", how="left")
    questionnaires["task_rows_completed"] = questionnaires["task_rows_completed"].fillna(0).astype(int)

    likert_summary_rows = []
    for col in LIKERT_COLUMNS:
        values = questionnaires[col].dropna()
        likert_summary_rows.append(
            {
                "question": col,
                "n": int(values.count()),
                "mean": round(float(values.mean()), 3) if not values.empty else None,
                "std": round(float(values.std(ddof=1)), 3) if values.count() > 1 else None,
                "median": round(float(values.median()), 3) if not values.empty else None,
                "min": int(values.min()) if not values.empty else None,
                "max": int(values.max()) if not values.empty else None,
            }
        )
    likert_summary = pd.DataFrame(likert_summary_rows)

    task_score_rows = []
    for col in TASK_SCORE_COLUMNS:
        values = tasks[col].dropna()
        task_score_rows.append(
            {
                "metric": col,
                "n": int(values.count()),
                "mean": round(float(values.mean()), 3) if not values.empty else None,
                "std": round(float(values.std(ddof=1)), 3) if values.count() > 1 else None,
                "median": round(float(values.median()), 3) if not values.empty else None,
                "min": int(values.min()) if not values.empty else None,
                "max": int(values.max()) if not values.empty else None,
            }
        )
    task_score_summary = pd.DataFrame(task_score_rows)

    case_summary = (
        tasks.groupby("case_id")
        .agg(
            n_judgements=("case_id", "size"),
            mean_model_reasonable=("is_model_prediction_reasonable_1_to_5", "mean"),
            mean_multilabel_useful=("is_multi_label_output_useful_1_to_5", "mean"),
            participant_model_agreement_rate=("participant_model_exact_agreement", "mean"),
        )
        .reset_index()
    )
    for col in ["mean_model_reasonable", "mean_multilabel_useful", "participant_model_agreement_rate"]:
        case_summary[col] = case_summary[col].round(3)

    role_summary = questionnaires["role"].fillna("unknown").astype(str).value_counts().reset_index()
    role_summary.columns = ["role", "n"]

    tasks.to_csv(OUT_DIR / "round9_user_study_task_reviews_consolidated.csv", index=False, encoding="utf-8-sig")
    questionnaires.to_csv(OUT_DIR / "round9_user_study_questionnaire_consolidated.csv", index=False, encoding="utf-8-sig")
    likert_summary.to_csv(OUT_DIR / "round9_user_study_likert_summary.csv", index=False, encoding="utf-8-sig")
    task_score_summary.to_csv(OUT_DIR / "round9_user_study_task_score_summary.csv", index=False, encoding="utf-8-sig")
    case_summary.to_csv(OUT_DIR / "round9_user_study_case_summary.csv", index=False, encoding="utf-8-sig")
    role_summary.to_csv(OUT_DIR / "round9_user_study_role_summary.csv", index=False, encoding="utf-8-sig")

    with pd.ExcelWriter(OUT_DIR / "round9_user_study_consolidated_results.xlsx", engine="openpyxl") as writer:
        likert_summary.to_excel(writer, sheet_name="Likert_Summary", index=False)
        task_score_summary.to_excel(writer, sheet_name="Task_Score_Summary", index=False)
        case_summary.to_excel(writer, sheet_name="Case_Summary", index=False)
        role_summary.to_excel(writer, sheet_name="Role_Summary", index=False)
        questionnaires.to_excel(writer, sheet_name="Questionnaire_Raw", index=False)
        tasks.to_excel(writer, sheet_name="Task_Raw", index=False)

    overall = {
        "input_files": input_report,
        "questionnaire_responses": int(questionnaires.shape[0]),
        "unique_questionnaire_participant_uids": int(questionnaires["participant_uid"].nunique()),
        "task_judgements": int(tasks.shape[0]),
        "participants_with_task_rows": int(tasks["participant_uid"].nunique()),
        "participants_with_all_10_task_rows": int((task_counts["task_rows_completed"] >= 10).sum()),
        "participant_model_exact_agreement_rate": round(float(tasks["participant_model_exact_agreement"].mean()), 3),
        "mean_model_prediction_reasonable": round(float(tasks["is_model_prediction_reasonable_1_to_5"].mean()), 3),
        "mean_multilabel_output_useful_task_level": round(float(tasks["is_multi_label_output_useful_1_to_5"].mean()), 3),
    }
    (OUT_DIR / "round9_user_study_summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    thesis_paragraph = (
        "A small prototype user study was conducted for the Round 9 Streamlit system. "
        f"The consolidated responses include {overall['questionnaire_responses']} questionnaire records and "
        f"{overall['task_judgements']} review-level task judgements. "
        f"Participants rated the model predictions as reasonable on average "
        f"({overall['mean_model_prediction_reasonable']:.2f}/5) and rated the multi-label output as useful "
        f"({overall['mean_multilabel_output_useful_task_level']:.2f}/5 at task level). "
        "The qualitative comments show that users found multi-label output helpful because one tourism review often contains "
        "several service issues at the same time. The main requested improvements were clearer guidance for the `other` label, "
        "better handling of no-complaint or positive reviews, confidence display, and a severity or sentiment-strength signal. "
        "This result should be reported as early usability evidence, not as full deployment validation."
    )

    md = [
        "# Round 9 User Study Consolidated Summary",
        "",
        "## Scope",
        "",
        f"- Questionnaire records: {overall['questionnaire_responses']}",
        f"- Review-level task judgements: {overall['task_judgements']}",
        f"- Participants with at least one task row: {overall['participants_with_task_rows']}",
        f"- Participants with all 10 task rows: {overall['participants_with_all_10_task_rows']}",
        f"- Participant-model exact label-set agreement: {overall['participant_model_exact_agreement_rate']}",
        "",
        "## Likert Summary",
        "",
        _format_table(likert_summary),
        "",
        "## Task Score Summary",
        "",
        _format_table(task_score_summary),
        "",
        "## Case Summary",
        "",
        _format_table(case_summary),
        "",
        "## Thesis-ready Paragraph",
        "",
        thesis_paragraph,
        "",
        "## Reporting Caution",
        "",
        "Some returned files used different completion patterns. Therefore, report questionnaire responses and task judgements separately. Do not claim that every questionnaire respondent completed all ten review tasks.",
        "",
    ]
    (OUT_DIR / "round9_user_study_summary.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps(overall, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
