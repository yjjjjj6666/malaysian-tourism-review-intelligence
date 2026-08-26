from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from docx import Document


ROOT = Path(__file__).resolve().parents[1]
HCI_ROOT = ROOT / "P2人机交互"
OUT_DIR = HCI_ROOT / "user_validation" / "processed"
REPORT_DOCX = HCI_ROOT / "reports" / "P2人机交互.docx"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
    "no_complaint",
]


def norm_text(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def norm_labels(value) -> list[str]:
    text = norm_text(value).replace(",", ";").replace("，", ";")
    if not text:
        return []
    items = []
    for part in text.split(";"):
        label = part.strip().lower().replace(" ", "_")
        if label:
            items.append(label)
    return items


def source_files() -> list[Path]:
    files = []
    needle = "\u4e2a\u4eba\u6807\u6ce8\u7684"
    for p in ROOT.iterdir():
        if p.is_file() and needle in p.name and p.suffix.lower() in {".xlsx", ".csv", ".txt"}:
            files.append(p)
    return sorted(files, key=lambda p: p.name)


def read_xlsx(path: Path) -> tuple[list[dict], list[dict]]:
    from openpyxl import load_workbook

    tasks: list[dict] = []
    questionnaire: list[dict] = []
    wb = load_workbook(path, read_only=True, data_only=True)
    for ws in wb.worksheets:
        rows = [list(row) for row in ws.iter_rows(values_only=True) if any(c not in (None, "") for c in row)]
        if not rows:
            continue
        headers = [norm_text(x) for x in rows[0]]
        lower = [h.lower() for h in headers]
        if "task_id" in lower:
            for row in rows[1:]:
                rec = {headers[i]: row[i] if i < len(row) else "" for i in range(len(headers))}
                rec["source_file"] = path.name
                tasks.append(rec)
        elif "q1_prediction_easy_to_understand" in lower:
            for row in rows[1:]:
                rec = {headers[i]: row[i] if i < len(row) else "" for i in range(len(headers))}
                rec["source_file"] = path.name
                questionnaire.append(rec)
    return tasks, questionnaire


def parse_csv_line(line: str) -> list[str]:
    return next(csv.reader([line]))


def read_txt(path: Path) -> tuple[list[dict], list[dict]]:
    text = path.read_text(encoding="utf-8-sig")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    tasks: list[dict] = []
    questionnaire: list[dict] = []
    current = None
    headers: list[str] = []
    for line in lines:
        if line.startswith("工作表") and "Task Records" in line:
            current = "tasks"
            headers = []
            continue
        if line.startswith("工作表") and "Questionnaire" in line:
            current = "questionnaire"
            headers = []
            continue
        if current and not headers:
            headers = parse_csv_line(line)
            continue
        if current and headers:
            values = parse_csv_line(line)
            rec = {headers[i]: values[i] if i < len(values) else "" for i in range(len(headers))}
            rec["source_file"] = path.name
            if current == "tasks":
                tasks.append(rec)
            else:
                questionnaire.append(rec)
    return tasks, questionnaire


def read_csv_file(path: Path) -> tuple[list[dict], list[dict]]:
    data = path.read_bytes()
    text = None
    for encoding in ["utf-8-sig", "utf-8", "gb18030", "cp936"]:
        try:
            text = data.decode(encoding)
            break
        except Exception:
            continue
    if text is None:
        raise UnicodeDecodeError("unknown", data, 0, 1, f"Cannot decode {path}")

    rows = [row for row in csv.reader(text.splitlines()) if any(norm_text(cell) for cell in row)]
    if not rows:
        return [], []
    headers = [norm_text(x) for x in rows[0]]
    lower = [h.lower() for h in headers]
    records = []
    for row in rows[1:]:
        rec = {headers[i]: row[i] if i < len(row) else "" for i in range(len(headers))}
        rec["source_file"] = path.name
        records.append(rec)
    if "task_id" in lower:
        return records, []
    if "q1_prediction_easy_to_understand" in lower:
        return [], records
    return [], []


def read_all() -> tuple[list[dict], list[dict]]:
    all_tasks: list[dict] = []
    all_questionnaire: list[dict] = []
    for path in source_files():
        if path.suffix.lower() == ".xlsx":
            tasks, questionnaire = read_xlsx(path)
        elif path.suffix.lower() == ".csv":
            tasks, questionnaire = read_csv_file(path)
        else:
            tasks, questionnaire = read_txt(path)
        all_tasks.extend(tasks)
        all_questionnaire.extend(questionnaire)
    return all_tasks, all_questionnaire


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "std": None, "median": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 3),
        "std": round(statistics.pstdev(values), 3),
        "median": round(statistics.median(values), 3),
        "min": min(values),
        "max": max(values),
    }


def numeric(value):
    try:
        if value in (None, ""):
            return None
        return float(value)
    except Exception:
        return None


def make_summary(tasks: list[dict], questionnaire: list[dict]) -> dict:
    q_cols = [
        "q1_prediction_easy_to_understand",
        "q2_topics_useful",
        "q3_correction_easy_to_use",
        "q4_reason_box_helpful",
        "q5_feedback_module_increases_trust",
        "q6_would_use_in_real_workflow",
    ]
    q_stats = {}
    for col in q_cols:
        q_stats[col] = stats([v for v in (numeric(row.get(col)) for row in questionnaire) if v is not None])

    task_difficulty = stats([v for v in (numeric(row.get("task_difficulty_1_to_5")) for row in tasks) if v is not None])
    form_clear = Counter(norm_text(row.get("form_was_clear_yes_no")).lower() for row in tasks)
    decisions_all = Counter(norm_text(row.get("reviewer_decision")).lower() for row in tasks)
    usable = [row for row in tasks if norm_text(row.get("model_predicted_labels"))]
    decisions_with_prediction = Counter(norm_text(row.get("reviewer_decision")).lower() for row in usable)

    label_votes_by_task: dict[str, Counter] = defaultdict(Counter)
    for row in tasks:
        task_id = norm_text(row.get("task_id"))
        for label in norm_labels(row.get("user_corrected_labels")):
            label_votes_by_task[task_id][label] += 1

    consensus = {}
    for task_id, votes in label_votes_by_task.items():
        threshold = max(1, len([r for r in tasks if norm_text(r.get("task_id")) == task_id]) // 2 + 1)
        consensus[task_id] = {
            "votes": dict(votes),
            "majority_labels": [label for label, count in votes.items() if count >= threshold],
            "threshold": threshold,
        }

    comments = {
        "most_useful_part": [norm_text(row.get("most_useful_part")) for row in questionnaire if norm_text(row.get("most_useful_part"))],
        "main_problem": [norm_text(row.get("main_problem")) for row in questionnaire if norm_text(row.get("main_problem"))],
        "suggested_improvement": [norm_text(row.get("suggested_improvement")) for row in questionnaire if norm_text(row.get("suggested_improvement"))],
    }

    return {
        "source_files": [p.name for p in source_files()],
        "questionnaire_records": len(questionnaire),
        "task_records": len(tasks),
        "task_records_with_model_prediction": len(usable),
        "task_records_without_model_prediction": len(tasks) - len(usable),
        "questionnaire_stats": q_stats,
        "task_difficulty_stats": task_difficulty,
        "form_clear_counts": dict(form_clear),
        "decision_counts_all": dict(decisions_all),
        "decision_counts_with_model_prediction": dict(decisions_with_prediction),
        "label_consensus_by_task": consensus,
        "comments": comments,
    }


def write_markdown(summary: dict, path: Path) -> None:
    q_labels = {
        "q1_prediction_easy_to_understand": "Prediction is easy to understand",
        "q2_topics_useful": "Complaint topics are useful",
        "q3_correction_easy_to_use": "Correction form is easy to use",
        "q4_reason_box_helpful": "Reason box is helpful",
        "q5_feedback_module_increases_trust": "Feedback module increases trust",
        "q6_would_use_in_real_workflow": "Would use in real workflow",
    }
    missing = summary["task_records_without_model_prediction"]
    if missing:
        quality_note = (
            "Several returned task sheets did not include `model_predicted_labels`. "
            "Those rows are still useful for usability feedback and corrected-label consensus, "
            "but they should not be treated as direct model accuracy judgments."
        )
    else:
        quality_note = (
            "All task records included visible `model_predicted_labels`. "
            "This round can therefore be used as a cleaner HCI validation round than the earlier pilot."
        )

    lines = [
        "# HCI User Validation Results - Processed Summary",
        "",
        "## Data Quality Note",
        "",
        f"- Questionnaire records: {summary['questionnaire_records']}",
        f"- Task records: {summary['task_records']}",
        f"- Task records with visible model predictions: {summary['task_records_with_model_prediction']}",
        f"- Task records without visible model predictions: {summary['task_records_without_model_prediction']}",
        "",
        quality_note,
        "",
        "## Questionnaire Statistics",
        "",
        "| Item | n | Mean | Std | Median | Min | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in q_labels.items():
        s = summary["questionnaire_stats"][key]
        lines.append(f"| {label} | {s['n']} | {s['mean']} | {s['std']} | {s['median']} | {s['min']} | {s['max']} |")

    td = summary["task_difficulty_stats"]
    lines += [
        "",
        "## Task Records",
        "",
        f"- Mean task difficulty: {td['mean']} out of 5 (n = {td['n']}).",
        f"- Form clarity counts: {summary['form_clear_counts']}.",
        f"- Reviewer decision counts, all rows: {summary['decision_counts_all']}.",
        f"- Reviewer decision counts, rows with model predictions only: {summary['decision_counts_with_model_prediction']}.",
        "",
        "## Corrected Label Consensus",
        "",
        "| Task | Majority corrected labels | Vote details |",
        "| --- | --- | --- |",
    ]
    for task_id, info in sorted(summary["label_consensus_by_task"].items()):
        lines.append(f"| {task_id} | {'; '.join(info['majority_labels'])} | {json.dumps(info['votes'], ensure_ascii=False)} |")

    lines += [
        "",
        "## Main User Feedback Themes",
        "",
        "Most useful parts:",
    ]
    for item in summary["comments"]["most_useful_part"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("Main problems:")
    for item in summary["comments"]["main_problem"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("Suggested improvements:")
    for item in summary["comments"]["suggested_improvement"]:
        lines.append(f"- {item}")

    if missing:
        thesis_interpretation = (
            "The HCI module is understandable and useful, but the returned worksheets reveal a design problem in the validation material: "
            "some participants did not see model predictions. The next user validation round should pre-fill model predictions for every task row or ask users to test directly inside Streamlit. "
            "The corrected-label consensus is still useful for future human feedback training data."
        )
    else:
        thesis_interpretation = (
            "The HCI module is understandable and useful. This corrected round included visible model predictions for every task row, so it gives cleaner evidence than the earlier pilot. "
            "Participants could accept, partially correct, or reject predictions and provide reasons. The feedback also identifies a clear model weakness: the model can confuse positive topic mentions with real complaints."
        )
    lines += ["", "## Thesis Interpretation", "", thesis_interpretation]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_processed_workbook(tasks: list[dict], questionnaire: list[dict], summary: dict) -> None:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
    except Exception:
        return

    workbook = Workbook()
    ws = workbook.active
    ws.title = "Summary"
    rows = [
        ["Metric", "Value"],
        ["Questionnaire records", summary["questionnaire_records"]],
        ["Task records", summary["task_records"]],
        ["Task records with model prediction", summary["task_records_with_model_prediction"]],
        ["Task records without model prediction", summary["task_records_without_model_prediction"]],
        ["Mean task difficulty", summary["task_difficulty_stats"]["mean"]],
        ["Form clear yes count", summary["form_clear_counts"].get("yes", 0)],
    ]
    for row in rows:
        ws.append(row)

    ws2 = workbook.create_sheet("Likert Stats")
    ws2.append(["Item", "n", "Mean", "Std", "Median", "Min", "Max"])
    labels = {
        "q1_prediction_easy_to_understand": "Prediction easy to understand",
        "q2_topics_useful": "Topics useful",
        "q3_correction_easy_to_use": "Correction easy to use",
        "q4_reason_box_helpful": "Reason box helpful",
        "q5_feedback_module_increases_trust": "Increases trust",
        "q6_would_use_in_real_workflow": "Would use in workflow",
    }
    for key, label in labels.items():
        s = summary["questionnaire_stats"][key]
        ws2.append([label, s["n"], s["mean"], s["std"], s["median"], s["min"], s["max"]])

    ws3 = workbook.create_sheet("Task Records")
    task_headers = sorted({key for row in tasks for key in row.keys()})
    ws3.append(task_headers)
    for row in tasks:
        ws3.append([row.get(header, "") for header in task_headers])

    ws4 = workbook.create_sheet("Questionnaire")
    q_headers = sorted({key for row in questionnaire for key in row.keys()})
    ws4.append(q_headers)
    for row in questionnaire:
        ws4.append([row.get(header, "") for header in q_headers])

    ws5 = workbook.create_sheet("Label Consensus")
    ws5.append(["Task", "Majority corrected labels", "Vote details"])
    for task_id, info in sorted(summary["label_consensus_by_task"].items()):
        ws5.append([task_id, "; ".join(info["majority_labels"]), json.dumps(info["votes"], ensure_ascii=False)])

    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E79")
        for col_idx, column in enumerate(sheet.columns, start=1):
            max_len = max(len(str(cell.value or "")) for cell in column)
            sheet.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 2, 12), 55)

    workbook.save(OUT_DIR / "hci_user_validation_processed_results_2026-05-18.xlsx")


def add_hci_results_to_docx(summary: dict) -> None:
    if not REPORT_DOCX.exists():
        return
    doc = Document(str(REPORT_DOCX))
    anchor = None
    for p in doc.paragraphs:
        if p.text.strip() == "References":
            anchor = p
            break
    if anchor is None:
        anchor = doc.add_paragraph()

    # Avoid duplicate insertion if rerun.
    if any(p.text.strip() == "9.7 Pilot User Validation Results" for p in doc.paragraphs):
        doc.save(str(REPORT_DOCX))
        return

    def before(text: str, style: str | None = None):
        para = anchor.insert_paragraph_before(text)
        if style:
            para.style = style
        return para

    def table(headers, rows):
        tbl = doc.add_table(rows=1, cols=len(headers))
        tbl.style = "Table Grid"
        for i, h in enumerate(headers):
            tbl.rows[0].cells[i].text = h
        for row in rows:
            cells = tbl.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = str(v)
        anchor._p.addprevious(tbl._tbl)

    before("9.7 Pilot User Validation Results", "Heading 2")
    if summary["task_records_without_model_prediction"]:
        intro = (
            f"Five returned user validation files were processed. The set contains {summary['questionnaire_records']} questionnaire records and {summary['task_records']} task records. "
            f"Only {summary['task_records_with_model_prediction']} task records showed model predictions. "
            "Rows without visible model predictions are useful for usability feedback and corrected-label consensus, but they should not be used as direct model accuracy evidence."
        )
    else:
        intro = (
            f"Five returned user validation files were processed. The set contains {summary['questionnaire_records']} questionnaire records and {summary['task_records']} task records. "
            "All task records showed model predictions, so this round is a cleaner HCI validation round than the earlier pilot."
        )
    before(intro)

    q_rows = []
    labels = [
        ("q1_prediction_easy_to_understand", "Prediction easy to understand"),
        ("q2_topics_useful", "Topics useful"),
        ("q3_correction_easy_to_use", "Correction easy to use"),
        ("q4_reason_box_helpful", "Reason box helpful"),
        ("q5_feedback_module_increases_trust", "Increases trust"),
        ("q6_would_use_in_real_workflow", "Would use in workflow"),
    ]
    for key, label in labels:
        s = summary["questionnaire_stats"][key]
        q_rows.append([label, s["n"], s["mean"], s["std"], s["median"]])
    table(["Item", "n", "Mean", "Std", "Median"], q_rows)

    if summary["task_records_without_model_prediction"]:
        interpretation = (
            f"The mean task difficulty is {summary['task_difficulty_stats']['mean']} out of 5. "
            f"All visible form clarity responses were recorded as {summary['form_clear_counts']}. "
            "The main repeated issue is that some task sheets did not show model predicted labels. "
            "This is a validation-material problem, not a direct failure of the HCI function."
        )
    else:
        interpretation = (
            f"The mean task difficulty is {summary['task_difficulty_stats']['mean']} out of 5. "
            f"All form clarity responses were recorded as {summary['form_clear_counts']}. "
            "The result shows that participants could read the model output, correct the labels, and explain their decisions. "
            "The main remaining issue is model confusion between positive topic mentions and real complaints."
        )
    before(interpretation)

    consensus_rows = []
    for task_id, info in sorted(summary["label_consensus_by_task"].items()):
        consensus_rows.append([task_id, "; ".join(info["majority_labels"]), json.dumps(info["votes"], ensure_ascii=False)])
    table(["Task", "Majority corrected labels", "Vote details"], consensus_rows)

    before(
        "The pilot result supports the HCI design because users could provide corrected labels and reasons. "
        "It also shows that the next validation round should either be conducted inside Streamlit or use pre-filled model predictions in the worksheet."
    )

    before("9.8 Interface Improvements After User Validation", "Heading 2")
    before(
        "The pilot user validation showed that users could use the feedback form, but they also reported that the model can confuse positive topic mentions with real complaints. "
        "For example, a positive phrase such as clean room may be confused with a cleanliness complaint, and good location may be confused with a location access complaint. "
        "The prototype was therefore updated with a clearer human review support layer."
    )
    table(
        ["Interface change", "Reason"],
        [
            ["Topic confidence display", "Shows selected topic count, top probability, and smallest margin against threshold."],
            ["Human Review Support table", "Shows evidence terms, topic probability, threshold, warning, and reviewer guidance."],
            ["Positive mention warning", "Warns the reviewer when a selected topic may be based on praise instead of a complaint."],
            ["Correction guide", "Explains when to accept, correct, reject, or mark a case as not sure."],
        ],
    )
    before(
        "These changes improve the human computer interaction layer. They do not change model weights and should not be reported as model performance improvement. "
        "They make the prototype safer for human review and prepare the system for future human in the loop learning."
    )
    doc.save(str(REPORT_DOCX))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks, questionnaire = read_all()
    write_csv(OUT_DIR / "hci_user_validation_task_records_combined_2026-05-18.csv", tasks)
    write_csv(OUT_DIR / "hci_user_validation_questionnaire_combined_2026-05-18.csv", questionnaire)
    summary = make_summary(tasks, questionnaire)
    (OUT_DIR / "hci_user_validation_summary_2026-05-18.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown(summary, OUT_DIR / "HCI_USER_VALIDATION_RESULTS_2026-05-18.md")
    write_processed_workbook(tasks, questionnaire, summary)
    add_hci_results_to_docx(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
