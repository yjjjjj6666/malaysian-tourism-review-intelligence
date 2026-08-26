from __future__ import annotations

import csv
import shutil
from pathlib import Path

from docx import Document
from docx.shared import Inches


ROOT = Path(__file__).resolve().parents[1]
P2_ROOT = ROOT / "P2"
HCI_ROOT = ROOT / "P2人机交互"
SOURCE_DOCX = P2_ROOT / "reports" / "YANG_JIONG_P2_full_from_P1_base_2026-05-17.docx"
OUTPUT_DOCX = HCI_ROOT / "reports" / "P2人机交互.docx"


def ensure_dirs() -> None:
    for folder in [
        HCI_ROOT / "reports",
        HCI_ROOT / "user_validation",
        HCI_ROOT / "hitl_learning",
        HCI_ROOT / "archives",
    ]:
        folder.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def hci_thesis_module() -> str:
    return """
# P2 HCI Thesis Module - Human Review Feedback Extension

This module is prepared for integration into the P2 thesis report. It records the human computer interaction extension added after the Round 11 deployment prototype. The extension does not change the P1 document. It also does not replace the Round 9 statistical model claim.

## 1. Role of the HCI Module

The P2 prototype now includes a Human Review Feedback module. The model predicts first. A human reviewer then checks the result. The reviewer can accept the model output, correct the complaint topics, reject the prediction, or mark the case as uncertain. The system stores this review in the database.

This design changes the prototype from a one way prediction tool into a human review workflow. This is important because the earlier user study showed that users found the prototype useful, but they still noticed difficult prediction errors. The HCI module gives the user a direct way to record those errors.

## 2. System Design

The HCI extension is placed inside the Review Intelligence Lab of `app_upgrade.py`. It appears after the Round 11 model output, reasoning block, and governance recommendation. This order is intentional. The reviewer first sees the full model explanation. The reviewer then records whether the output is acceptable.

The system has five main parts:

| Component | Function |
| --- | --- |
| Round 11 no complaint gate | Decides whether the review should be treated as a complaint. |
| Round 11 multi-label topic model | Predicts one or more complaint topics when complaint content is detected. |
| Human Review Feedback form | Lets the reviewer accept, correct, reject, or mark the prediction as uncertain. |
| `human_feedback` database table | Stores the reviewer decision, corrected topics, reason, reviewer role, and timestamp. |
| Future retraining export | Converts reviewed corrections into candidate training rows for later human in the loop learning. |

## 3. Database Table

The new database table is `human_feedback`. It is created by `review_store.py` when the upgraded app or software test runs.

| Column | Purpose |
| --- | --- |
| `feedback_id` | Unique identifier for one feedback record. |
| `review_uid` | Stable hash for the reviewed text. |
| `review_text` | The original review entered or inspected by the user. |
| `model_version` | The deployed model pipeline used for the prediction. |
| `gate_prediction` | The no complaint gate result. |
| `complaint_probability` | The gate probability score. |
| `predicted_labels` | Model predicted complaint labels in JSON format. |
| `corrected_labels` | Reviewer corrected labels in JSON format. |
| `topic_scores` | Model topic scores in JSON format. |
| `user_decision` | Accept, partially correct, wrong prediction, or not sure. |
| `correction_reason` | Short explanation from the reviewer. |
| `user_role` | Reviewer background, such as tourism manager or research annotator. |
| `reviewer_name` | Optional reviewer name or code. |
| `created_at` | Insert timestamp. |
| `updated_at` | Update timestamp. |

## 4. Human Review Feedback Workflow

The workflow has six steps:

1. A user enters a review in the Review Intelligence Lab.
2. The Round 11 no complaint gate checks whether the review contains complaint content.
3. If complaint content is detected, the multi-label topic model predicts complaint labels.
4. The system shows the prediction, topic scores, reasoning, and management recommendation.
5. The human reviewer accepts or corrects the prediction in the feedback form.
6. The system stores the correction in the `human_feedback` table for audit and future label repair.

This workflow does not claim an automatic model improvement. It creates a reliable data capture path for later improvement.

## 5. Software Testing Evidence

The HCI extension was included in the Round 11 software test suite. The latest test result is 19 passed checks and 0 failed checks.

| Test area | Result |
| --- | --- |
| Round 11 gate model files | Passed |
| Round 11 topic model files | Passed |
| SQLite database connection | Passed |
| Existing thesis evidence tables | Passed |
| New `human_feedback` table | Passed |
| Human feedback insert, read, and cleanup flow | Passed |
| `app_upgrade.py` compilation | Passed |

The Streamlit app was also launched locally. The Review Intelligence Lab loaded successfully, and the HCI form was visually checked with a browser screenshot.

## 6. Screenshot Evidence

Screenshot files are stored in the HCI workspace:

- `P2人机交互/outputs/hci_review_feedback_screen.png`
- `P2人机交互/outputs/hci_review_feedback_full_page.png`

The screenshot shows the governance recommendation, model reasoning, and Human Review Feedback form. The form includes reviewer decision, reviewer role, corrected complaint topics, correction reason, and reviewer name or code.

## 7. Safe Thesis Wording

Safe wording:

> The prototype includes a human review feedback module. The module lets reviewers accept or correct Round 11 predictions and stores the correction records in a `human_feedback` database table. This supports audit, future label repair, and later human in the loop learning.

Avoid this claim:

> The HCI module significantly improves model performance.

That claim requires collected feedback, retraining, and statistical evaluation. At the current stage, the HCI module is a system and data collection extension, not a completed learning result.
"""


def user_validation_protocol() -> str:
    return """
# HCI User Validation Protocol - P2 Extension

This protocol strengthens the P2 HCI module at the user validation level. It is designed for 5 to 10 participants. The participants can be tourism managers, hotel or restaurant operators, tourism or hospitality students, or research annotators.

## 1. Purpose

The purpose is to test whether users can understand the Human Review Feedback module and whether the module helps them correct model output in a useful way.

The study answers three practical questions:

1. Can users understand the model output and corrected topic choices?
2. Can users use the feedback form without instruction problems?
3. Do users believe the HCI module makes the prototype more useful for real review monitoring?

## 2. Procedure

Each participant completes the same four steps.

| Step | Task | Estimated time |
| --- | --- | ---: |
| 1 | Read a short explanation of the prototype and labels. | 3 minutes |
| 2 | Use the Review Intelligence Lab with three sample reviews. | 10 minutes |
| 3 | For each review, accept or correct the model output in the HCI form. | 10 minutes |
| 4 | Complete the questionnaire and give one open comment. | 5 minutes |

## 3. Questionnaire Items

Use a 1 to 5 Likert scale.

1 means strongly disagree. 5 means strongly agree.

| Code | Item |
| --- | --- |
| Q1 | The model prediction is easy to understand. |
| Q2 | The predicted complaint topics are useful. |
| Q3 | The corrected topic selection is easy to use. |
| Q4 | The reason box helps me explain the correction. |
| Q5 | The feedback module makes the system more trustworthy. |
| Q6 | I would use this feedback module in a real review monitoring workflow. |

## 4. Task Records

For each sample review, record:

- participant code,
- reviewer role,
- model predicted labels,
- user corrected labels,
- reviewer decision,
- correction reason,
- task difficulty score from 1 to 5,
- whether the participant understood the feedback form.

## 5. Analysis Plan

Report the following:

- mean and standard deviation for each questionnaire item,
- number of accepted predictions,
- number of partially corrected predictions,
- number of wrong predictions,
- number of uncertain cases,
- most common corrected labels,
- three to five anonymous user comments.

## 6. Thesis Wording After Data Collection

If the feedback records are collected, the thesis can write:

> A small HCI user validation was conducted with tourism related users and research annotators. Participants used the Human Review Feedback form to accept or correct model predictions. The results show whether the feedback workflow is understandable and whether users consider it useful for review monitoring.

Do not claim that user feedback improves model performance until retraining has been completed and evaluated.
"""


def hitl_learning_plan() -> str:
    return """
# Human in the Loop Learning Extension Plan

The current HCI module collects reviewer corrections. It does not retrain the model yet. A stronger human in the loop learning version requires a new training and evaluation cycle.

## 1. When Retraining Becomes Valid

Retraining should start only after enough corrected feedback records are collected.

Recommended minimum:

- 100 corrected feedback records for a pilot experiment.
- 300 corrected feedback records for a stronger P2 extension.
- At least 30 records involving no complaint, `other`, or `location_access`, because these are known weak areas.

## 2. Data Pipeline

The future pipeline should follow this order:

1. Export rows from the `human_feedback` table.
2. Keep only useful rows. These include partially corrected and wrong prediction cases.
3. Remove unclear cases marked as not sure unless they are later adjudicated.
4. Convert corrected labels into the same multi-label format as Round 9 and Round 11.
5. Add the corrected rows to the training pool only.
6. Keep the original test, audit, and new external audit sets separate.
7. Retrain MY-TourXLM-R-ML.
8. Compare the retrained model against the pre-HCI Round 11 model.
9. Use five seeds and paired bootstrap confidence intervals.

## 3. Correct Research Claim

Before retraining:

> The HCI module collects correction data for future label repair and model improvement.

After retraining and statistical validation:

> The human corrected training extension improves the model under the tested evaluation setting.

The second claim is only valid if the confidence interval does not cross zero.

## 4. Main Risk

The biggest risk is evaluation leakage. Human feedback collected from test or audit examples must not be used to improve a model that is later evaluated on those same examples. If feedback comes from a public demo, the safest method is to use a new held out external audit set after retraining.

## 5. Recommended P2 Position

For the current P2 report, the HCI module should be presented as a completed system extension and a future learning mechanism. The retraining experiment should be treated as the next stage unless enough new feedback data is collected.
"""


def write_user_study_templates() -> None:
    user_dir = HCI_ROOT / "user_validation"

    questionnaire = user_dir / "hci_user_validation_questionnaire_2026-05-18.csv"
    with questionnaire.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "participant_code",
                "reviewer_role",
                "q1_prediction_easy_to_understand",
                "q2_topics_useful",
                "q3_correction_easy_to_use",
                "q4_reason_box_helpful",
                "q5_feedback_module_increases_trust",
                "q6_would_use_in_real_workflow",
                "most_useful_part",
                "main_problem",
                "suggested_improvement",
            ]
        )

    task_sheet = user_dir / "hci_user_validation_task_records_2026-05-18.csv"
    with task_sheet.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "participant_code",
                "task_id",
                "review_text",
                "model_predicted_labels",
                "user_corrected_labels",
                "reviewer_decision",
                "correction_reason",
                "task_difficulty_1_to_5",
                "form_was_clear_yes_no",
                "notes",
            ]
        )
        examples = [
            (
                "T1",
                "The room was clean, but check in took 45 minutes and the staff did not explain the extra tax.",
            ),
            (
                "T2",
                "The attraction is beautiful, but the entrance signs are confusing and the shuttle stop is too far from the main gate.",
            ),
            (
                "T3",
                "Good location and nice view. No major issue, only the queue at breakfast was a bit slow.",
            ),
        ]
        for task_id, review in examples:
            writer.writerow(["", task_id, review, "", "", "", "", "", "", ""])

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter

        workbook = Workbook()
        ws1 = workbook.active
        ws1.title = "Questionnaire"
        with questionnaire.open("r", encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                ws1.append(row)

        ws2 = workbook.create_sheet("Task Records")
        with task_sheet.open("r", encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                ws2.append(row)

        ws3 = workbook.create_sheet("Instructions")
        instructions = [
            ["Purpose", "Use this workbook to collect HCI user validation responses."],
            ["Scale", "For Q1 to Q6, use 1 = strongly disagree and 5 = strongly agree."],
            ["Reviewer decision", "Use accept_prediction, partially_correct, wrong_prediction, or not_sure."],
            ["Corrected labels", "Use food; service; facility_condition; cleanliness; value; location_access; other; no_complaint."],
            ["Privacy", "Use participant codes. Do not collect sensitive personal data."],
        ]
        for row in instructions:
            ws3.append(row)

        for ws in workbook.worksheets:
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E79")
            for col_idx, column in enumerate(ws.columns, start=1):
                max_len = max(len(str(cell.value or "")) for cell in column)
                ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 2, 14), 45)

        workbook.save(user_dir / "hci_user_validation_workbook_2026-05-18.xlsx")
    except Exception:
        # CSV files are the fallback artifacts.
        pass


def write_retraining_template() -> None:
    hitl_dir = HCI_ROOT / "hitl_learning"
    template = hitl_dir / "human_feedback_retraining_candidates_template_2026-05-18.csv"
    with template.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "feedback_id",
                "review_uid",
                "review_text",
                "predicted_labels",
                "corrected_labels",
                "user_decision",
                "correction_reason",
                "include_for_training_yes_no",
                "adjudication_status",
            ]
        )


def add_paragraph_before(anchor, text: str, style: str | None = None):
    paragraph = anchor.insert_paragraph_before(text)
    if style:
        paragraph.style = style
    return paragraph


def add_table_before(doc: Document, anchor, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for idx, header in enumerate(headers):
        table.rows[0].cells[idx].text = header
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value
    anchor._p.addprevious(table._tbl)


def add_picture_before(doc: Document, anchor, image_path: Path, width_inches: float = 6.4) -> None:
    if not image_path.exists():
        return
    paragraph = doc.add_paragraph()
    paragraph.add_run().add_picture(str(image_path), width=Inches(width_inches))
    anchor._p.addprevious(paragraph._p)


def insert_hci_chapter_into_docx() -> None:
    if not SOURCE_DOCX.exists():
        raise FileNotFoundError(SOURCE_DOCX)
    OUTPUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE_DOCX, OUTPUT_DOCX)

    doc = Document(str(OUTPUT_DOCX))
    ref_anchor = None
    for paragraph in doc.paragraphs:
        if paragraph.text.strip() == "References":
            ref_anchor = paragraph
            break
    if ref_anchor is None:
        ref_anchor = doc.add_paragraph()

    add_paragraph_before(ref_anchor, "CHAPTER 9: Human Review Feedback and HCI Extension", "Heading 1")
    add_paragraph_before(
        ref_anchor,
        "This chapter records the human computer interaction extension added after the Round 11 deployment prototype. "
        "The extension does not change the P1 document. It also does not replace the Round 9 statistical claim. "
        "Its role is to let human reviewers inspect model output, correct labels, and store feedback for later audit and model improvement.",
    )

    add_paragraph_before(ref_anchor, "9.1 System Design", "Heading 2")
    add_paragraph_before(
        ref_anchor,
        "The HCI module is placed inside the Review Intelligence Lab in the Streamlit prototype. "
        "The model predicts first. The system then shows the reasoning, topic scores, and governance recommendation. "
        "After that, the reviewer can accept or correct the model result. This order keeps the model explanation and the human decision in one workflow.",
    )
    add_table_before(
        doc,
        ref_anchor,
        ["Component", "Function"],
        [
            ["Round 11 no complaint gate", "Checks whether the review should be handled as a complaint."],
            ["Round 11 multi-label topic model", "Predicts one or more complaint topics."],
            ["Human Review Feedback form", "Captures reviewer decision, corrected labels, role, and reason."],
            ["human_feedback table", "Stores feedback records for audit and future label repair."],
            ["Future retraining export", "Provides candidate human corrected rows for later model improvement."],
        ],
    )

    add_paragraph_before(ref_anchor, "9.2 Database Table", "Heading 2")
    add_paragraph_before(
        ref_anchor,
        "The new table is named human_feedback. It is created by review_store.py and is checked by the software test suite.",
    )
    add_table_before(
        doc,
        ref_anchor,
        ["Column", "Purpose"],
        [
            ["feedback_id", "Unique identifier for one feedback record."],
            ["review_uid", "Stable hash for the reviewed text."],
            ["review_text", "Original review entered or inspected by the user."],
            ["model_version", "Deployed model pipeline used for the prediction."],
            ["gate_prediction", "No complaint gate output."],
            ["complaint_probability", "Gate probability score."],
            ["predicted_labels", "Model labels stored as JSON."],
            ["corrected_labels", "Human corrected labels stored as JSON."],
            ["topic_scores", "Model topic scores stored as JSON."],
            ["user_decision", "Accept, partial correction, wrong prediction, or not sure."],
            ["correction_reason", "Reviewer explanation."],
            ["user_role", "Reviewer background."],
        ],
    )

    add_paragraph_before(ref_anchor, "9.3 Human Review Feedback Workflow", "Heading 2")
    workflow = [
        "A user enters a review in the Review Intelligence Lab.",
        "The no complaint gate checks whether the review contains complaint content.",
        "The multi-label model predicts complaint topics when complaint content is detected.",
        "The system shows model output, reasoning, topic scores, and governance recommendation.",
        "The reviewer accepts or corrects the prediction in the feedback form.",
        "The system stores the correction in the human_feedback table.",
    ]
    for idx, item in enumerate(workflow, start=1):
        add_paragraph_before(ref_anchor, f"{idx}. {item}")

    add_paragraph_before(ref_anchor, "9.4 Software Testing and Screenshot Evidence", "Heading 2")
    add_paragraph_before(
        ref_anchor,
        "The HCI extension was tested together with the Round 11 deployment prototype. "
        "The latest software test result is 19 passed checks and 0 failed checks. "
        "The new checks cover the human_feedback table and the insert, read, and cleanup flow.",
    )
    add_table_before(
        doc,
        ref_anchor,
        ["Evidence", "Result"],
        [
            ["Python compile check", "Passed for app_upgrade.py, review_store.py, and the test script."],
            ["Round 11 software test suite", "19 passed checks and 0 failed checks."],
            ["human_feedback table", "Created and detected in SQLite."],
            ["Feedback insert/read/delete flow", "Passed."],
            ["Streamlit browser check", "Review Intelligence Lab loaded and HCI form was visible."],
        ],
    )
    add_picture_before(doc, ref_anchor, HCI_ROOT / "outputs" / "hci_review_feedback_screen.png")
    add_paragraph_before(ref_anchor, "Figure 9.1. Human Review Feedback module in the Round 11 Streamlit prototype.")

    add_paragraph_before(ref_anchor, "9.5 User Validation Plan", "Heading 2")
    add_paragraph_before(
        ref_anchor,
        "The current HCI function is complete at the system level. The next validation step is a small user study with 5 to 10 tourism related users or research annotators. "
        "Each participant will inspect three reviews, accept or correct the model output, and complete a short questionnaire. "
        "The questionnaire measures prediction clarity, topic usefulness, correction ease, trust, and willingness to use the module.",
    )

    add_paragraph_before(ref_anchor, "9.6 Future Human in the Loop Learning", "Heading 2")
    add_paragraph_before(
        ref_anchor,
        "The current HCI module collects correction data. It does not yet prove that the model improves. "
        "A stronger human in the loop learning experiment requires enough corrected feedback records, a clean export into training format, retraining, and statistical testing. "
        "The safest next threshold is at least 100 corrected records for a pilot and about 300 corrected records for a stronger experiment.",
    )
    add_paragraph_before(
        ref_anchor,
        "Safe claim: the HCI module supports audit, label repair, and future model improvement. "
        "Unsafe claim at the current stage: the HCI module significantly improves model performance.",
    )

    doc.save(str(OUTPUT_DOCX))


def main() -> None:
    ensure_dirs()
    write_text(HCI_ROOT / "reports" / "HCI_THESIS_MODULE_2026-05-18.md", hci_thesis_module())
    write_text(HCI_ROOT / "user_validation" / "HCI_USER_VALIDATION_PROTOCOL_2026-05-18.md", user_validation_protocol())
    write_text(HCI_ROOT / "hitl_learning" / "HITL_LEARNING_EXTENSION_PLAN_2026-05-18.md", hitl_learning_plan())
    write_user_study_templates()
    write_retraining_template()
    insert_hci_chapter_into_docx()
    print(OUTPUT_DOCX)


if __name__ == "__main__":
    main()
