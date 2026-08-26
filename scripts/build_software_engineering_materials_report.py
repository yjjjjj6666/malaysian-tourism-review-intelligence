from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
MAT_DIR = ROOT / "docs" / "software_engineering_materials"
OUT_DOCX = ROOT / "thesis_drafts" / "P2_final_software_engineering_materials_2026-05-17.docx"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def setup_doc(document: Document) -> None:
    style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing = 1.5
    for section in document.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)


def add_df_table(document: Document, df: pd.DataFrame, max_rows: int | None = None) -> None:
    if max_rows is not None:
        df = df.head(max_rows)
    if df.empty:
        document.add_paragraph("No rows available.")
        return
    table = document.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    for idx, col in enumerate(df.columns):
        table.rows[0].cells[idx].text = str(col)
        for run in table.rows[0].cells[idx].paragraphs[0].runs:
            run.bold = True
    for _, row in df.iterrows():
        cells = table.add_row().cells
        for idx, col in enumerate(df.columns):
            cells[idx].text = str(row[col])


def add_heading(document: Document, text: str, level: int = 1) -> None:
    document.add_heading(text, level=level)


def main() -> None:
    document = Document()
    setup_doc(document)
    title = document.add_heading("P2 Final Software Engineering Materials", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = document.add_paragraph("Malaysian Tourism Review Intelligence System")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = document.add_paragraph("Prepared for P2 thesis integration and supervisor review")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading(document, "1. Purpose", 1)
    document.add_paragraph(
        "This document records the final software engineering evidence for the P2 stage. "
        "The research claim and the deployed prototype are separated. Round 9 is used for the main statistical claim. "
        "Round 11 is used for the final Streamlit prototype because it adds a no-complaint gate."
    )

    add_heading(document, "2. System Architecture", 1)
    document.add_paragraph(
        "The system contains data storage, preprocessing, a research evaluation layer, a deployment pipeline, "
        "a Streamlit interface, user study evidence, and testing evidence."
    )
    arch_png = MAT_DIR / "figures" / "round11_deployment_architecture.png"
    if arch_png.exists():
        document.add_picture(str(arch_png), width=Inches(6.5))
        document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    add_heading(document, "3. Database Tables", 1)
    document.add_paragraph(
        "The main database is data/db/reviews.db. It stores raw reviews, derived predictions, governance outputs, "
        "model evidence tables, user study summaries, and Round 11 deployment status."
    )
    key_tables = pd.read_csv(MAT_DIR / "tables" / "database_key_tables_for_thesis.csv")
    add_df_table(document, key_tables)

    add_heading(document, "4. Model and Evidence Inventory", 1)
    model_inventory = pd.read_csv(MAT_DIR / "tables" / "model_and_evidence_inventory.csv")
    add_df_table(document, model_inventory)

    add_heading(document, "5. Demo Screenshots", 1)
    document.add_paragraph(
        "The final demo is app_upgrade.py. It uses the Round 11 two-stage pipeline. "
        "The screenshots below show the dashboard status and the Review Intelligence Lab."
    )
    for image_name, caption in [
        ("home_round11_status.png", "Home page with Round 9 research status and Round 11 deployment status."),
        ("review_lab_input.png", "Review Intelligence Lab input screen."),
        ("review_lab_round11_output.png", "Round 11 gate output after analysis."),
    ]:
        image_path = MAT_DIR / "screenshots" / image_name
        if image_path.exists():
            document.add_paragraph(caption)
            document.add_picture(str(image_path), width=Inches(6.5))

    add_heading(document, "6. Software Testing", 1)
    test_report = load_json(ROOT / "software_testing" / "round11_demo_test_results.json")
    document.add_paragraph(
        f"Round 11 targeted software checks: {test_report.get('passed', 0)} passed out of "
        f"{test_report.get('total', 0)} checks. Failed checks: {test_report.get('failed', 0)}."
    )
    test_df = pd.DataFrame(test_report.get("checks", []))
    if not test_df.empty:
        add_df_table(document, test_df[["test", "passed", "detail"]])

    add_heading(document, "7. User Study Summary", 1)
    user_summary = load_json(ROOT / "results" / "round9_user_study" / "round9_user_study_summary.json")
    document.add_paragraph(
        "The user study provides early usability evidence. It should be reported as a small prototype evaluation, "
        "not as full deployment validation."
    )
    user_df = pd.DataFrame(
        [
            {"item": "Questionnaire records", "value": user_summary.get("questionnaire_responses")},
            {"item": "Task judgements", "value": user_summary.get("task_judgements")},
            {"item": "Exact label-set agreement", "value": user_summary.get("participant_model_exact_agreement_rate")},
            {"item": "Mean model reasonableness", "value": user_summary.get("mean_model_prediction_reasonable")},
            {"item": "Mean task-level multi-label usefulness", "value": user_summary.get("mean_multilabel_output_useful_task_level")},
        ]
    )
    add_df_table(document, user_df)

    add_heading(document, "8. Run Instructions", 1)
    document.add_paragraph("Run the final demo with:")
    document.add_paragraph("streamlit run app_upgrade.py")
    document.add_paragraph(
        "The first Round 11 inference can be slow on CPU because the gate model and the multi-label topic model both load transformer weights. "
        "For live demonstration, open the app before the presentation and run one warm-up review."
    )

    add_heading(document, "9. Safe Thesis Wording", 1)
    document.add_paragraph(
        "Round 9 is used for the main statistical claim because it gives the strongest controlled-test significant comparison against XLM-R-ML. "
        "Round 11 is used for the final prototype because it adds a no-complaint gate and provides a more practical two-stage deployment pipeline."
    )
    document.add_paragraph(
        "Do not claim that Round 11 significantly replaces Round 9. Round 11 is a deployment upgrade, not the main statistical claim."
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUT_DOCX)
    print(OUT_DOCX)


if __name__ == "__main__":
    main()
