from __future__ import annotations

import json
import sqlite3
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "软件工程" / "final_se_evidence"
OUT.mkdir(parents=True, exist_ok=True)
DB_PATH = ROOT / "data" / "db" / "reviews.db"
TEST_JSON = ROOT / "software_testing" / "round11_demo_test_results.json"
HCI_JSON = ROOT / "P2人机交互" / "user_validation" / "processed" / "hci_user_validation_summary_2026-05-18.json"


def read_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default


TEST_RESULT = read_json(TEST_JSON, {"total": 0, "passed": 0, "failed": 0, "checks": []})
HCI_RESULT = read_json(HCI_JSON, {})


def db_count(table: str) -> str:
    if not DB_PATH.exists():
        return "database missing"
    try:
        with sqlite3.connect(DB_PATH) as conn:
            count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        return str(count)
    except Exception as exc:
        return f"not available: {exc}"


DB_TABLES = [
    ("raw_reviews", "Stores raw review records used by the system.", db_count("raw_reviews")),
    ("theme_predictions", "Stores predicted complaint or theme outputs.", db_count("theme_predictions")),
    ("complaint_state_predictions", "Stores complaint state prediction outputs.", db_count("complaint_state_predictions")),
    ("governance_signals", "Stores management and governance recommendation signals.", db_count("governance_signals")),
    ("thesis_round9_model_summary", "Stores the main validated model evidence used by the thesis context.", db_count("thesis_round9_model_summary")),
    ("thesis_round10_new_audit_like_gold", "Stores new audit like evaluation evidence.", db_count("thesis_round10_new_audit_like_gold")),
    ("thesis_round11_deployment_status", "Stores the deployed model and prototype status.", db_count("thesis_round11_deployment_status")),
    ("human_feedback", "Stores human review decisions and corrected labels.", db_count("human_feedback")),
]


REQ_ROWS = [
    ["FR1", "The system shall accept tourism review text as input.", "Must", "Streamlit input in app_upgrade.py", "raw_reviews", "Compile app; demo run", "Input text can be processed"],
    ["FR2", "The system shall generate complaint topic predictions.", "Must", "Round 11 topic prediction component", "theme_predictions", "Model file checks", "Complaint topic output"],
    ["FR3", "The system shall separate no complaint and complaint cases.", "Must", "Round 11 no complaint gate", "thesis_round11_deployment_status", "Gate asset checks", "Gate decision and probability"],
    ["FR4", "The system shall store human correction feedback.", "Must", "Human Review Feedback form and review_store.py", "human_feedback", "Insert/read/delete test", "Stored human feedback record"],
    ["FR5", "The system shall allow feedback export for future maintenance.", "Should", "scripts/export_human_feedback_candidates.py", "human_feedback", "Script compile and export check", "Retraining candidate CSV"],
    ["FR6", "The system shall show management oriented outputs.", "Should", "Dashboard recommendation cards", "governance_signals", "Database table check", "Action summary shown to user"],
    ["NFR1", "The system shall be traceable from requirements to tests.", "Must", "Traceability matrix", "All evidence tables", "Manual matrix review", "Requirement coverage evidence"],
    ["NFR2", "The system shall be testable through repeatable software checks.", "Must", "run_round11_demo_tests.py", "Required database tables", f"{TEST_RESULT.get('passed', 0)}/{TEST_RESULT.get('total', 0)} checks passed", "Software test report"],
    ["NFR3", "The system shall be maintainable through model and data version evidence.", "Must", "Versioned model paths and status files", "thesis_round11_deployment_status", "Model path checks", "Maintainer can locate deployed assets"],
    ["NFR4", "The system shall be usable for human review.", "Should", "Human feedback form", "human_feedback; user validation summary", "User validation", "Users can accept, correct, reject, or mark uncertain"],
    ["NFR5", "The system shall be reproducible in a local research environment.", "Must", "Run command and dependency files", "reviews.db", "Deployment checklist", "Prototype can start locally"],
]


TEST_ROWS = [
    [item.get("test", ""), "PASS" if item.get("passed") else "FAIL", str(item.get("detail", ""))]
    for item in TEST_RESULT.get("checks", [])
]


def style_doc(doc: Document) -> None:
    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"].font.size = Pt(12)
    for name in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[name].font.name = "Times New Roman"
        styles[name].font.bold = True
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1)


def shade(cell, fill: str = "1F4E79") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_text(cell, text: str, bold: bool = False, color: str | None = None) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(str(text))
    run.bold = bold
    run.font.name = "Times New Roman"
    run.font.size = Pt(9)
    if color:
        run.font.color.rgb = color
    p.paragraph_format.space_after = Pt(0)
    cell.vertical_alignment = 1


def add_table(doc: Document, title: str, headers: list[str], rows: list[list[str]]) -> None:
    p = doc.add_paragraph()
    p.style = "Caption"
    p.add_run(title).bold = True
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        set_text(table.rows[0].cells[i], h, True)
        shade(table.rows[0].cells[i], "D9EAF7")
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            set_text(cells[i], val)
    doc.add_paragraph()


def para(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.first_line_indent = Inches(0.25)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def build_architecture_png() -> Path:
    path = OUT / "SE_system_architecture_traceable_sdlc.png"
    img = Image.new("RGB", (1800, 980), "white")
    d = ImageDraw.Draw(img)
    try:
        font_title = ImageFont.truetype("arial.ttf", 36)
        font_box = ImageFont.truetype("arial.ttf", 22)
        font_small = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font_title = font_box = font_small = ImageFont.load_default()
    d.text((70, 45), "Traceable SDLC Architecture for Human in the Loop NLP Review Intelligence System", fill="#0F172A", font=font_title)
    boxes = [
        ("1. Requirements Layer\nStakeholders\nFR/NFR\nQuality attributes", (70, 170, 330, 360), "#DBEAFE"),
        ("2. Interface Layer\nStreamlit dashboard\nReview input\nHuman feedback form", (410, 170, 700, 360), "#E0F2FE"),
        ("3. NLP Inference Layer\nNo complaint gate\nComplaint topic predictor\nPrediction scores", (780, 170, 1090, 360), "#CCFBF1"),
        ("4. Database Layer\nSQLite reviews.db\nPredictions\nHuman feedback", (1170, 170, 1470, 360), "#FEF3C7"),
        ("5. Testing Layer\nFile checks\nTable checks\nFeedback flow\nCompile checks", (260, 520, 560, 735), "#FCE7F3"),
        ("6. Deployment Layer\nModel paths\nDatabase path\nRun command\nDependencies", (650, 520, 950, 735), "#EDE9FE"),
        ("7. Maintenance Layer\nFeedback export\nVersion evidence\nFuture retraining candidates", (1040, 520, 1370, 735), "#DCFCE7"),
    ]
    for text, (x1, y1, x2, y2), fill in boxes:
        d.rounded_rectangle((x1, y1, x2, y2), radius=24, fill=fill, outline="#1F2937", width=3)
        lines = text.split("\n")
        d.text((x1 + 20, y1 + 22), lines[0], fill="#111827", font=font_box)
        yy = y1 + 70
        for line in lines[1:]:
            d.text((x1 + 25, yy), f"- {line}", fill="#1F2937", font=font_small)
            yy += 34
    arrows = [
        ((330, 265), (410, 265)),
        ((700, 265), (780, 265)),
        ((1090, 265), (1170, 265)),
        ((850, 360), (800, 520)),
        ((1320, 360), (1210, 520)),
        ((560, 625), (650, 625)),
        ((950, 625), (1040, 625)),
        ((410, 360), (410, 520)),
    ]
    for start, end in arrows:
        d.line((start, end), fill="#334155", width=4)
        ex, ey = end
        d.polygon([(ex, ey), (ex - 14, ey - 8), (ex - 14, ey + 8)], fill="#334155")
    d.text((70, 850), "Main SE evidence: requirements traceability, architecture, database design, test report, deployment checklist, user validation, maintenance plan.", fill="#334155", font=font_small)
    img.save(path)
    return path


def build_requirements_doc() -> Path:
    doc = Document()
    style_doc(doc)
    doc.add_heading("Software Requirements Specification", 0)
    para(doc, "This document specifies the software requirements for the human in the loop NLP review intelligence system. The prediction component is treated as one part of a larger software system. The main engineering concern is traceability from stakeholder needs to modules, database tables, tests, outputs, and maintenance evidence.")
    doc.add_heading("Stakeholders", level=1)
    add_table(doc, "Table 1. Stakeholder needs.", ["Stakeholder", "Need", "System Response"], [
        ["Tourism manager", "Understand complaint themes quickly", "Dashboard and management oriented output"],
        ["Review analyst", "Inspect and correct model predictions", "Human feedback form with corrected labels and reason"],
        ["Developer", "Maintain model paths, database, and test scripts", "Versioned folders, SQLite tables, software test suite"],
        ["System maintainer", "Export feedback for future repair", "Feedback export script and retraining candidate file"],
    ])
    doc.add_heading("Functional and Non Functional Requirements", level=1)
    add_table(doc, "Table 2. Requirements list.", ["ID", "Requirement", "Priority", "Implementation Evidence"], [[r[0], r[1], r[2], r[3]] for r in REQ_ROWS])
    path = OUT / "SE_REQUIREMENTS_SPECIFICATION_FINAL.docx"
    doc.save(path)
    return path


def build_design_doc(arch_path: Path) -> Path:
    doc = Document()
    style_doc(doc)
    doc.add_heading("System Design, Database Design, Testing, Deployment, and Maintenance Plan", 0)
    para(doc, "This document records the engineering design evidence for the software engineering thesis. It describes the system architecture, key database tables, test strategy, deployment checklist, user validation evidence, and maintenance plan.")
    doc.add_heading("System Architecture", level=1)
    para(doc, "The system uses a layered architecture. The interface layer presents the Streamlit dashboard. The inference layer applies the deployed prediction pipeline. The database layer stores review records, prediction outputs, evidence tables, and human feedback. The testing layer verifies files, database tables, feedback workflow, and application compilation. The maintenance layer exports feedback for future review and retraining.")
    doc.add_picture(str(arch_path), width=Inches(6.5))
    doc.add_heading("Database Tables", level=1)
    add_table(doc, "Table 1. Key database tables.", ["Table", "Purpose", "Current Row Count"], DB_TABLES)
    doc.add_heading("Software Test Result", level=1)
    para(doc, f"The current Round 11 demo test suite reports {TEST_RESULT.get('passed', 0)} passed checks out of {TEST_RESULT.get('total', 0)} total checks, with {TEST_RESULT.get('failed', 0)} failed checks.")
    add_table(doc, "Table 2. Software test cases.", ["Test", "Status", "Detail"], TEST_ROWS)
    doc.add_heading("Deployment Checklist", level=1)
    add_table(doc, "Table 3. Deployment readiness checklist.", ["Item", "Evidence"], [
        ["Application entry point", "app_upgrade.py"],
        ["Run command", "streamlit run app_upgrade.py"],
        ["Database path", "data/db/reviews.db"],
        ["Gate model path", "models/round11_no_complaint_gate_my_tourxlm_r_seed42/seed_42"],
        ["Topic model path", "models/round11_multilabel_my_tourxlm_r_ml_seed42/seed_42"],
        ["Dependency file", "requirements.txt"],
        ["Software test script", "software_testing/run_round11_demo_tests.py"],
    ])
    doc.add_heading("User Validation Summary", level=1)
    stats = HCI_RESULT.get("questionnaire_stats", {})
    add_table(doc, "Table 4. User validation indicators.", ["Indicator", "Mean / Count"], [
        ["Questionnaire records", str(HCI_RESULT.get("questionnaire_records", "not available"))],
        ["Task records", str(HCI_RESULT.get("task_records", "not available"))],
        ["Prediction clarity", str(stats.get("q1_prediction_easy_to_understand", {}).get("mean", "not available"))],
        ["Topic usefulness", str(stats.get("q2_topics_useful", {}).get("mean", "not available"))],
        ["Correction ease", str(stats.get("q3_correction_easy_to_use", {}).get("mean", "not available"))],
        ["Willingness to use", str(stats.get("q6_would_use_in_real_workflow", {}).get("mean", "not available"))],
        ["Form clear responses", str(HCI_RESULT.get("form_clear_counts", {}).get("yes", "not available"))],
    ])
    doc.add_heading("Maintenance Plan", level=1)
    add_table(doc, "Table 5. Maintenance and iteration plan.", ["Maintenance Trigger", "Action", "Output"], [
        ["New model version", "Update model path, rerun software tests, record deployment status", "New deployment evidence"],
        ["New database table", "Update schema description and table checks", "Updated database evidence"],
        ["Human feedback collected", "Export feedback candidates and review corrected labels", "Retraining candidate CSV"],
        ["Interface change", "Update screenshot, user workflow, and test cases", "Updated usability evidence"],
        ["Failed test", "Fix affected module and rerun test suite", "Corrected test report"],
    ])
    path = OUT / "SE_SYSTEM_DESIGN_TEST_DEPLOYMENT_MAINTENANCE_FINAL.docx"
    doc.save(path)
    return path


def build_xlsx() -> Path:
    wb = Workbook()
    wb.remove(wb.active)
    sheets = [
        ("Requirements", ["ID", "Requirement", "Priority", "Implementation Evidence", "Database Evidence", "Test Evidence", "Output Evidence"], REQ_ROWS),
        ("Database Tables", ["Table", "Purpose", "Current Row Count"], DB_TABLES),
        ("Software Tests", ["Test", "Status", "Detail"], TEST_ROWS),
        ("Deployment", ["Item", "Evidence"], [
            ["Application entry point", "app_upgrade.py"],
            ["Run command", "streamlit run app_upgrade.py"],
            ["Database path", "data/db/reviews.db"],
            ["Gate model path", "models/round11_no_complaint_gate_my_tourxlm_r_seed42/seed_42"],
            ["Topic model path", "models/round11_multilabel_my_tourxlm_r_ml_seed42/seed_42"],
            ["Dependency file", "requirements.txt"],
            ["Software test script", "software_testing/run_round11_demo_tests.py"],
        ]),
    ]
    for name, headers, rows in sheets:
        ws = wb.create_sheet(name)
        ws.append(headers)
        for row in rows:
            ws.append(row)
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E79")
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for col in range(1, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(col)].width = 28
        ws.freeze_panes = "A2"
    path = OUT / "SE_FINAL_EVIDENCE_TABLES.xlsx"
    wb.save(path)
    return path


def build_readme(files: list[Path]) -> Path:
    path = OUT / "README_SE_FINAL_EVIDENCE_PACKAGE.md"
    lines = [
        "# Software Engineering Final Evidence Package",
        "",
        "This package supports the Software Engineering thesis direction. It treats the NLP model as a prediction component inside a traceable software system.",
        "",
        "## Included Files",
    ]
    for f in files:
        lines.append(f"- `{f.name}`")
    lines.extend([
        "",
        "## Current Evidence Status",
        f"- Software tests: {TEST_RESULT.get('passed', 0)}/{TEST_RESULT.get('total', 0)} passed.",
        f"- SQLite database: `{DB_PATH}`.",
        f"- Human feedback table rows: {db_count('human_feedback')}.",
        f"- User validation questionnaire records: {HCI_RESULT.get('questionnaire_records', 'not available')}.",
        f"- User validation task records: {HCI_RESULT.get('task_records', 'not available')}.",
        "",
        "## Missing Before Final Thesis",
        "- If the thesis wants to claim live human feedback collection inside the deployed app, collect real feedback rows in the Streamlit demo because the current `human_feedback` table has 0 persistent real rows.",
        "- Add final supervisor, student, faculty, and formatting details before formal submission.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    arch = build_architecture_png()
    req_doc = build_requirements_doc()
    design_doc = build_design_doc(arch)
    xlsx = build_xlsx()
    readme = build_readme([arch, req_doc, design_doc, xlsx])
    package = OUT / "SE_FINAL_EVIDENCE_PACKAGE.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as z:
        for f in [arch, req_doc, design_doc, xlsx, readme]:
            z.write(f, arcname=f.name)
    print(json.dumps({
        "output_dir": str(OUT),
        "files": [str(f) for f in [arch, req_doc, design_doc, xlsx, readme, package]],
        "software_tests": f"{TEST_RESULT.get('passed', 0)}/{TEST_RESULT.get('total', 0)}",
        "human_feedback_rows": db_count("human_feedback"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
