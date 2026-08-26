from __future__ import annotations

import json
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


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "软件工程" / "next_stage"
OUT.mkdir(parents=True, exist_ok=True)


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


def para(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.first_line_indent = Inches(0.25)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def shade(cell, fill: str = "D9EAF7") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(str(text))
    run.bold = bold
    run.font.name = "Times New Roman"
    run.font.size = Pt(9)
    p.paragraph_format.space_after = Pt(0)


def add_table(doc: Document, title: str, headers: list[str], rows: list[list[str]]) -> None:
    p = doc.add_paragraph()
    p.style = "Caption"
    p.add_run(title).bold = True
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        set_cell(table.rows[0].cells[i], h, True)
        shade(table.rows[0].cells[i])
    for row in rows:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            set_cell(cells[i], v)
    doc.add_paragraph()


CHAPTER_ROWS = [
    ["4.1 Implementation Overview", "Describe implemented Streamlit, SQLite, model component, HCI feedback module, and file structure.", "Implementation screenshots and file/module list."],
    ["4.2 Requirement Coverage Results", "Report which FR/NFR are covered by modules, tables, tests, and outputs.", "Requirement traceability matrix."],
    ["4.3 Architecture and Database Results", "Explain final architecture and key database tables.", "Architecture figure and table count summary."],
    ["4.4 Software Testing Results", "Report 19/19 test pass result and explain test types.", "Round 11 demo test report."],
    ["4.5 Deployment Readiness Results", "Show run command, dependencies, model paths, and database path.", "Deployment checklist."],
    ["4.6 User Validation Results", "Report current pilot user validation and later live feedback collection.", "Questionnaire and task record summary."],
    ["4.7 Maintainability Results", "Explain how model paths, DB tables, feedback export, and version evidence support maintenance.", "Maintenance plan and export command."],
    ["5.1 Discussion of RQ1", "Discuss how requirements were specified and traced.", "Requirement coverage evidence."],
    ["5.2 Discussion of RQ2", "Discuss architecture and risk reduction.", "Architecture and deployment evidence."],
    ["5.3 Discussion of RQ3", "Discuss testability, usability, maintainability, and deployment readiness.", "Test, user, and maintenance evidence."],
    ["5.4 Limitations", "Prototype scale, local SQLite, no production auth, no cloud monitoring, live feedback not yet complete.", "Limitations table."],
    ["5.5 Future Work", "Cloud deployment, access control, monitoring, larger user feedback, retraining loop.", "Roadmap."],
]


TASK_ROWS = [
    ["1", "Run final Streamlit demo locally", "Student", "Pending", "Confirm app loads with Round 11 pipeline."],
    ["2", "Collect 5-10 real human feedback sessions", "Student + participants", "Pending", "Users submit feedback through Streamlit, not Excel."],
    ["3", "Export human feedback records", "Student", "Pending", "Run scripts/export_human_feedback_candidates.py."],
    ["4", "Update Chapter 4 user validation result", "Student", "Pending", "Report real feedback count and common correction reasons."],
    ["5", "Insert final screenshots into SE report", "Student", "Pending", "Home page, prediction page, feedback form."],
    ["6", "Update final test report", "Student", "Ready", "Current software test: 19/19 passed."],
    ["7", "Prepare supervisor presentation", "Student", "Pending", "Use SE evidence, not model performance."],
]

EVIDENCE_ROWS = [
    [
        "Amershi et al. (2019)",
        "Software engineering for ML has a different workflow from traditional software. It includes data, model training, evaluation, deployment, and monitoring.",
        "A working NLP model alone is not a complete software engineering artifact.",
        "This study chooses the topic because the prototype needs a full SDLC process around the prediction component.",
        "RQ2 / RO2",
    ],
    [
        "Sculley et al. (2015)",
        "ML systems create hidden technical debt through data dependencies, configuration issues, feedback loops, and system level interactions.",
        "A prototype without versioning, database evidence, test evidence, and maintenance planning can become hard to maintain.",
        "The study addresses this by adding model path evidence, database traceability, testing, and maintenance export.",
        "SP2 / RQ2 / RO2",
    ],
    [
        "Riccio et al. (2020)",
        "ML based systems bring testing challenges because their behaviour is shaped by both code and training data.",
        "Testing only normal software functions is not enough for an ML enabled system.",
        "The study addresses this by testing files, database tables, model assets, feedback flow, and app compilation.",
        "SP3 / RQ3 / RO3",
    ],
    [
        "Habibullah et al. (2023)",
        "Non functional requirements for ML systems are difficult because they may refer to data, model, or whole system behaviour.",
        "The system needs NFRs such as traceability, testability, maintainability, usability, and reproducibility.",
        "The study defines these NFRs and maps them to modules, database tables, tests, and outputs.",
        "SP1 / RQ1 / RO1",
    ],
    [
        "Habiba et al. (2024)",
        "Requirements engineering for AI based systems is still immature and faces challenges in specification, explainability, and end user gap.",
        "Stakeholder needs must be translated into clear system requirements and reviewable outputs.",
        "The study builds a requirements specification and a requirement traceability matrix.",
        "SP1 / RQ1 / RO1",
    ],
    [
        "Kreuzberger et al. (2023)",
        "MLOps covers development, deployment, operation, and lifecycle management for ML systems.",
        "A research prototype needs deployment and maintenance evidence, not only a running demo.",
        "The study documents model paths, database path, run command, dependency files, and maintenance workflow.",
        "SP2 / RQ2 / RO2",
    ],
    [
        "Wang et al. (2021)",
        "Human in the loop NLP places human feedback inside NLP workflows, including evaluation, correction, and future learning.",
        "Tourism complaint predictions can be uncertain, so users need a review and correction path.",
        "The study implements a human feedback table and a review workflow for accept, correct, reject, and not sure decisions.",
        "SP3 / RQ3 / RO3",
    ],
]

FINAL_RQ_RO_ROWS = [
    [
        "RQ1",
        "How can software requirements for an ML enabled tourism review intelligence system be specified and traced to software modules, database tables, test cases, and system outputs?",
        "RO1",
        "To develop a traceable requirements specification that maps stakeholder needs to functional requirements, non functional requirements, software modules, database tables, test cases, and expected outputs.",
        "Requirements engineering and traceability",
    ],
    [
        "RQ2",
        "How can an SDLC based architecture integrate NLP prediction, Streamlit user interface, SQLite database storage, human feedback workflow, deployment evidence, and maintenance support into one working software system?",
        "RO2",
        "To design and implement an SDLC based system architecture that integrates NLP inference, Streamlit interface, SQLite database, human feedback table, deployment configuration, and maintenance workflow.",
        "System architecture and implementation",
    ],
    [
        "RQ3",
        "To what extent does the implemented system satisfy software engineering criteria such as requirement coverage, software test pass rate, database readiness, deployment reproducibility, usability, and maintainability?",
        "RO3",
        "To evaluate the system using requirement traceability, software tests, database checks, deployment readiness checks, and maintainability analysis.",
        "Software engineering evaluation",
    ],
    [
        "RQ4",
        "How do users interact with the human in the loop review workflow when inspecting, accepting, correcting, or rejecting NLP generated complaint topic predictions?",
        "RO4",
        "To evaluate user interaction with the human in the loop review workflow through usability, trust, correction behaviour, and perceived review difficulty.",
        "HCI and human feedback evaluation",
    ],
]


def build_chapter45_doc() -> Path:
    doc = Document()
    style_doc(doc)
    doc.add_heading("Software Engineering Thesis Chapter 4 and Chapter 5 Writing Plan", 0)
    para(doc, "This document prepares the next stage after the P1 Chapter 1 to Chapter 3 report. It keeps the thesis inside software engineering by focusing on implementation evidence, requirement coverage, testing, deployment readiness, user validation, and maintainability.")
    doc.add_heading("Chapter 4: Implementation and Evaluation Results", level=1)
    para(doc, "Chapter 4 should report what was implemented and how the software engineering evidence was evaluated. It should not be written as a model performance chapter. Model paths and prediction components may be mentioned only as system components.")
    doc.add_heading("Chapter 5: Discussion, Limitations, and Future Work", level=1)
    para(doc, "Chapter 5 should answer the research questions. It should explain whether the SDLC based approach improved traceability, testability, deployment readiness, usability, and maintainability. It should also report limitations honestly.")
    add_table(doc, "Table 1. Proposed Chapter 4 and Chapter 5 structure.", ["Section", "Purpose", "Evidence"], CHAPTER_ROWS)
    doc.add_heading("Safe Wording", level=1)
    para(doc, "Use this wording: The prototype implements and tests a human feedback workflow. The feedback table is ready for live collection. The current software tests pass. The system is traceable from requirements to modules, database tables, tests, and outputs.")
    para(doc, "Avoid this wording until real feedback records are collected: The deployed system collected real human feedback records. Also avoid claiming that human feedback improves model accuracy unless retraining and statistical testing are completed.")
    path = OUT / "SE_CHAPTER4_5_WRITING_PLAN_FINAL.docx"
    doc.save(path)
    return path


def build_supervisor_brief_doc() -> Path:
    doc = Document()
    style_doc(doc)
    doc.add_heading("Supervisor Brief: Software Engineering Positioning", 0)
    para(doc, "This study is positioned as a software engineering thesis, not as a model improvement thesis. The prediction model is treated as a component inside a larger system. The main research object is the SDLC based engineering process used to specify, design, test, deploy, and maintain the system.")
    doc.add_heading("Main Contribution", level=1)
    para(doc, "The main contribution is a traceable SDLC framework for a human in the loop NLP review intelligence system. The framework links requirements, modules, database tables, test cases, user feedback, deployment evidence, and maintenance outputs.")
    doc.add_heading("Research Questions", level=1)
    for line in [
        "RQ1 asks how requirements can be specified and traced to modules, database tables, tests, and feedback outputs.",
        "RQ2 asks how an SDLC based architecture can reduce maintainability and deployment risks.",
        "RQ3 asks how effective the implemented system is in requirement coverage, software testing, database readiness, deployment reproducibility, usability, and maintainability.",
    ]:
        para(doc, line)
    doc.add_heading("Current Evidence", level=1)
    add_table(doc, "Table 1. Evidence prepared for supervisor review.", ["Evidence Type", "Current Status"], [
        ["P1 Chapter 1 to 3", "Completed as final P1 version."],
        ["Requirement specification", "Prepared."],
        ["Traceability matrix", "Prepared."],
        ["Architecture diagram", "Prepared."],
        ["Database table summary", "Prepared."],
        ["Software tests", "19/19 passed."],
        ["User validation", "Pilot questionnaire and task summary prepared."],
        ["Live human feedback", "Pending. Table exists but has 0 persistent real rows."],
    ])
    path = OUT / "SE_SUPERVISOR_BRIEF_FINAL.docx"
    doc.save(path)
    return path


def build_live_feedback_protocol_doc() -> Path:
    doc = Document()
    style_doc(doc)
    doc.add_heading("Live Human Feedback Collection Protocol", 0)
    para(doc, "This protocol is used only after the current P1 is accepted by the supervisor. The goal is to collect real human feedback through the Streamlit prototype so that the software engineering thesis can report live feedback evidence in Chapter 4.")
    doc.add_heading("Participant Requirement", level=1)
    para(doc, "Collect feedback from 5 to 10 participants. Suitable participants include tourism management students, hospitality students, review analysts, or research annotators. Each participant should review at least 5 examples through the Streamlit interface.")
    doc.add_heading("Procedure", level=1)
    rows = [
        ["Step 1", "Start the app", "Run streamlit run app_upgrade.py on the host machine."],
        ["Step 2", "Open the Review Intelligence Lab", "Participant reads the review and model output."],
        ["Step 3", "Submit feedback", "Participant selects accept, correct, reject, or not sure."],
        ["Step 4", "Write correction reason", "Participant must write a short reason if the output is not accepted."],
        ["Step 5", "Check database", "Researcher checks row count in human_feedback."],
        ["Step 6", "Export feedback", "Run scripts/export_human_feedback_candidates.py."],
    ]
    add_table(doc, "Table 1. Live feedback collection steps.", ["Step", "Action", "Evidence"], rows)
    doc.add_heading("Minimum Evidence Needed", level=1)
    para(doc, "For a small P2 prototype evaluation, collect at least 30 feedback rows. For a stronger thesis claim, collect 100 feedback rows. Do not claim model improvement unless the feedback is later adjudicated, used for retraining, and evaluated statistically.")
    path = OUT / "SE_LIVE_FEEDBACK_COLLECTION_PROTOCOL_FINAL.docx"
    doc.save(path)
    return path


def build_next_tasks_xlsx() -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Next Tasks"
    ws.append(["No.", "Task", "Owner", "Status", "Evidence / Note"])
    for row in TASK_ROWS:
        ws.append(row)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E79")
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    widths = [8, 36, 18, 14, 48]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    path = OUT / "SE_NEXT_STAGE_TASK_TRACKER.xlsx"
    wb.save(path)
    return path


def build_presentation_outline_md() -> Path:
    path = OUT / "SE_P1_PRESENTATION_OUTLINE_FINAL.md"
    lines = [
        "# Software Engineering P1 Presentation Outline",
        "",
        "1. Cover: Traceable SDLC Framework for a Human in the Loop NLP Review Intelligence System.",
        "2. Research Introduction: ML enabled systems need software lifecycle evidence.",
        "3. Problem Statement: requirements traceability gap, architecture and maintainability gap, testing and human review gap.",
        "4. Aim, RQ, and RO: three aligned RQ and RO.",
        "5. Literature Review: SE for ML, RE for AI, ML testing, MLOps, HITL NLP.",
        "6. Research Gap: student level ML prototypes often lack lifecycle evidence.",
        "7. Conceptual Framework: requirements, SDLC, architecture, quality assurance, maintenance.",
        "8. Methodology: SDLC phases adapted for the case system.",
        "9. System Architecture: Streamlit, prediction component, SQLite, testing, feedback, maintenance.",
        "10. Requirements and Traceability: show traceability matrix.",
        "11. Testing and Deployment Plan: 19 software checks and run command.",
        "12. User Validation and Maintenance Plan: pilot validation and future live feedback.",
        "13. Expected Contributions: traceable SDLC framework and evidence package.",
        "14. Limitations: research prototype, local SQLite, no production security yet.",
        "15. Conclusion: thesis is software engineering because it evaluates system lifecycle quality, not model accuracy.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_literature_evidence_doc() -> Path:
    doc = Document()
    style_doc(doc)
    doc.add_heading("Literature Backed Problem Statement for Supervisor Review", 0)
    para(doc, "This document answers the supervisor's question: why was this topic selected, which papers show the problem, and how the study responds to that problem. The topic is not selected because the project has an NLP model. It is selected because software engineering literature shows that ML enabled systems need requirements traceability, lifecycle control, testing, deployment evidence, human feedback, and maintenance planning.")
    doc.add_heading("Direct Answer", level=1)
    para(doc, "The topic is selected because ML enabled NLP prototypes often stop at prediction output, while software engineering literature shows that production ready ML systems need a wider lifecycle. The case system is therefore studied as a software engineering artifact. The research problem is the absence of a traceable SDLC process around a human in the loop NLP review intelligence system.")
    doc.add_heading("Problem Evidence From Literature", level=1)
    add_table(
        doc,
        "Table 1. Literature evidence behind the problem statement.",
        ["Paper", "Problem Found in Literature", "Problem Used in This Thesis", "How This Study Responds", "Mapped RQ/RO"],
        EVIDENCE_ROWS,
    )
    doc.add_heading("How to Explain This to the Supervisor", level=1)
    para(doc, "A concise answer is: I selected this topic because software engineering research shows that ML systems are difficult to maintain and test when they are treated only as models. Amershi et al. show that ML development has a wider workflow than normal software. Sculley et al. show that ML systems create hidden technical debt. Riccio et al. show that ML based systems create new testing challenges. Requirements engineering papers show that AI systems need clearer requirements and non functional requirements. Therefore, my thesis focuses on building a traceable SDLC framework for a human in the loop NLP review intelligence system.")
    doc.add_heading("Safe Problem Statement", level=1)
    para(doc, "The software engineering problem is that an ML enabled NLP prototype can produce predictions but still lack a traceable lifecycle. It may not clearly connect stakeholder needs to requirements, modules, database tables, tests, deployment evidence, human feedback, and maintenance outputs. This creates a gap between a working prototype and a maintainable software engineering artifact.")
    path = OUT / "SE_LITERATURE_BACKED_PROBLEM_STATEMENT_FINAL.docx"
    doc.save(path)
    return path


def build_final_rq_ro_and_evidence_doc() -> Path:
    doc = Document()
    style_doc(doc)
    doc.add_heading("Final Software Engineering RQ, RO, and Literature Evidence Document", 0)
    para(doc, "This document organizes the final research questions, research objectives, research problem, topic justification, and literature evidence for the software engineering thesis direction. It is written as a supervisor facing document. The study is positioned as software engineering with an HCI extension, not as a model improvement thesis.")
    doc.add_heading("Proposed Research Topic", level=1)
    para(doc, "A Traceable SDLC and Human in the Loop Evaluation Framework for an ML Enabled Tourism Review Intelligence System.")
    doc.add_heading("Research Problem", level=1)
    para(doc, "Many ML enabled software prototypes can generate predictions, but they often lack software engineering evidence. They may not clearly show how stakeholder needs are translated into requirements, how system modules are designed, how database records are traced, how software tests verify the workflow, how deployment is prepared, and how human feedback is collected for maintenance.")
    para(doc, "This creates a gap between a working AI prototype and a maintainable software engineering system. Therefore, this study focuses on the SDLC process, requirement traceability, system design, software testing, deployment readiness, maintainability, and human in the loop review workflow of an ML enabled tourism review intelligence system.")
    doc.add_heading("Research Aim", level=1)
    para(doc, "The aim of this study is to design, implement, and evaluate a traceable SDLC and human in the loop framework for an ML enabled tourism review intelligence system.")
    doc.add_heading("Research Questions and Research Objectives", level=1)
    add_table(
        doc,
        "Table 1. Final RQ and RO mapping.",
        ["RQ", "Research Question", "RO", "Research Objective", "Main Area"],
        FINAL_RQ_RO_ROWS,
    )
    doc.add_heading("Why This Topic Was Selected", level=1)
    para(doc, "This topic was selected because software engineering literature shows that ML enabled systems need more than prediction outputs. A working ML model can still be difficult to test, deploy, review, maintain, and improve if the surrounding software process is weak. The selected case system is therefore studied as a software engineering artifact. The research focuses on how the system can be specified, designed, tested, deployed, and maintained through SDLC and human feedback.")
    doc.add_heading("Literature Evidence", level=1)
    add_table(
        doc,
        "Table 2. Literature evidence for selecting the topic.",
        ["Paper", "Problem Found in Literature", "Problem Used in This Thesis", "How This Study Responds", "Mapped RQ/RO"],
        EVIDENCE_ROWS,
    )
    doc.add_heading("Problem Statement With Literature Support", level=1)
    para(doc, "Although ML enabled software systems are increasingly used in decision support tasks, many prototypes still focus mainly on prediction output. Prior software engineering research shows that ML systems require lifecycle support, requirement traceability, testing, deployment control, and maintenance planning. Prior HCI and human in the loop NLP research also shows that users need ways to inspect and correct model output. Therefore, this study addresses the lack of a traceable SDLC and human feedback framework for an ML enabled tourism review intelligence system.")
    doc.add_heading("How This Study Solves the Problem", level=1)
    add_table(
        doc,
        "Table 3. Problem solution mapping.",
        ["Problem Area", "Solution in This Study", "Evidence"],
        [
            ["Requirements and traceability", "Create requirements specification and traceability matrix.", "FR/NFR table and requirement to module/test/database mapping."],
            ["Architecture and maintainability", "Design SDLC based architecture with interface, inference, database, testing, deployment, and maintenance layers.", "System architecture diagram and database summary."],
            ["Testing and deployment", "Run repeatable software checks and document run command, dependencies, model paths, and database path.", "19/19 software checks and deployment checklist."],
            ["Human feedback", "Implement and evaluate a human review workflow for accepting, correcting, rejecting, or marking model outputs as uncertain.", "Human feedback form, `human_feedback` table, and user validation plan."],
        ],
    )
    doc.add_heading("Short Answer for Supervisor", level=1)
    para(doc, "I selected this topic because the literature shows that ML enabled software systems need more than prediction accuracy. Amershi et al. (2019) show that ML development requires a broader software engineering lifecycle. Sculley et al. (2015) show that ML systems create hidden technical debt. Riccio et al. (2020) show that ML based systems create testing challenges. Habiba et al. (2024) and Habibullah et al. (2023) show that AI and ML systems require clearer requirements and non functional requirements. Kreuzberger et al. (2023) shows that MLOps requires deployment and lifecycle management. Wang et al. (2021) shows that human feedback is important in NLP workflows. Therefore, my thesis focuses on a traceable SDLC and human in the loop framework for an ML enabled tourism review intelligence system.")
    doc.add_heading("References Used in This Evidence Document", level=1)
    refs = [
        "Amershi et al. (2019) - Software engineering for machine learning.",
        "Sculley et al. (2015) - Hidden technical debt in machine learning systems.",
        "Riccio et al. (2020) - Testing machine learning based systems.",
        "Habiba et al. (2024) - Requirements engineering for AI based systems.",
        "Habibullah et al. (2023) - Non functional requirements for machine learning.",
        "Kreuzberger et al. (2023) - MLOps overview, definition, and architecture.",
        "Wang et al. (2021) - Human in the loop NLP survey.",
    ]
    for ref in refs:
        para(doc, ref)
    path = OUT / "SE_FINAL_RQ_RO_AND_LITERATURE_EVIDENCE.docx"
    doc.save(path)
    return path


def main() -> None:
    files = [
        build_chapter45_doc(),
        build_supervisor_brief_doc(),
        build_live_feedback_protocol_doc(),
        build_literature_evidence_doc(),
        build_final_rq_ro_and_evidence_doc(),
        build_next_tasks_xlsx(),
        build_presentation_outline_md(),
    ]
    readme = OUT / "README_SE_NEXT_STAGE.md"
    readme.write_text(
        "# Software Engineering Next Stage Package\n\n"
        "This package prepares the next work after the P1 Chapter 1 to Chapter 3 report.\n\n"
        "Important boundary: live human feedback is not yet completed. The `human_feedback` table exists and is tested, but it currently has 0 persistent real rows.\n\n"
        + "\n".join(f"- `{f.name}`" for f in files)
        + "\n",
        encoding="utf-8",
    )
    files.append(readme)
    package = OUT / "SE_NEXT_STAGE_PACKAGE.zip"
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, arcname=f.name)
    print(json.dumps({"output_dir": str(OUT), "files": [str(f) for f in files], "zip": str(package)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
