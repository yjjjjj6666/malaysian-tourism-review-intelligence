from __future__ import annotations

import json
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "软件工程" / "final_english_p1"
OUT.mkdir(parents=True, exist_ok=True)

TITLE = (
    "A Traceable SDLC and Human in the Loop Evaluation Framework "
    "for an ML Enabled Tourism Review Intelligence System"
)

REFERENCES = [
    "Giray, G. (2021). A software engineering perspective on engineering machine learning systems: State of the art and challenges. Journal of Systems and Software, 180, 111031. https://doi.org/10.1016/j.jss.2021.111031",
    "Habiba, U., Haug, M., Bogner, J., & Wagner, S. (2024). How mature is requirements engineering for AI-based systems? A systematic mapping study on practices, challenges, and future research directions. Requirements Engineering, 29, 567-600. https://doi.org/10.1007/s00766-024-00432-3",
    "Habibullah, K. M., Gay, G., & Horkoff, J. (2023). Non-functional requirements for machine learning: Understanding current use and challenges among practitioners. Requirements Engineering, 28, 283-316. https://doi.org/10.1007/s00766-022-00395-3",
    "Kreuzberger, D., Kuehl, N., & Hirschl, S. (2023). Machine learning operations (MLOps): Overview, definition, and architecture. IEEE Access, 11, 31866-31879. https://doi.org/10.1109/ACCESS.2023.3262138",
    "Mosqueira-Rey, E., Hernandez-Pereira, E., Alonso-Rios, D., Bobes-Bascaran, J., & Fernandez-Leal, A. (2023). Human-in-the-loop machine learning: A state of the art. Artificial Intelligence Review, 56, 3005-3054. https://doi.org/10.1007/s10462-022-10246-w",
    "Riccio, V., Jahangirova, G., Stocco, A., Humbatova, N., Weiss, M., & Tonella, P. (2020). Testing machine learning based systems: A systematic mapping. Empirical Software Engineering, 25, 5193-5254. https://doi.org/10.1007/s10664-020-09881-0",
    "Serban, A., van der Blom, K., Hoos, H., & Visser, J. (2024). Software engineering practices for machine learning: Adoption, effects, and team assessment. Journal of Systems and Software, 209, 111907. https://doi.org/10.1016/j.jss.2023.111907",
    "Studer, S., Bui, T. B., Drescher, C., Hanuschkin, A., Winkler, L., Peters, S., & Mueller, K. R. (2021). Towards CRISP-ML(Q): A machine learning process model with quality assurance methodology. Machine Learning and Knowledge Extraction, 3(2), 392-413. https://doi.org/10.3390/make3020020",
    "Wu, X., Xiao, L., Sun, Y., Zhang, J., Ma, T., & He, L. (2022). A survey of human-in-the-loop for machine learning. Future Generation Computer Systems, 135, 364-381. https://doi.org/10.1016/j.future.2022.05.014",
]


RQ_RO_ROWS = [
    [
        "RQ1",
        "How can the requirements of an ML enabled tourism review intelligence system be specified and traced to software modules, database tables, test cases, and system outputs?",
        "RO1",
        "To develop a traceable requirements specification that maps stakeholder needs to functional requirements, non functional requirements, software modules, database tables, test cases, and expected outputs.",
    ],
    [
        "RQ2",
        "How can an SDLC based architecture integrate NLP prediction, Streamlit user interface, SQLite database storage, human feedback workflow, deployment evidence, and maintenance support into one working system?",
        "RO2",
        "To design and implement an SDLC based system architecture that integrates NLP inference, Streamlit interface, SQLite database, human feedback table, deployment configuration, and maintenance workflow.",
    ],
    [
        "RQ3",
        "To what extent does the implemented system satisfy software engineering criteria such as requirement coverage, software test pass rate, database readiness, deployment reproducibility, usability, and maintainability?",
        "RO3",
        "To evaluate the system using requirement traceability, software tests, database checks, deployment readiness checks, usability analysis, and maintainability analysis.",
    ],
    [
        "RQ4",
        "How do users interact with the human in the loop review workflow when inspecting, accepting, correcting, or rejecting NLP generated complaint topic predictions?",
        "RO4",
        "To evaluate user interaction with the human in the loop review workflow through usability, trust, correction behaviour, and perceived review difficulty.",
    ],
]


EVIDENCE_ROWS = [
    [
        "Giray (2021)",
        "Machine learning systems raise engineering challenges beyond model construction, and the literature still needs stronger system level design and process support.",
        "The case system needs to be studied as software, not only as a prediction model.",
        "Supports the SDLC framing, architecture design, and software engineering evaluation.",
    ],
    [
        "Serban et al. (2024)",
        "Software engineering practices for machine learning vary in adoption and effect, so teams need evidence based engineering practice assessment.",
        "The system needs documented engineering practices rather than only a working prototype.",
        "Supports requirement coverage, testing evidence, maintenance planning, and process evaluation.",
    ],
    [
        "Habiba et al. (2024)",
        "Requirements engineering for AI based systems is still immature and faces specification, validation, and stakeholder communication challenges.",
        "The system needs explicit requirements and traceability from stakeholder needs to outputs.",
        "Supports RQ1 and RO1.",
    ],
    [
        "Habibullah et al. (2023)",
        "Non functional requirements for ML systems are difficult to define because they may apply to data, model, or the whole software system.",
        "The system needs measurable non functional requirements such as testability, maintainability, usability, and traceability.",
        "Supports the non functional requirements and the traceability matrix.",
    ],
    [
        "Riccio et al. (2020)",
        "Testing ML based systems is different from traditional software testing because system behaviour depends on code and data.",
        "The system needs tests for files, database tables, feedback storage, and application compilation, not only model metrics.",
        "Supports RQ3 and RO3.",
    ],
    [
        "Kreuzberger et al. (2023)",
        "MLOps connects ML development, deployment, operation, monitoring, and lifecycle management.",
        "The system needs documented model paths, database paths, dependencies, deployment command, and maintenance workflow.",
        "Supports RQ2 and RO2.",
    ],
    [
        "Studer et al. (2021)",
        "CRISP-ML(Q) argues that quality assurance should be part of the machine learning lifecycle.",
        "The system needs quality checks across data, model assets, software tests, deployment, and feedback handling.",
        "Supports testing, deployment, and maintenance planning.",
    ],
    [
        "Wu et al. (2022)",
        "Human in the loop machine learning can use human knowledge and feedback to support ML systems.",
        "The system should let users inspect and correct model outputs.",
        "Supports RQ4 and RO4.",
    ],
    [
        "Mosqueira-Rey et al. (2023)",
        "Human in the loop ML includes active learning, interactive ML, and machine teaching as ways to connect users and learning systems.",
        "The human feedback workflow should be treated as part of system design and maintenance.",
        "Supports the HCI and future maintenance loop.",
    ],
]


TRACE_ROWS = [
    ["FR1", "Accept a tourism review text input.", "Streamlit input component", "Manual UI check and compile test", "Review text is processed by the system."],
    ["FR2", "Generate complaint topic predictions.", "Prediction service component", "Model asset path check", "Predicted complaint topics are displayed."],
    ["FR3", "Apply a no complaint gate before complaint topic prediction.", "Gate component", "Deployment status and model file checks", "Non complaint reviews can be filtered before topic prediction."],
    ["FR4", "Store user correction feedback.", "Human feedback form and database write function", "Feedback insert and read test", "Correction record is stored in the database."],
    ["FR5", "Support future maintenance through feedback export.", "Feedback storage and export workflow", "Database table readiness check", "Feedback records can be reviewed for future repair."],
    ["NFR1", "Traceability", "Requirement traceability matrix", "Mapping check", "Each major requirement maps to design and test evidence."],
    ["NFR2", "Testability", "Software test script", "Automated software tests", "Key files, tables, and feedback flow are checked."],
    ["NFR3", "Maintainability", "Separated UI, prediction, database, and feedback components", "Static inspection and compile test", "Components can be changed with lower coupling."],
    ["NFR4", "Deployment reproducibility", "Documented app command, model path, database path, and dependencies", "Deployment checklist", "Another developer can launch the prototype locally."],
    ["NFR5", "Usability", "Streamlit dashboard and feedback controls", "User study and task feedback", "Users can inspect predictions and provide feedback."],
]


def set_font(run, size: int = 12, bold: bool = False, italic: bool = False) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def style_doc(doc: Document) -> None:
    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    styles["Normal"].font.size = Pt(12)
    for name in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[name].font.name = "Times New Roman"
        styles[name]._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        styles[name].font.bold = True
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1)


def para(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Inches(0.25)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    r = p.add_run(text)
    set_font(r)


def bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.5
    r = p.add_run(text)
    set_font(r)


def shade(cell, fill: str = "D9EAF7") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.line_spacing = 1.05
    r = p.add_run(str(text))
    set_font(r, 8, bold)


def add_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]]) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    r = p.add_run(caption)
    set_font(r, 10, True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.autofit = True
    for i, header in enumerate(headers):
        set_cell(table.rows[0].cells[i], header, True)
        shade(table.rows[0].cells[i])
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell(cells[i], value)
    doc.add_paragraph()


def add_title_page(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    r = p.add_run(TITLE)
    set_font(r, 16, True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Software Engineering P1 Research Report")
    set_font(r, 13, True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("Chapters 1 to 3: Introduction, Literature Review, and Methodology")
    set_font(r, 12)
    doc.add_page_break()


def add_abstract(doc: Document) -> None:
    doc.add_heading("Abstract", level=1)
    para(
        doc,
        "Machine learning and natural language processing prototypes are increasingly used in applied software systems. "
        "However, a working prediction model does not automatically make a system traceable, testable, deployable, usable, or maintainable. "
        "Recent software engineering literature shows that ML enabled systems create new challenges in requirements engineering, non functional requirements, software testing, deployment, lifecycle management, and human feedback. "
        "This P1 report proposes a traceable SDLC and human in the loop evaluation framework for an ML enabled tourism review intelligence system. "
        "The study treats the prediction model as one software component inside a larger system. "
        "The main focus is the software process around that component: requirements specification, architecture design, SQLite database storage, Streamlit interface design, feedback workflow, software testing, deployment evidence, and maintenance planning. "
        "The proposed framework maps stakeholder needs to functional requirements, non functional requirements, software modules, database tables, test cases, and expected outputs. "
        "It also includes a human review workflow that allows users to inspect, accept, correct, reject, or flag NLP generated complaint topic predictions. "
        "The study will be evaluated through a requirements traceability matrix, software test results, database readiness checks, deployment reproducibility checks, usability feedback, and maintainability analysis. "
        "The expected contribution is not a new AI model. "
        "The contribution is a software engineering framework that shows how an ML enabled research prototype can be transformed into a traceable, testable, deployable, and human reviewable software system.",
    )
    para(
        doc,
        "Keywords: software engineering; SDLC; ML enabled software system; requirements traceability; software testing; MLOps; human in the loop; usability evaluation",
    )
    doc.add_page_break()


def add_chapter_1(doc: Document) -> None:
    doc.add_heading("CHAPTER 1: INTRODUCTION", level=1)
    doc.add_heading("1.1 Research Background", level=2)
    para(
        doc,
        "Software systems increasingly include machine learning components. "
        "These components are used for classification, prediction, recommendation, text analysis, and decision support. "
        "Unlike traditional software, the behaviour of an ML enabled system is not controlled only by source code. "
        "It is also shaped by training data, model weights, thresholds, runtime environment, user input, and feedback loops. "
        "This difference creates new software engineering problems. "
        "A system can have a strong model but still be weak as software if it lacks clear requirements, traceability, testing, deployment evidence, user review workflow, and maintenance planning.",
    )
    para(
        doc,
        "Giray (2021) explains that engineering machine learning systems requires a software engineering perspective because model development alone does not cover the full set of system challenges. "
        "Serban et al. (2024) also show that software engineering practices for machine learning differ in adoption and effect, which means ML systems need systematic engineering practices rather than informal prototype development. "
        "This thesis follows that view. "
        "It studies an ML enabled tourism review intelligence system as a software engineering case system. "
        "The NLP prediction model is treated as one component. "
        "The research focus is the software lifecycle around the model.",
    )
    para(
        doc,
        "The case system supports tourism review monitoring. "
        "It accepts review text, generates complaint topic outputs, stores records in a SQLite database, displays results through a Streamlit interface, and allows users to inspect and correct prediction results. "
        "This system is suitable for a software engineering study because it contains a real user interface, a local database, prediction assets, software tests, deployment paths, and a human feedback workflow. "
        "These elements make it possible to study requirements, architecture, testing, deployment, and maintainability in a concrete way.",
    )

    doc.add_heading("1.2 Research Motivation", level=2)
    para(
        doc,
        "The motivation for this study comes from a practical software engineering problem. "
        "Many ML prototypes are built to show that a model can produce outputs. "
        "However, they often do not show how stakeholder needs are translated into requirements, how requirements are traced to software modules, how database tables support evidence storage, how test cases cover critical behaviour, how deployment can be reproduced, and how user corrections can be used for future maintenance. "
        "This makes the system difficult to assess as a software engineering product.",
    )
    para(
        doc,
        "This problem is also visible in recent literature. "
        "Habiba et al. (2024) report that requirements engineering for AI based systems is still immature and faces challenges in specification, validation, and stakeholder communication. "
        "Habibullah et al. (2023) show that non functional requirements for machine learning systems are difficult to define because they may apply to data, model behaviour, or the whole software system. "
        "Riccio et al. (2020) show that testing ML based systems is different from testing traditional systems because the behaviour depends on both code and data. "
        "Kreuzberger et al. (2023) and Studer et al. (2021) further show that deployment, lifecycle management, and quality assurance are important in ML systems. "
        "These studies justify a software engineering thesis that focuses on the process and system design around an ML component.",
    )

    doc.add_heading("1.3 Problem Statement", level=2)
    para(
        doc,
        "The main problem addressed by this research is that an ML enabled prototype may work as a prediction demo but still lack a traceable and maintainable software lifecycle. "
        "In the case system, the prediction component can produce tourism complaint topics, but the software engineering question is broader. "
        "The system must also show what requirements it satisfies, how its modules are organised, how the database stores records, how user feedback is collected, how tests verify key functions, how the system can be deployed, and how future changes can be managed.",
    )
    para(
        doc,
        "Four linked software engineering problems motivate this study. "
        "First, there is a requirements and traceability problem. "
        "AI based systems often have unclear requirements and weak validation methods (Habiba et al., 2024). "
        "ML systems also have non functional requirements that are difficult to define and measure (Habibullah et al., 2023). "
        "Second, there is an architecture and maintainability problem. "
        "ML systems require system level engineering beyond model construction (Giray, 2021; Serban et al., 2024). "
        "Third, there is a testing and deployment problem. "
        "ML based systems need different testing practices (Riccio et al., 2020), and deployment should be part of the ML lifecycle (Kreuzberger et al., 2023; Studer et al., 2021). "
        "Fourth, there is a human review problem. "
        "Human in the loop literature shows that human feedback can support ML systems and their future improvement (Mosqueira-Rey et al., 2023; Wu et al., 2022). "
        "The case system therefore needs a structured human feedback workflow rather than only a one way prediction interface.",
    )

    doc.add_heading("1.4 Research Aim", level=2)
    para(
        doc,
        "The aim of this study is to design, implement, and evaluate a traceable SDLC and human in the loop framework for an ML enabled tourism review intelligence system.",
    )

    doc.add_heading("1.5 Research Questions and Research Objectives", level=2)
    add_table(doc, "Table 1.1 Research questions and research objectives.", ["RQ", "Research Question", "RO", "Research Objective"], RQ_RO_ROWS)

    doc.add_heading("1.6 Scope of Study", level=2)
    para(
        doc,
        "The study covers requirements analysis, project planning, system architecture, implementation evidence, software testing, deployment readiness, maintenance planning, and human feedback workflow design. "
        "The system uses Streamlit as the user interface, SQLite as the local database, and an NLP prediction component as the internal prediction service. "
        "The study does not make an algorithm contribution and does not treat model performance as the main software engineering contribution. "
        "Model output is used only as the content that the software system manages, stores, tests, presents, and reviews.",
    )
    para(
        doc,
        "The study is limited to a research prototype setting. "
        "Enterprise scale cloud deployment, large scale concurrent users, full security auditing, production monitoring, and access control are outside the P1 scope. "
        "These items can be added in a later implementation stage if the project moves from prototype to production.",
    )

    doc.add_heading("1.7 Significance of Study", level=2)
    para(
        doc,
        "The study is significant for software engineering because it shows how an ML enabled prototype can be documented and evaluated as a software system. "
        "It provides a requirements traceability structure, a system architecture, database evidence, software testing evidence, deployment evidence, and maintenance planning. "
        "These outputs are aligned with the software development lifecycle rather than with model experimentation alone.",
    )
    para(
        doc,
        "The study is also significant for applied intelligent systems. "
        "Users who inspect tourism reviews need more than a model score. "
        "They need a system that explains what it is doing, stores its outputs, allows correction, and supports future improvement. "
        "The human feedback workflow therefore connects software usability with long term maintainability.",
    )

    doc.add_heading("1.8 Expected Contribution", level=2)
    bullet(doc, "A literature backed problem statement for engineering ML enabled review intelligence systems.")
    bullet(doc, "A traceable requirements specification linking stakeholder needs, FRs, NFRs, modules, database tables, tests, and outputs.")
    bullet(doc, "An SDLC based architecture for integrating NLP prediction, Streamlit interface, SQLite database, software testing, deployment evidence, and maintenance support.")
    bullet(doc, "A human in the loop feedback workflow for accepting, correcting, rejecting, and flagging model predictions.")
    bullet(doc, "A software engineering evaluation plan based on requirement coverage, test pass rate, database readiness, deployment reproducibility, usability, and maintainability.")


def add_chapter_2(doc: Document) -> None:
    doc.add_heading("CHAPTER 2: LITERATURE REVIEW", level=1)
    doc.add_heading("2.1 Software Engineering for Machine Learning Systems", level=2)
    para(
        doc,
        "Machine learning systems require a software engineering perspective because their behaviour is partly learned from data. "
        "Giray (2021) reviews the state of the art and challenges in engineering ML systems and shows that testing has received major attention, while design and organisational issues remain less mature. "
        "This means an ML enabled system should not be judged only through prediction results. "
        "It should also be judged through system design, requirements, testing, deployment, and maintenance evidence.",
    )
    para(
        doc,
        "Serban et al. (2024) examine software engineering practices for machine learning and show that practice adoption differs across teams and contexts. "
        "Their work supports the view that engineering practices need to be explicit and assessable. "
        "For this thesis, that means the case system should have documented requirements, architecture, test cases, deployment paths, and maintenance workflow. "
        "The software engineering contribution is therefore the lifecycle framework around the prediction component.",
    )

    doc.add_heading("2.2 Requirements Engineering for AI Based Systems", level=2)
    para(
        doc,
        "Requirements engineering is a core software engineering activity. "
        "For AI based systems, it becomes more difficult because the system behaviour may depend on data distribution, model uncertainty, explanation needs, stakeholder trust, and changing operational conditions. "
        "Habiba et al. (2024) report that requirements engineering for AI based systems is still immature and faces challenges in specification, validation, and communication. "
        "This directly supports the first problem in this study: an ML enabled review system needs a clear and traceable requirements structure.",
    )
    para(
        doc,
        "Habibullah et al. (2023) focus on non functional requirements for machine learning. "
        "They show that NFRs may be linked to data, model, or system level concerns. "
        "This is important because an NLP review intelligence system is not only required to predict labels. "
        "It must also be testable, maintainable, usable, traceable, and deployable. "
        "For this reason, the methodology in this thesis separates functional requirements from non functional requirements and maps both to implementation and test evidence.",
    )

    doc.add_heading("2.3 Testing ML Based Systems", level=2)
    para(
        doc,
        "Testing ML based systems is not the same as testing deterministic business logic. "
        "Riccio et al. (2020) explain that an ML based system is affected by both code and data. "
        "This creates a challenge for test design because expected outputs may not always be fixed in the same way as traditional software outputs. "
        "For the present study, this means model accuracy alone is not enough. "
        "The system must also be tested at the software level.",
    )
    para(
        doc,
        "The case system therefore needs tests that check whether key files exist, whether model and tokenizer assets are available, whether database tables are ready, whether feedback records can be inserted and read, and whether the Streamlit application can compile. "
        "These tests do not replace model evaluation. "
        "They answer a different question: whether the software system around the model is ready for demonstration, review, and maintenance.",
    )

    doc.add_heading("2.4 MLOps and Quality Assurance", level=2)
    para(
        doc,
        "Kreuzberger et al. (2023) describe MLOps as a set of practices and architecture concerns for ML development, deployment, operation, and lifecycle management. "
        "This literature is relevant because a research prototype still needs a clear path from local development to reproducible execution. "
        "The system should record model paths, database paths, dependency files, runtime commands, and update procedures.",
    )
    para(
        doc,
        "Studer et al. (2021) propose CRISP-ML(Q), which places quality assurance inside the ML lifecycle. "
        "The idea supports this thesis because quality must be checked across data, model assets, software modules, tests, and maintenance procedures. "
        "A system that cannot be reproduced or checked is weak from a software engineering perspective, even if the model appears to work during a demonstration.",
    )

    doc.add_heading("2.5 Human in the Loop and User Feedback", level=2)
    para(
        doc,
        "Human in the loop machine learning connects human judgement with machine prediction. "
        "Wu et al. (2022) review HITL for machine learning and explain that human knowledge can support ML systems from data processing to system use. "
        "Mosqueira-Rey et al. (2023) describe HITL-ML as a broad research area that includes interactive machine learning, active learning, and machine teaching. "
        "These studies support the human feedback part of this thesis.",
    )
    para(
        doc,
        "For the case system, human feedback is needed because NLP predictions can be uncertain or wrong. "
        "Users should be able to accept a prediction, correct it, reject it, or mark it as uncertain. "
        "The system should then store this feedback in a database so that the development team can review recurring issues later. "
        "This changes the system from a one way prediction dashboard into a reviewable and maintainable human in the loop system.",
    )

    doc.add_heading("2.6 Literature Synthesis and Research Gap", level=2)
    para(
        doc,
        "The reviewed literature shows a clear pattern. "
        "ML enabled systems need software engineering practices (Giray, 2021; Serban et al., 2024), clearer requirements engineering (Habiba et al., 2024), measurable non functional requirements (Habibullah et al., 2023), ML aware testing (Riccio et al., 2020), lifecycle and quality assurance support (Kreuzberger et al., 2023; Studer et al., 2021), and human feedback workflow (Mosqueira-Rey et al., 2023; Wu et al., 2022). "
        "However, many applied prototypes still present only the model and the interface. "
        "They do not provide a full traceable path from requirements to modules, database tables, test cases, deployment evidence, feedback records, and maintenance actions.",
    )
    para(
        doc,
        "This study addresses that gap through a software engineering framework for a tourism review intelligence system. "
        "The framework does not try to improve the NLP model itself. "
        "Instead, it asks whether the software around the model is properly specified, designed, tested, deployed, reviewed, and prepared for maintenance.",
    )
    add_table(doc, "Table 2.1 Literature evidence supporting the research problem.", ["Source", "Problem Found in Literature", "Problem Used in This Study", "Design Response"], EVIDENCE_ROWS)


def add_chapter_3(doc: Document) -> None:
    doc.add_heading("CHAPTER 3: METHODOLOGY", level=1)
    doc.add_heading("3.1 Research Design", level=2)
    para(
        doc,
        "This study uses a design science case study approach. "
        "The artefact is a traceable SDLC and human in the loop framework for an ML enabled tourism review intelligence system. "
        "The case system is used because it contains a realistic combination of user interface, database, model assets, prediction outputs, software tests, and user feedback workflow. "
        "The study evaluates whether the framework can make the system more traceable, testable, deployable, usable, and maintainable.",
    )
    para(
        doc,
        "The research is organised around the SDLC. "
        "The main stages are requirements analysis, planning, system design, implementation, software testing, deployment preparation, maintenance planning, and version iteration. "
        "Each stage produces an evidence item. "
        "For example, requirements analysis produces the requirements traceability matrix. "
        "System design produces the architecture and database plan. "
        "Testing produces test results. "
        "Deployment preparation produces a run command and dependency checklist. "
        "Maintenance planning produces a feedback export and review process.",
    )

    doc.add_heading("3.2 Case System", level=2)
    para(
        doc,
        "The case system is a tourism review intelligence prototype. "
        "It takes review text as input and produces structured outputs for service monitoring. "
        "The interface is built with Streamlit. "
        "The local database is SQLite. "
        "The database stores review records, prediction outputs, governance signals, model status evidence, and human feedback records. "
        "The prediction component is treated as an internal service. "
        "The software engineering study focuses on how this service is connected to the interface, database, testing workflow, and maintenance workflow.",
    )

    doc.add_heading("3.3 SDLC Framework", level=2)
    para(
        doc,
        "The proposed SDLC framework contains eight stages. "
        "Stage 1 is requirements analysis. "
        "It identifies stakeholders, functional requirements, non functional requirements, and evidence needs. "
        "Stage 2 is planning. "
        "It defines project scope, prototype boundary, and evaluation criteria. "
        "Stage 3 is system design. "
        "It defines the interface layer, prediction layer, service logic layer, database layer, testing layer, and maintenance layer. "
        "Stage 4 is implementation. "
        "It connects the Streamlit app, SQLite database, prediction component, and feedback workflow. "
        "Stage 5 is software testing. "
        "It checks file availability, database tables, feedback behaviour, and application compilation. "
        "Stage 6 is deployment preparation. "
        "It records runtime command, dependency file, model path, and database path. "
        "Stage 7 is maintenance planning. "
        "It defines how feedback records will be reviewed and exported. "
        "Stage 8 is version iteration. "
        "It defines how future requirements and defects can be handled.",
    )

    doc.add_heading("3.4 Requirements Analysis", level=2)
    para(
        doc,
        "The requirements are derived from four stakeholder groups: tourism managers, review analysts, developers, and maintainers. "
        "Tourism managers need quick and readable complaint topic signals. "
        "Review analysts need a way to inspect and correct predictions. "
        "Developers need stable modules, database tables, model paths, and test scripts. "
        "Maintainers need feedback records that can support later fixes and system improvement.",
    )
    bullet(doc, "FR1: The system shall accept tourism review text as input.")
    bullet(doc, "FR2: The system shall generate complaint topic predictions.")
    bullet(doc, "FR3: The system shall apply a no complaint gate before complaint topic prediction.")
    bullet(doc, "FR4: The system shall store user feedback on predictions.")
    bullet(doc, "FR5: The system shall support feedback review and export for future maintenance.")
    bullet(doc, "NFR1: The system shall support traceability from stakeholder needs to implementation and tests.")
    bullet(doc, "NFR2: The system shall be testable through repeatable software checks.")
    bullet(doc, "NFR3: The system shall be maintainable through separated UI, prediction, database, and feedback components.")
    bullet(doc, "NFR4: The system shall be reproducible in a local deployment setting.")
    bullet(doc, "NFR5: The system shall support user inspection and correction.")
    add_table(doc, "Table 3.1 Requirement traceability matrix.", ["ID", "Requirement", "Implementation Evidence", "Test Evidence", "Expected Output"], TRACE_ROWS)

    doc.add_heading("3.5 System Architecture", level=2)
    para(
        doc,
        "The system architecture contains six layers. "
        "The input layer accepts review text and user actions. "
        "The prediction layer calls the NLP prediction component. "
        "The service logic layer prepares structured outputs and management guidance. "
        "The database layer stores reviews, predictions, governance signals, deployment evidence, and human feedback. "
        "The interface layer displays predictions and feedback controls through Streamlit. "
        "The maintenance layer exports feedback and supports later review. "
        "This layered design reduces coupling because the prediction component is separated from the user interface and the database.",
    )

    doc.add_heading("3.6 Database Design", level=2)
    para(
        doc,
        "The system uses SQLite as the prototype database. "
        "SQLite is suitable for a research prototype because it is lightweight, portable, and easy to back up. "
        "The main database tables include review records, theme predictions, complaint state predictions, governance signals, deployment status evidence, and human feedback. "
        "The human feedback table is important for the HCI part of the system. "
        "It stores user action, corrected labels, reason, user role, and timestamp. "
        "These fields allow maintainers to review where users disagree with the model.",
    )

    doc.add_heading("3.7 Human in the Loop Workflow", level=2)
    para(
        doc,
        "The human in the loop workflow starts after the system displays a prediction. "
        "The user can accept the output, correct one or more labels, reject the output, or mark the output as uncertain. "
        "The system stores the feedback in the database. "
        "Later, a maintainer can export the records and use them to identify recurring model errors, unclear labels, or interface problems. "
        "This workflow supports software maintenance because it creates a record of user judgement rather than losing user corrections after the session ends.",
    )

    doc.add_heading("3.8 Software Testing Strategy", level=2)
    para(
        doc,
        "The software testing strategy follows the software engineering focus of the study. "
        "It does not try to prove that the NLP model is perfect. "
        "Instead, it checks whether the software system can find required assets, access required database tables, store and read feedback, and compile the Streamlit application. "
        "The expected test categories are file readiness tests, database readiness tests, feedback workflow tests, and application compilation tests. "
        "The test result will be reported as a pass or fail count and linked back to the requirements traceability matrix.",
    )

    doc.add_heading("3.9 Evaluation Strategy", level=2)
    para(
        doc,
        "The evaluation uses software engineering criteria. "
        "Requirement coverage is measured by the number and percentage of requirements mapped to design, database, test, and output evidence. "
        "Software test pass rate is measured by the number of passed tests divided by the total number of tests. "
        "Database readiness is evaluated by checking the existence of required tables and key fields. "
        "Deployment reproducibility is evaluated by checking whether another developer can run the documented Streamlit command with the specified database and model paths. "
        "Usability is evaluated through user task feedback and questionnaire results. "
        "Maintainability is evaluated through component separation, feedback export, and documented future update workflow.",
    )

    doc.add_heading("3.10 User Evaluation Plan", level=2)
    para(
        doc,
        "The user evaluation will use a small empirical HCI study. "
        "Participants will inspect several tourism review examples, compare their own judgement with the system output, and use the feedback controls. "
        "The study will record task completion, correction behaviour, perceived usefulness, trust, clarity, and review difficulty. "
        "The analysis will use descriptive statistics for Likert scale items and short thematic analysis for open comments. "
        "This evaluation is suitable for a P2 extension because the goal is to understand whether users can work with the system, not to claim large scale industrial deployment.",
    )

    doc.add_heading("3.11 Ethical and Data Handling Considerations", level=2)
    para(
        doc,
        "The study should avoid collecting unnecessary personal information. "
        "User feedback records should be anonymised when reported in the thesis. "
        "If screenshots or comments are used, they should not reveal participant identity. "
        "The database should be stored locally during the prototype stage. "
        "If the system is deployed online later, access control and data protection should be added before public use.",
    )

    doc.add_heading("3.12 Chapter Summary", level=2)
    para(
        doc,
        "This chapter described the research design, case system, SDLC framework, requirements analysis, system architecture, database design, human feedback workflow, software testing strategy, and evaluation plan. "
        "The method directly follows the literature gap identified in Chapter 2. "
        "The next stage of the research should implement the evaluation, collect user feedback, report software testing evidence, and refine the maintenance workflow.",
    )


def add_references(doc: Document) -> None:
    doc.add_page_break()
    doc.add_heading("References", level=1)
    for ref in REFERENCES:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.left_indent = Inches(0.5)
        p.paragraph_format.first_line_indent = Inches(-0.5)
        r = p.add_run(ref)
        set_font(r)


def add_appendices(doc: Document) -> None:
    doc.add_page_break()
    doc.add_heading("Appendix A: Supervisor Evidence Map", level=1)
    add_table(doc, "Table A1 Literature to problem evidence map.", ["Source", "Evidence", "Use in Thesis", "Relevant RQ"], EVIDENCE_ROWS)
    doc.add_heading("Appendix B: SDLC Deliverables", level=1)
    bullet(doc, "Requirements specification and traceability matrix.")
    bullet(doc, "System architecture diagram and database table description.")
    bullet(doc, "Software testing checklist and test result table.")
    bullet(doc, "Deployment checklist with app command, dependency file, model path, and database path.")
    bullet(doc, "Human feedback workflow and feedback data dictionary.")
    bullet(doc, "Maintenance plan for reviewing feedback and preparing future system updates.")


def build_doc() -> Path:
    doc = Document()
    style_doc(doc)
    add_title_page(doc)
    add_abstract(doc)
    add_chapter_1(doc)
    add_chapter_2(doc)
    add_chapter_3(doc)
    add_references(doc)
    add_appendices(doc)
    out = OUT / "SE_P1_FULL_ENGLISH_LITERATURE_SUPPORTED_FINAL.docx"
    doc.save(out)
    return out


def build_markdown() -> Path:
    md = OUT / "SE_P1_FULL_ENGLISH_LITERATURE_SUPPORTED_FINAL.md"
    lines = [
        f"# {TITLE}",
        "",
        "This folder contains the full English P1 report for the Software Engineering thesis direction.",
        "",
        "## Final RQ and RO",
    ]
    for row in RQ_RO_ROWS:
        lines.append(f"- {row[0]}: {row[1]}")
        lines.append(f"- {row[2]}: {row[3]}")
    lines += [
        "",
        "## Literature Evidence",
    ]
    for row in EVIDENCE_ROWS:
        lines.append(f"- {row[0]}: {row[1]} Use: {row[3]}")
    lines += [
        "",
        "## References",
    ]
    for ref in REFERENCES:
        lines.append(f"- {ref}")
    md.write_text("\n".join(lines), encoding="utf-8")
    return md


def build_manifest(docx_path: Path, md_path: Path) -> Path:
    manifest = {
        "title": TITLE,
        "scope": "Software Engineering P1, Chapters 1 to 3, literature backed problem statement, methodology, references, appendices.",
        "main_docx": str(docx_path),
        "supporting_md": str(md_path),
        "references_count": len(REFERENCES),
        "rq_ro_count": len(RQ_RO_ROWS),
        "note": "The AI model is positioned only as a prediction component. The thesis contribution is SDLC traceability, testing, deployment readiness, HCI feedback workflow, and maintainability.",
    }
    path = OUT / "SE_P1_FULL_ENGLISH_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def build_zip(paths: list[Path]) -> Path:
    zip_path = OUT / "SE_P1_FULL_ENGLISH_LITERATURE_SUPPORTED_FINAL_PACKAGE.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in paths:
            zf.write(path, arcname=path.name)
    return zip_path


def main() -> None:
    docx_path = build_doc()
    md_path = build_markdown()
    manifest_path = build_manifest(docx_path, md_path)
    zip_path = build_zip([docx_path, md_path, manifest_path])
    print(docx_path)
    print(md_path)
    print(manifest_path)
    print(zip_path)


if __name__ == "__main__":
    main()
