from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "软件工程"
OUT.mkdir(exist_ok=True)

TITLE = (
    "A Traceable SDLC Framework for Testing and Maintaining a "
    "Human in the Loop NLP Review Intelligence System"
)

SUBTITLE = "Final P1 Report for Software Engineering Direction: Chapters 1 to 3"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.bold = bold
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for paragraph in cell.paragraphs:
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.15
    cell.vertical_alignment = 1


def add_table(doc: Document, headers: list[str], rows: list[list[str]], caption: str) -> None:
    p = doc.add_paragraph()
    p.style = "Caption"
    p.add_run(caption).bold = True
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], h, bold=True)
        set_cell_shading(table.rows[0].cells[i], "D9EAF7")
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value)
    doc.add_paragraph()


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(item)


def add_numbered(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.add_run(item)


def add_para(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.first_line_indent = Inches(0.25)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def style_doc(doc: Document) -> None:
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    for style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        style = styles[style_name]
        style.font.name = "Times New Roman"
        style.font.bold = True
    styles["Heading 1"].font.size = Pt(14)
    styles["Heading 2"].font.size = Pt(13)
    styles["Heading 3"].font.size = Pt(12)
    styles["Caption"].font.name = "Times New Roman"
    styles["Caption"].font.size = Pt(10)
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1)


def add_title_page(doc: Document) -> None:
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(TITLE)
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(16)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(SUBTITLE)
    run.font.name = "Times New Roman"
    run.font.size = Pt(13)
    for _ in range(4):
        doc.add_paragraph()
    for line in [
        "Software Engineering Research Direction",
        "Case System: Malaysian Tourism Review Intelligence Prototype",
        "Prepared as a P1 research report covering Chapter 1 to Chapter 3",
        "Document status: Final P1 version for supervisor review",
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run(line)
    doc.add_page_break()


def create_markdown() -> str:
    return f"""# {TITLE}

{SUBTITLE}

## Abstract

Machine learning models are now used inside many software systems, but a working model is not the same as a maintainable software product. A model needs requirements, architecture, database support, testing, deployment steps, user feedback, and maintenance planning before it can be used safely in a real workflow. This study uses the Malaysian tourism review intelligence prototype as a case system. The artificial intelligence component is treated as an existing model service. The software engineering contribution is the design and evaluation of a traceable SDLC framework around that model. The proposed framework maps stakeholder needs to functional requirements, non functional requirements, modules, database tables, test cases, user feedback records, and maintenance outputs. The system includes a Streamlit interface, SQLite storage, a Round 11 deployment pipeline, software tests, and a human review feedback table. The study evaluates the system through requirement coverage, traceability, software test pass rate, database readiness, deployment reproducibility, user validation, and maintainability evidence. The expected contribution is a software engineering case study that shows how an NLP model can be transformed into a testable and maintainable human in the loop review intelligence system.

Keywords: software engineering, SDLC, machine learning systems, requirements traceability, software testing, MLOps, human in the loop

## Chapter 1: Introduction

### 1.1 Background

Artificial intelligence projects often begin with model training. This is useful, but it is not enough for a software engineering thesis. A deployed intelligent application also needs a clear software process. It needs requirements, design decisions, database structures, test cases, deployment steps, and maintenance plans. Without these parts, the model may achieve a good score but still be difficult to use, debug, review, or improve.

Machine learning systems are different from traditional software systems because part of the system behaviour is learned from data. This creates engineering problems that do not appear in ordinary rule based software. The input data may change. The model may behave differently on new data. The output may be probabilistic. The user may need to correct the prediction. The system also needs a way to store feedback and support later improvement.

The case system in this study is a multilingual tourism review intelligence prototype for Malaysian tourism reviews. The system predicts sentiment, complaint topics, and management signals from review text. It also stores results in a SQLite database and provides a Streamlit dashboard for human review. The prediction component is important, but it is treated as one component inside the software system. The thesis studies how this component is engineered into a software system through a traceable SDLC process.

### 1.2 Project Context

The case system is a multilingual tourism review intelligence prototype developed for this study. The system contains an NLP prediction component, a Streamlit dashboard, a SQLite database, a human review feedback workflow, and software testing scripts. This thesis studies the software process around the model. It focuses on how the system is specified, designed, implemented, tested, deployed, reviewed by users, and prepared for maintenance.

The current prototype contains several concrete engineering assets. It uses `app_upgrade.py` as the upgraded Streamlit application. It uses `data/db/reviews.db` as the local SQLite database. It stores tables for review records, model predictions, governance signals, Round 9 and Round 11 thesis evidence, and human feedback. It uses a Round 11 deployment pipeline with a no complaint gate and a multi label complaint topic model. It also includes a software test script, `software_testing/run_round11_demo_tests.py`, which checks key files, database tables, feedback insert and read behaviour, and application compilation.

### 1.3 Problem Statement

The main problem is not that the model needs another layer. The main software engineering problem is that an ML enabled NLP prototype can remain weak as a software artifact even when the model works. The system needs traceability from stakeholder needs to software modules, tests, database tables, and maintenance outputs. It also needs a clear lifecycle that supports testing and feedback.

Three software engineering problems motivate this study.

SP1. Requirements and traceability gap. Many ML enabled prototypes report model results, but they do not clearly map user needs to functional requirements, non functional requirements, system modules, database records, test cases, and outputs. This makes it hard to show that the software solves the stated stakeholder problem.

SP2. Architecture and maintainability gap. A model only prototype does not solve model versioning, database design, user feedback storage, deployment setup, and future maintenance. Without these parts, the system can become difficult to update after the model, data, or user needs change.

SP3. Testing and human review gap. ML enabled systems are harder to test than deterministic software because prediction outputs are probabilistic and can be wrong on new data. A usable system therefore needs both software testing and human review support. It must let users inspect, accept, correct, or question model outputs.

### 1.4 Research Aim

The aim of this study is to design, implement, and evaluate a traceable SDLC framework for a human in the loop NLP review intelligence system that integrates model inference, database storage, user review, software testing, deployment evidence, and maintenance planning.

### 1.5 Research Questions

RQ1. How can requirements for an ML enabled NLP review intelligence system be specified and traced to software modules, database tables, test cases, and user feedback outputs?

RQ2. How can an SDLC based architecture reduce maintainability and deployment risks when integrating NLP model inference, Streamlit user interface, SQLite storage, and human feedback workflows?

RQ3. How effective is the implemented system in terms of requirement coverage, software test pass rate, database readiness, deployment reproducibility, usability, and maintainability?

### 1.6 Research Objectives

RO1. To develop a traceable requirements specification that maps stakeholder needs to functional requirements, non functional requirements, software modules, database tables, test cases, and expected outputs.

RO2. To design and implement an SDLC based architecture for integrating NLP inference, database storage, user interface, human feedback, model version evidence, and feedback export.

RO3. To evaluate the implemented system through requirement traceability, software tests, database checks, deployment readiness checks, user validation, and maintainability analysis.

### 1.7 Scope of Study

The study covers the software engineering lifecycle of the Malaysian tourism review intelligence prototype. It covers requirements analysis, planning, architecture design, implementation, database design, testing, deployment preparation, user feedback handling, and maintenance planning. It uses the existing NLP model as a system component. It does not retrain the model as its main contribution.

The system is evaluated as a research prototype. The study does not claim enterprise deployment. Authentication, cloud scaling, role based access control, production monitoring, and full security hardening are outside the current scope. They are treated as future work.

### 1.8 Significance of Study

The study is significant for software engineering because it shows how an ML enabled NLP prototype can be made more testable, traceable, and maintainable. It also gives a concrete example of how SDLC activities can be adapted for a system with a learned model inside it. The work is useful for students and developers who need to turn a research model into a working software artifact.

The study is also useful for tourism review management. Managers do not only need prediction scores. They need a system that can store reviews, present outputs clearly, allow corrections, and keep evidence for later improvement. The software engineering design therefore supports practical use, not only model evaluation.

### 1.9 Thesis Structure

Chapter 1 introduces the problem, aim, research questions, objectives, scope, and significance. Chapter 2 reviews literature on software engineering for machine learning, requirements engineering, ML testing, MLOps, and human in the loop NLP. Chapter 3 presents the methodology, including SDLC phases, requirement tracing, architecture design, implementation evidence, testing strategy, user validation, and maintainability analysis.

### 1.10 Research Contribution

This study makes three software engineering contributions. First, it defines a traceable requirements model for an ML enabled NLP review system. The model links stakeholder needs to requirements, modules, database tables, tests, and outputs. Second, it provides an SDLC based architecture for integrating a trained NLP model into a review intelligence dashboard with database storage and human feedback. Third, it evaluates the prototype through software engineering evidence, including requirement coverage, test pass rate, database readiness, deployment reproducibility, user validation, and maintainability.

The contribution is not a new NLP model. The model is reused as a software component. The research value comes from the engineering process that turns the model into a reviewable, testable, and maintainable software system.

### 1.11 Delimitations and Assumptions

This study assumes that the NLP model already exists and can be loaded by the software. It also assumes that SQLite is suitable for a research prototype. The study does not evaluate large scale concurrent access, cloud cost, network security, or enterprise access control. These issues are important for production deployment, but they are outside the current P1 scope.

The study also does not claim that human feedback has already improved model accuracy. The human feedback module stores corrections and prepares retraining candidates. A model improvement claim would require enough corrected records, retraining, and a new statistical evaluation. This boundary is important because it keeps the thesis honest and prevents overclaiming.

## Chapter 2: Literature Review

### 2.1 Software Engineering for Machine Learning Systems

Software engineering for ML systems is now a recognised research topic. Amershi et al. (2019) show that machine learning development differs from normal software development because the process includes data management, model training, evaluation, deployment, and monitoring. Sculley et al. (2015) also show that ML systems can create hidden technical debt through data dependencies, configuration issues, feedback loops, and undeclared consumers. These studies support the position that model training alone is not a complete software engineering process.

Giray (2021) reviews software engineering challenges for ML systems and reports that testing receives strong attention, while organizational issues and design are less mature. Serban et al. (2024) also show that software engineering practices for ML differ in adoption and effect across teams. This matters for the present study because the case system already has a model. The remaining research value is in making the surrounding system traceable, testable, usable, and maintainable.

### 2.2 Requirements Engineering for AI and ML Systems

Requirements engineering is harder for AI systems because users and developers may not know how to specify the expected behaviour of a learned model. Habiba et al. (2024) report that requirements engineering for AI based systems still faces challenges in requirements specification, explainability, and the gap between ML engineers and end users. Habibullah et al. (2023) show that non functional requirements for ML systems may apply to the model, the data, or the whole system. This is important because a tourism review intelligence system needs more than prediction accuracy. It also needs usability, traceability, reliability, maintainability, and reviewability.

This study responds to that problem by making requirements traceable. Each stakeholder need is linked to a requirement, module, database table, test case, and output. This makes the system easier to inspect and defend as a software engineering artifact.

### 2.3 ML Technical Debt and Maintainability

ML systems can accumulate technical debt when model dependencies, data dependencies, and pipeline steps are not documented. Sculley et al. (2015) describe this problem clearly. A system may work at one time, but later changes in data, labels, models, or user needs can make it difficult to maintain. For this reason, the software engineering thesis must not stop at showing that the model runs. It must also show how the model version, database records, feedback records, and future retraining candidates are preserved.

Maintainability is therefore treated as a main evaluation concern. The case system records model paths, database tables, test scripts, user feedback, and export commands. These parts make future iteration possible without rewriting the whole system.

### 2.4 Testing Machine Learning Based Systems

Testing ML based systems is harder than testing traditional software because the exact output cannot always be fixed in advance. Riccio et al. (2020) explain that testing ML based systems requires attention to the functional behaviour of systems that include learned components. The test oracle problem is important here. A normal software test can assert one exact output. An ML system often needs tests for file availability, model loading, data schema, database operations, threshold behaviour, and end to end workflow.

The case system therefore uses software tests that check more than model accuracy. The Round 11 software test suite checks model files, tokenizer files, database availability, key tables, human feedback insert and read behaviour, and application compilation. This provides software engineering evidence that the prototype is not only a notebook experiment.

### 2.5 MLOps and Deployment Readiness

MLOps connects machine learning development with software operations. Kreuzberger et al. (2023) describe MLOps as a discipline that supports ML system development, deployment, operation, and lifecycle management. Studer et al. (2021) propose CRISP-ML(Q), a process model that adds quality assurance to the machine learning lifecycle. These works show that ML systems need process control, not only model training.

The present study applies this idea at prototype scale. It does not build a full cloud MLOps platform. Instead, it documents model paths, database paths, dependency files, run commands, deployment checks, and maintenance outputs. This is suitable for a research level software engineering thesis because it turns the prototype into a reproducible system.

### 2.6 Human in the Loop NLP and User Feedback

Human in the loop NLP systems let users provide feedback that can improve model use or future model training. Wang et al. (2021) review HITL NLP work and show that human feedback can appear in data labeling, model training, evaluation, deployment, and system interaction. This is relevant because tourism complaint predictions are not always clear. A review can contain praise and complaint in the same sentence. A human reviewer needs a way to correct the system.

The case system includes a human feedback table and a feedback form in the Streamlit interface. The feedback form lets users accept, correct, reject, or mark a prediction as uncertain. The system stores corrected labels and correction reasons. This makes the software more reviewable and prepares data for future human in the loop learning.

### 2.7 Literature Synthesis and Research Gap

The reviewed literature shows that ML software engineering has several open problems. Requirements for ML systems are harder to define than requirements for ordinary software. Non functional requirements need to be considered across the model, data, and whole system. ML testing needs more than accuracy. MLOps requires lifecycle control. Human feedback needs to be stored in a form that supports future maintenance.

The gap addressed by this thesis is therefore specific. Existing studies explain the general challenges of engineering ML systems, but many student level prototypes still lack complete lifecycle evidence. This study fills a practical case gap by applying a traceable SDLC framework to a real NLP review intelligence system. The framework connects requirements, modules, database tables, tests, deployment evidence, user feedback, and maintenance outputs in one case system.

### 2.8 Critical Review of Problem Statements in Related Work

The reviewed studies follow a similar research logic. They do not begin by adding another model. They begin by identifying an engineering weakness. Amershi et al. (2019) start from the observation that software engineering for ML has a different lifecycle from ordinary software. Sculley et al. (2015) start from the risk that ML systems accumulate hidden technical debt. Riccio et al. (2020) start from the difficulty of testing learned behaviour. Habibullah et al. (2023) start from the difficulty of defining and measuring non functional requirements for ML systems. Kreuzberger et al. (2023) start from the need to operationalize ML systems across development, deployment, and operation.

This pattern guides the problem definition of the present study. The problem is not expressed as "the model score is too low". The problem is expressed as "the ML enabled prototype lacks a traceable software lifecycle". This framing keeps the work inside software engineering. It also gives a clear path from problem to method. The method is not another transformer layer. The method is a traceable SDLC framework with requirements, architecture, database, tests, user feedback, deployment evidence, and maintenance planning.

### 2.9 Software Engineering Position of This Study

A software engineering study should evaluate the engineered system, not only the prediction component. It should ask whether the system is specified clearly, designed coherently, tested properly, deployable in a controlled environment, and maintainable after user feedback is collected. These concerns require system level evidence.

This study therefore asks whether the prediction component can be integrated into a software system that is traceable, testable, usable, deployable, and maintainable. This position changes the evidence. The evidence becomes requirement coverage, architecture completeness, database design, test reports, deployment instructions, human feedback workflow, and maintenance outputs.

### 2.10 Conceptual Framework

The conceptual framework has five linked layers. The first layer is the stakeholder and requirements layer. It defines what users and maintainers need from the system. The second layer is the SDLC process layer. It covers requirements, planning, design, implementation, testing, deployment, maintenance, and iteration. The third layer is the system architecture layer. It connects the Streamlit interface, NLP inference, SQLite database, feedback table, and export scripts. The fourth layer is the quality assurance layer. It checks traceability, testability, usability, deployment readiness, and maintainability. The fifth layer is the maintenance layer. It uses human feedback and versioned evidence to support future repair and retraining.

The framework is designed to make the project auditable. A reviewer should be able to trace one stakeholder need to a requirement, then to a module, then to a database table, then to a test case, and finally to an output. This is the main software engineering logic of the thesis.

## Chapter 3: Methodology

### 3.1 Research Design

This study uses a design science and case study approach. The artifact is a traceable SDLC framework and its implementation in the Malaysian tourism review intelligence prototype. The case system is suitable because it already contains a working NLP model, a Streamlit interface, a SQLite database, software tests, deployment evidence, and human feedback support.

The study does not evaluate success by model F1 alone. It evaluates whether the software system is specified, designed, implemented, tested, deployed, and prepared for maintenance in a traceable way.

### 3.2 SDLC Phases Used in This Study

The methodology follows eight SDLC phases: requirements analysis, project planning, system design, implementation, software testing, deployment preparation, maintenance planning, and iteration. These phases are adapted for an ML enabled system. The model is treated as a component that must be integrated and tested inside a larger software workflow.

### 3.3 Case System and Assets

The case system is the Malaysian tourism review intelligence prototype. It uses the upgraded Streamlit application `app_upgrade.py`. It stores data in `data/db/reviews.db`. It uses the Round 11 deployment model folders for the no complaint gate and the multi label complaint topic model. It also uses the human feedback table for review corrections.

The database currently contains review records, prediction records, governance signals, Round 9 model evidence, Round 10 external audit evidence, Round 11 deployment evidence, user study summaries, and human feedback structure. These assets allow the study to evaluate traceability and maintainability.

### 3.4 Requirements Analysis

Requirements are derived from three stakeholder groups. Tourism managers need clear complaint signals and action summaries. Reviewers and annotators need a way to inspect and correct predictions. Developers and maintainers need stable model paths, database tables, test scripts, and export tools.

The requirements are divided into functional requirements and non functional requirements. Functional requirements describe what the system must do. Non functional requirements describe qualities such as usability, maintainability, traceability, testability, and reproducibility.

### 3.5 Requirement Traceability Method

Each requirement is mapped to four types of evidence: module evidence, database evidence, test evidence, and output evidence. This mapping is the central software engineering mechanism in the thesis. It shows that the project is not only a working demo. It also shows that each part of the demo is linked to a requirement and a verification method.

### 3.6 System Architecture Design

The system architecture has six layers. The input layer accepts review text. The NLP layer applies the deployed model pipeline. The service layer converts model outputs into structured records. The database layer stores review records, prediction records, and feedback records. The interface layer presents the Streamlit dashboard. The maintenance layer exports human feedback for later review and retraining.

This architecture separates model inference from user interface, database storage, testing, and maintenance. The separation makes the system easier to test and update.

### 3.7 Database Design

The SQLite database is used as the default storage layer. It supports local reproducibility and is suitable for a research prototype. Key tables include `raw_reviews`, `theme_predictions`, `complaint_state_predictions`, `governance_signals`, `thesis_round9_model_summary`, `thesis_round10_new_audit_like_gold`, `thesis_round11_deployment_status`, and `human_feedback`.

The `human_feedback` table is important for the software engineering contribution. It stores the review text, model version, predicted labels, corrected labels, user decision, correction reason, reviewer role, and timestamp. This table closes the loop between prediction and human review.

### 3.8 Implementation Method

The implementation uses Python and Streamlit for the interface. SQLite stores local data. PyTorch and transformer model files provide model inference. The project also includes scripts for software testing and feedback export. The implementation keeps the AI model as a component. The software engineering work connects that component to a usable workflow.

### 3.9 Software Testing Strategy

The testing strategy covers file checks, database checks, feedback workflow checks, and compilation checks. The current Round 11 demo software test script contains 19 checks. It verifies application file availability, model file availability, tokenizer availability, SQLite availability, required database tables, human feedback insert and read flow, and Python compilation of `app_upgrade.py`.

This testing strategy is chosen because it matches the risks of an ML enabled prototype. A normal unit test cannot fully prove model correctness. However, it can verify that the deployed system has the required files, database structure, feedback workflow, and application entry point.

### 3.10 User Validation Method

The user validation method checks whether users can understand and review model outputs. Participants inspect model predictions, judge whether the output is useful, and record corrections when needed. The validation does not claim that users improve the model immediately. It evaluates whether the human review workflow is usable and whether the feedback data can support future maintenance.

### 3.11 Deployment Readiness Method

Deployment readiness is evaluated through documented run commands, dependency files, model paths, database paths, and software test results. The key run command is `streamlit run app_upgrade.py`. The prototype remains a local research deployment. Cloud deployment and production hardening are future work.

### 3.12 Maintainability Analysis

Maintainability is evaluated through model version records, database traceability, feedback storage, export scripts, and documented future retraining steps. The system should allow a maintainer to answer five questions: which model is deployed, which database is used, which tests passed, which feedback was collected, and how feedback can be exported for future improvement.

### 3.13 Validity Considerations

Construct validity is addressed by using software engineering criteria rather than model accuracy alone. Internal validity is addressed by linking each requirement to implementation and test evidence. External validity is limited because the system is a research prototype, not a production system. Reliability is improved by preserving model paths, database files, test scripts, and generated evidence.

### 3.14 Expected Deliverables

The expected deliverables are a final P1 report, requirements specification, requirement traceability matrix, system architecture description, database table summary, software test plan, deployment checklist, user validation plan, and maintenance plan. Together, these deliverables show that the work is a software engineering thesis, not only an AI model experiment.

### 3.15 Detailed SDLC Procedure

The first phase is requirements analysis. In this phase, the study identifies stakeholders, user tasks, functional requirements, non functional requirements, quality attributes, and expected outputs. The second phase is project planning. In this phase, the study fixes the system boundary and decides which assets belong to the software engineering study. The AI model is included as a deployed component, while model training is not treated as the main research contribution.

The third phase is system design. In this phase, the study designs the architecture layers, database tables, feedback workflow, and model integration points. The fourth phase is implementation. In this phase, the system connects `app_upgrade.py`, the SQLite database, model folders, software test scripts, and feedback export tools. The fifth phase is software testing. In this phase, the study verifies file availability, model assets, database tables, feedback insert and read behaviour, and application compilation.

The sixth phase is deployment preparation. In this phase, the study records the run command, model path, database path, dependency files, and launch checks. The seventh phase is maintenance planning. In this phase, the study defines how feedback records are exported and how future retraining candidates are prepared. The eighth phase is iteration. In this phase, the study records how system evidence can be updated when models, data, or user needs change.

### 3.16 Software Engineering Evaluation Criteria

The evaluation uses six criteria. The first criterion is requirement coverage. A requirement is covered when it is linked to a module, database table, test case, and output. The second criterion is test pass rate. A software check is passed when the expected file, table, workflow, or compilation result is present. The third criterion is database readiness. The database is ready when key tables exist and contain expected evidence records. The fourth criterion is deployment reproducibility. The system is reproducible when another user can start the app with documented commands and locate the correct model and database paths.

The fifth criterion is usability. Usability is evaluated through user validation records and feedback on prediction clarity, topic usefulness, correction ease, willingness to use, and form clarity. The sixth criterion is maintainability. Maintainability is evaluated by checking whether the model version, database tables, human feedback, export scripts, and future retraining route are documented.

### 3.17 Requirement Coverage Rule

This thesis uses a strict coverage rule. A requirement is not considered fully supported by writing alone. It must have implementation evidence and verification evidence. For example, the requirement to store human feedback is supported by the feedback form in `app_upgrade.py`, the `human_feedback` table in SQLite, the insert and read helper functions in `review_store.py`, and the software test for the feedback insert and read flow.

This rule prevents the thesis from becoming a general essay about SDLC. It forces each claim to connect to a real part of the system.

### 3.18 Testing Levels

The testing plan has four levels. The first level is asset testing. It checks that required files, model weights, tokenizer files, and database files exist. The second level is database testing. It checks that key tables exist and can be queried. The third level is workflow testing. It checks that the human feedback insert and read flow works. The fourth level is application testing. It compiles the Streamlit app and confirms that the app can be launched.

The study does not claim that these tests prove all possible behaviours. Instead, it claims that they provide software engineering evidence for a research prototype. This is a realistic and defensible claim for a master's P1.

### 3.19 User Validation Procedure

The user validation procedure asks participants to inspect model outputs and judge whether the system helps review complaint topics. Participants may accept a prediction, correct labels, reject the prediction, or mark it as uncertain. The system stores these actions as feedback records. The validation focuses on whether the workflow is clear and useful. It does not claim that the model becomes better immediately.

The main user validation indicators are prediction clarity, topic usefulness, correction ease, willingness to use, and form clarity. These indicators are suitable because the system is a decision support prototype, not a fully automated production system.

### 3.20 Maintenance and Iteration Procedure

The maintenance procedure starts when users submit feedback. The system stores the feedback in SQLite. The export script then converts feedback records into retraining candidate rows. A future maintainer can review these rows, adjudicate corrected labels, add them to a training set, retrain the model, and run statistical evaluation. This creates a human in the loop maintenance path.

The current P1 does not complete the full retraining loop. It prepares the engineering structure for the loop. This is enough for the software engineering contribution because the thesis studies lifecycle readiness and maintainability.

### 3.21 Methodological Fit With Software Engineering

The methodology fits software engineering because it studies the process and quality of building a software system. The model is not ignored, but it is not the main object of research. The main object is the engineered system around the model. The study produces requirements, design, implementation evidence, test evidence, deployment evidence, user validation evidence, and maintenance evidence. These outputs match the software engineering discipline more closely than model accuracy alone.

## References

""" + "\n\n".join(REFERENCES) + """
"""


TRACE_ROWS = [
    ["FR1", "Input and analyse tourism review text", "Review Intelligence Lab in app_upgrade.py", "raw_reviews; theme_predictions", "Software app compile; manual demo run", "User can enter a review and see model output"],
    ["FR2", "Provide complaint topic prediction", "Round 11 topic pipeline", "theme_predictions; thesis_round11_deployment_status", "Model file checks", "Predicted complaint topics and scores"],
    ["FR3", "Separate no complaint from complaint cases", "Round 11 no complaint gate", "thesis_round11_deployment_status", "Gate model file checks", "Complaint probability and gate decision"],
    ["FR4", "Store human correction feedback", "Human Review Feedback form; review_store.py", "human_feedback", "Human feedback insert/read/delete test", "Accepted or corrected feedback record"],
    ["FR5", "Export feedback for maintenance", "scripts/export_human_feedback_candidates.py", "human_feedback", "Export script compile and run check", "Retraining candidate CSV"],
    ["NFR1", "Traceability", "Requirement-to-module mapping", "All evidence tables", "Traceability matrix review", "Requirement coverage evidence"],
    ["NFR2", "Testability", "software_testing/run_round11_demo_tests.py", "Required database tables", "19 software checks", "Software test report"],
    ["NFR3", "Maintainability", "Versioned model folders and status files", "thesis_round11_deployment_status", "Model path and database checks", "Maintainer can locate current model and database"],
    ["NFR4", "Usability", "Streamlit interface and HCI form", "human_feedback; user validation summaries", "User validation task records", "Users can review and correct predictions"],
    ["NFR5", "Deployment readiness", "Run commands and dependency files", "reviews.db", "Launch and compile checks", "Prototype can be started locally"],
]


LIT_ROWS = [
    ["Amershi et al. (2019)", "ML development includes data, training, evaluation, deployment, and monitoring.", "A model score is not enough for software engineering evidence.", "Use SDLC phases around the NLP model."],
    ["Sculley et al. (2015)", "ML systems create hidden technical debt through data and configuration dependencies.", "The system needs versioning, traceability, and maintenance records.", "Record model paths, database tables, tests, and feedback exports."],
    ["Giray (2021)", "Testing is widely studied, while design and organizational issues remain less mature.", "A case system should show architecture and lifecycle design, not only tests.", "Define layers, modules, and maintainability evidence."],
    ["Habiba et al. (2024)", "RE for AI has challenges in specification, explainability, and end user gap.", "Stakeholder needs must be traced to concrete system functions.", "Build requirements and traceability matrix."],
    ["Habibullah et al. (2023)", "NFRs for ML differ from traditional systems and may cover model, data, or whole system.", "The thesis must evaluate system level qualities, not model score only.", "Use usability, maintainability, testability, reproducibility, and traceability."],
    ["Riccio et al. (2020)", "Testing ML based systems is difficult because learned behaviour is hard to verify.", "The prototype needs file, database, workflow, and integration checks.", "Use Round 11 software test suite and database checks."],
    ["Kreuzberger et al. (2023)", "MLOps covers development, deployment, operation, and lifecycle management.", "The project needs deployment and maintenance evidence.", "Document run commands, model paths, database path, and feedback export."],
    ["Wang et al. (2021)", "HITL NLP uses feedback across data labeling, evaluation, deployment, and learning.", "A human review loop is needed for imperfect complaint topic predictions.", "Store accept/correct/reject/not sure decisions in SQLite."],
]


REFERENCES = [
    "Amershi, S., Begel, A., Bird, C., DeLine, R., Gall, H., Kamar, E., Nagappan, N., Nushi, B., & Zimmermann, T. (2019). Software engineering for machine learning: A case study. 2019 IEEE/ACM 41st International Conference on Software Engineering: Software Engineering in Practice (ICSE-SEIP), 291-300. https://doi.org/10.1109/ICSE-SEIP.2019.00042",
    "Giray, G. (2021). A software engineering perspective on engineering machine learning systems: State of the art and challenges. Journal of Systems and Software, 180, 111031. https://doi.org/10.1016/j.jss.2021.111031",
    "Habiba, U., Haug, M., Bogner, J., & Wagner, S. (2024). How mature is requirements engineering for AI-based systems? A systematic mapping study on practices, challenges, and future research directions. Requirements Engineering, 29, 567-600. https://doi.org/10.1007/s00766-024-00432-3",
    "Habibullah, K. M., Gay, G., & Horkoff, J. (2023). Non-functional requirements for machine learning: Understanding current use and challenges among practitioners. Requirements Engineering, 28, 283-316. https://doi.org/10.1007/s00766-022-00395-3",
    "Kreuzberger, D., Kuehl, N., & Hirschl, S. (2023). Machine learning operations (MLOps): Overview, definition, and architecture. IEEE Access, 11, 31866-31879. https://doi.org/10.1109/ACCESS.2023.3262138",
    "Riccio, V., Jahangirova, G., Stocco, A., Humbatova, N., Weiss, M., & Tonella, P. (2020). Testing machine learning based systems: A systematic mapping. Empirical Software Engineering, 25, 5193-5254. https://doi.org/10.1007/s10664-020-09881-0",
    "Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J. F., & Dennison, D. (2015). Hidden technical debt in machine learning systems. Advances in Neural Information Processing Systems, 28.",
    "Serban, A., van der Blom, K., Hoos, H., & Visser, J. (2024). Software engineering practices for machine learning: Adoption, effects, and team assessment. Journal of Systems and Software, 209, 111907. https://doi.org/10.1016/j.jss.2023.111907",
    "Studer, S., Bui, T. B., Drescher, C., Hanuschkin, A., Winkler, L., Peters, S., & Mueller, K. R. (2021). Towards CRISP-ML(Q): A machine learning process model with quality assurance methodology. Machine Learning and Knowledge Extraction, 3(2), 392-413. https://doi.org/10.3390/make3020020",
    "Wang, Z. J., Choi, D., Xu, S., & Yang, D. (2021). Putting humans in the natural language processing loop: A survey. Proceedings of the First Workshop on Bridging Human-Computer Interaction and Natural Language Processing, 47-52. Association for Computational Linguistics. https://aclanthology.org/2021.hcinlp-1.8/",
]


def build_docx(markdown_text: str) -> Path:
    doc = Document()
    style_doc(doc)
    add_title_page(doc)
    doc.add_heading("Abstract", level=1)
    abstract = markdown_text.split("## Abstract\n\n", 1)[1].split("\n\nKeywords:", 1)[0].strip()
    add_para(doc, abstract)
    p = doc.add_paragraph()
    p.add_run("Keywords: ").bold = True
    p.add_run("software engineering, SDLC, machine learning systems, requirements traceability, software testing, MLOps, human in the loop")
    doc.add_page_break()
    doc.add_heading("Table of Contents", level=1)
    for line in [
        "Chapter 1: Introduction",
        "Chapter 2: Literature Review",
        "Chapter 3: Methodology",
        "References",
        "Appendix A: Literature Problem Gap Table",
        "Appendix B: Requirement Traceability Matrix",
    ]:
        doc.add_paragraph(line)
    doc.add_page_break()

    lines = markdown_text.splitlines()
    skip = True
    for line in lines:
        if line.startswith("## Chapter 1"):
            skip = False
        if skip:
            continue
        if line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
        elif line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
        elif line.strip():
            add_para(doc, line.strip())

    doc.add_page_break()
    doc.add_heading("Appendix A: Literature Problem Gap Table", level=1)
    add_table(
        doc,
        ["Study", "Software Engineering Problem", "Gap for This Case", "How This Thesis Uses It"],
        LIT_ROWS,
        "Table A1. Literature problem gap table.",
    )

    doc.add_page_break()
    doc.add_heading("Appendix B: Requirement Traceability Matrix", level=1)
    add_table(
        doc,
        ["ID", "Requirement", "Implementation Evidence", "Database Evidence", "Test Evidence", "Output Evidence"],
        TRACE_ROWS,
        "Table B1. Requirement traceability matrix.",
    )

    path = OUT / "SE_P1_FINAL_Traceable_SDLC_HITL_NLP_System_Ch1_to_Ch3_v4.docx"
    doc.save(path)
    return path


def build_tables() -> tuple[Path, Path, Path]:
    lit_csv = OUT / "SE_LITERATURE_PROBLEM_GAP_TABLE_v4.csv"
    trace_csv = OUT / "SE_REQUIREMENT_TRACEABILITY_MATRIX_v4.csv"
    mapping_csv = OUT / "SE_SP_RQ_RO_MAPPING_v4.csv"
    with lit_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Study", "Software Engineering Problem", "Gap for This Case", "How This Thesis Uses It"])
        w.writerows(LIT_ROWS)
    with trace_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Requirement", "Implementation Evidence", "Database Evidence", "Test Evidence", "Output Evidence"])
        w.writerows(TRACE_ROWS)
    mapping_rows = [
        ["SP1 Requirements and traceability gap", "RQ1", "RO1", "Requirements analysis and traceability matrix", "Requirements specification and traceability matrix"],
        ["SP2 Architecture and maintainability gap", "RQ2", "RO2", "SDLC architecture design and implementation", "Layered architecture, database design, deployment evidence"],
        ["SP3 Testing and human review gap", "RQ3", "RO3", "Software testing, database checks, user validation, maintainability analysis", "Test report, user validation summary, maintenance plan"],
    ]
    with mapping_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Problem Statement", "Research Question", "Research Objective", "Method", "Output"])
        w.writerows(mapping_rows)
    return lit_csv, trace_csv, mapping_csv


def build_excel(lit_csv: Path, trace_csv: Path, mapping_csv: Path) -> Path:
    wb = Workbook()
    for ws in wb.worksheets:
        wb.remove(ws)
    for name, path in [
        ("Literature Gap", lit_csv),
        ("Traceability Matrix", trace_csv),
        ("SP RQ RO Mapping", mapping_csv),
    ]:
        ws = wb.create_sheet(name)
        with path.open("r", encoding="utf-8-sig") as f:
            for row in csv.reader(f):
                ws.append(row)
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E79")
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for col in range(1, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(col)].width = 28
        ws.freeze_panes = "A2"
    path = OUT / "SE_P1_FINAL_SUPPORTING_TABLES_v4.xlsx"
    wb.save(path)
    return path


def main() -> None:
    md = create_markdown()
    md_path = OUT / "SE_P1_FINAL_Traceable_SDLC_HITL_NLP_System_Ch1_to_Ch3_v4.md"
    md_path.write_text(md, encoding="utf-8")
    docx_path = build_docx(md)
    lit_csv, trace_csv, mapping_csv = build_tables()
    xlsx_path = build_excel(lit_csv, trace_csv, mapping_csv)
    manifest = {
        "title": TITLE,
        "status": "final P1 chapters 1 to 3 for software engineering direction",
        "files": [
            str(docx_path),
            str(md_path),
            str(lit_csv),
            str(trace_csv),
            str(mapping_csv),
            str(xlsx_path),
        ],
        "note": "This package does not modify the AI thesis P1 document.",
    }
    manifest_path = OUT / "SE_P1_FINAL_v4_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    zip_path = OUT / "SE_P1_FINAL_Traceable_SDLC_HITL_NLP_System_v4_package.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for file_path in [docx_path, md_path, lit_csv, trace_csv, mapping_csv, xlsx_path, manifest_path]:
            z.write(file_path, arcname=file_path.name)
    print(json.dumps(manifest | {"zip": str(zip_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
