from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "thesis_drafts" / "YANG_JIONG_P2_final_separate_report_2026-05-17.docx"
ARCH_IMG = ROOT / "docs" / "software_engineering_materials" / "figures" / "round11_deployment_architecture.png"
HOME_IMG = ROOT / "docs" / "software_engineering_materials" / "screenshots" / "home_round11_status.png"
LAB_IMG = ROOT / "docs" / "software_engineering_materials" / "screenshots" / "review_lab_round11_output.png"


def setup_doc(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    for style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.bold = True
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)


def add_title(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("P2 Final Report\n")
    r.bold = True
    r.font.size = Pt(18)
    r = p.add_run("Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews\n")
    r.bold = True
    r.font.size = Pt(14)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("Prepared as a separate P2 document. The P1 document is not modified.").italic = True
    doc.add_page_break()


def add_para(doc: Document, text: str) -> None:
    doc.add_paragraph(text)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = header
        for run in cell.paragraphs[0].runs:
            run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = str(value)


def add_refs(doc: Document) -> None:
    doc.add_page_break()
    doc.add_heading("References", level=1)
    refs = [
        "Artstein, R., & Poesio, M. (2008). Inter-coder agreement for computational linguistics. Computational Linguistics, 34(4), 555-596.",
        "Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzman, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. Proceedings of ACL 2020, 8440-8451.",
        "Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. Proceedings of NAACL-HLT 2019, 4171-4186.",
        "Gururangan, S., Marasovic, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). Don't stop pretraining: Adapt language models to domains and tasks. Proceedings of ACL 2020, 8342-8360.",
        "Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. Biometrics, 33(1), 159-174.",
        "Tourism Malaysia. (2024). Malaysia tourism performance 2024. Tourism Malaysia.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        p.paragraph_format.left_indent = Inches(0.25)


def main() -> None:
    doc = Document()
    setup_doc(doc)
    add_title(doc)

    doc.add_heading("Abstract", level=1)
    add_para(
        doc,
        "This P2 report extends the earlier P1 work on Malaysian tourism review intelligence. "
        "The P1 stage established the multilingual review data, the complaint topic task, the MY-TourXLM-R encoder, and the first Streamlit prototype. "
        "The P2 stage focuses on the main weakness found in P1: many reviews contain more than one complaint topic. "
        "Therefore, P2 changes the complaint topic task from single-label classification to multi-label complaint topic identification. "
        "The main statistical result is based on Round 9. MY-TourXLM-R-ML significantly improves controlled-test macro-F1 over XLM-R-ML, with a paired bootstrap 95% confidence interval that does not cross zero. "
        "The natural audit result remains harder, but subset accuracy and hamming loss improve. "
        "Round 10 is used as an external audit-like stress test and shows that domain shift remains a real issue. "
        "Round 11 is used for the final Streamlit prototype because it adds a no-complaint gate before the multi-label topic model. "
        "A small user study also shows that users find the multi-label prototype useful, although difficult examples still need better explanation and manual review support."
    )

    doc.add_heading("CHAPTER 1: Introduction", level=1)
    doc.add_heading("1.1 Background", level=2)
    add_para(
        doc,
        "Online reviews are a practical source of service feedback for tourism managers. "
        "In Malaysian tourism, reviews can come from mobile apps, Tripadvisor, Google Reviews, and other public review channels. "
        "The earlier P1 study built the core data and model pipeline. P2 keeps that foundation but focuses on the complaint topic task because it is the main research task."
    )
    doc.add_heading("1.2 P2 Problem Statement", level=2)
    add_para(
        doc,
        "P1 showed that a single-label complaint topic setting is too strict for many tourism reviews. "
        "One review can mention rude staff, dirty facilities, and poor value at the same time. "
        "A single-label model must choose only one topic, so some valid predictions are counted as wrong. "
        "P2 addresses this issue by building and testing a multi-label complaint topic model."
    )
    doc.add_heading("1.3 P2 Aim and Objectives", level=2)
    add_para(
        doc,
        "The aim of P2 is to improve the complaint topic identification part of the thesis and to connect the model to a working software prototype."
    )
    add_table(
        doc,
        ["Objective", "Description"],
        [
            ["RO1", "Extend the complaint topic task into a multi-label setting."],
            ["RO2", "Evaluate MY-TourXLM-R-ML against XLM-R-ML with five seeds and paired bootstrap confidence intervals."],
            ["RO3", "Test external robustness and deploy the final model in a Streamlit prototype with software checks and user evaluation."],
        ],
    )

    doc.add_heading("CHAPTER 2: Research Basis", level=1)
    add_para(
        doc,
        "P2 builds on multilingual transformer modelling and task adaptive pretraining. "
        "XLM-R supports multilingual representation learning at scale (Conneau et al., 2020). "
        "Task adaptive pretraining can adapt a general pretrained model to a target task or domain (Gururangan et al., 2020). "
        "P2 keeps the MY-TourXLM-R encoder from P1 and changes the output layer into a sigmoid multi-label head. "
        "This means the model can predict more than one complaint topic for the same review."
    )

    doc.add_heading("CHAPTER 3: Methodology", level=1)
    doc.add_heading("3.1 Data Development", level=2)
    add_para(
        doc,
        "The P2 data work uses targeted label repair. Round 5 introduced the first multi-label complaint topic dataset. "
        "Rounds 6 to 9 repaired weak labels and difficult cases. Round 10 was kept as a new external audit-like stress test. "
        "Round 11 added no-complaint examples for the deployment gate. The current P2 workflow does not train on the external audit-like set."
    )
    doc.add_heading("3.2 Model Design", level=2)
    add_para(
        doc,
        "The main P2 research model is MY-TourXLM-R-ML. It keeps the MY-TourXLM-R encoder and replaces the single-label softmax classifier with a sigmoid multi-label classifier. "
        "The direct baseline is XLM-R-ML. It uses xlm-roberta-base with the same multi-label head. This gives a fair comparison between a vanilla multilingual encoder and the domain adapted encoder."
    )
    doc.add_heading("3.3 Deployment Pipeline", level=2)
    add_para(
        doc,
        "The final prototype uses Round 11. It has two stages. The first stage is a no-complaint gate. The second stage is the multi-label complaint topic model. "
        "This design is more practical because not every review should be forced into a complaint topic."
    )
    if ARCH_IMG.exists():
        doc.add_picture(str(ARCH_IMG), width=Inches(6.5))

    doc.add_heading("CHAPTER 4: Results", level=1)
    doc.add_heading("4.1 Round 9 Main Statistical Result", level=2)
    add_table(
        doc,
        ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"],
        [
            ["macro-F1", "0.6728", "0.6877", "+0.0150", "[0.0030, 0.0263]"],
            ["micro-F1", "0.6888", "0.7100", "+0.0212", "[0.0095, 0.0328]"],
            ["samples-F1", "0.6973", "0.7242", "+0.0268", "[0.0130, 0.0394]"],
            ["subset accuracy", "0.4144", "0.4682", "+0.0538", "[0.0326, 0.0773]"],
            ["hamming loss", "0.1322", "0.1193", "-0.0129", "[-0.0182, -0.0077]"],
        ],
    )
    add_para(
        doc,
        "Round 9 is the main statistical claim. The proposed model improves controlled-test macro-F1, and the confidence interval does not cross zero. "
        "This supports the claim that domain adapted MY-TourXLM-R remains useful in the multi-label setting."
    )
    doc.add_heading("4.2 Natural Audit Result", level=2)
    add_table(
        doc,
        ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"],
        [
            ["macro-F1", "0.6967", "0.6976", "+0.0008", "[-0.0189, 0.0193]"],
            ["subset accuracy", "0.4752", "0.5178", "+0.0426", "[0.0109, 0.0760]"],
            ["hamming loss", "0.1055", "0.0976", "-0.0080", "[-0.0150, -0.0014]"],
        ],
    )
    add_para(
        doc,
        "Natural audit macro-F1 remains statistically tied. However, complete label-set matching improves. This result is useful for software deployment because managers need the full set of complaint topics, not only one topic."
    )
    doc.add_heading("4.3 Round 10 External Audit-like Check", level=2)
    add_table(
        doc,
        ["Metric", "Value"],
        [
            ["Rows", "300"],
            ["macro-F1", "0.3949"],
            ["supported-label macro-F1", "0.4607"],
            ["micro-F1", "0.5682"],
            ["subset accuracy", "0.2700"],
            ["hamming loss", "0.1838"],
        ],
    )
    add_para(
        doc,
        "Round 10 is lower than the controlled test result. This is not hidden because it shows domain shift. "
        "The result supports the future need for new independent audit data, more low-resource language samples, and clearer labels for other and location access."
    )
    doc.add_heading("4.4 Round 11 Deployment Upgrade", level=2)
    add_table(
        doc,
        ["Component", "Split", "Main metrics"],
        [
            ["Topic model", "Controlled test", "macro-F1 0.7021; subset accuracy 0.5303; hamming loss 0.1066"],
            ["Topic model", "Natural audit", "macro-F1 0.7365; subset accuracy 0.5853; hamming loss 0.0808"],
            ["No-complaint gate", "Controlled test", "F1 0.9524; precision 0.9302; recall 0.9756"],
            ["No-complaint gate", "Round 10 stress set", "F1 0.7152; precision 1.0000; recall 0.5567"],
        ],
    )
    add_para(
        doc,
        "Round 11 is the final deployed prototype. It is not used to replace the Round 9 statistical claim. "
        "The reason is that the Round 11 comparison against XLM-R-ML is not the cleanest significant comparison. "
        "Its value is software usefulness because it adds the no-complaint gate."
    )
    doc.add_heading("4.5 User Evaluation", level=2)
    add_table(
        doc,
        ["Item", "Value"],
        [
            ["Questionnaire records", "34"],
            ["Task judgements", "160"],
            ["Topic label clarity", "4.412 / 5"],
            ["Multi-label usefulness", "4.706 / 5"],
            ["Management response usefulness", "4.235 / 5"],
            ["Dashboard ease of use", "4.059 / 5"],
            ["Would use or recommend", "4.529 / 5"],
            ["Task-level model reasonableness", "3.819 / 5"],
        ],
    )
    add_para(
        doc,
        "The user study supports the software direction. Users rated the multi-label output highly. "
        "The lower task-level model reasonableness score shows that the model still makes visible mistakes in difficult examples. "
        "This is why the interface should keep confidence values, manual review warnings, and clear label explanations."
    )
    if HOME_IMG.exists():
        doc.add_picture(str(HOME_IMG), width=Inches(6.5))
    if LAB_IMG.exists():
        doc.add_picture(str(LAB_IMG), width=Inches(6.5))

    doc.add_heading("CHAPTER 5: Discussion", level=1)
    add_para(
        doc,
        "The P2 result should be read as an applied AI contribution. It does not claim a new transformer architecture. "
        "Its contribution is the combination of a repaired multilingual multi-label benchmark, a domain adapted encoder, strict statistical testing, an external robustness check, a two-stage software prototype, and user evaluation."
    )
    add_para(
        doc,
        "The strongest research claim is Round 9. The strongest software claim is Round 11. These two claims are different and should stay separate in the thesis. "
        "This separation avoids overclaiming and makes the report easier to defend."
    )

    doc.add_heading("CHAPTER 6: Conclusion and Future Work", level=1)
    add_para(
        doc,
        "P2 improves the thesis by moving from single-label complaint classification to multi-label complaint topic identification. "
        "Round 9 gives a statistically secure controlled-test gain over XLM-R-ML. "
        "Round 11 turns the research pipeline into a more practical two-stage prototype. "
        "The user study shows that the system is useful, but it also shows that hard cases still need better label design, clearer explanations, and more external data."
    )
    add_table(
        doc,
        ["Future direction", "Reason"],
        [
            ["Collect new independent audit-like data", "Round 10 shows external domain shift."],
            ["Improve no-complaint handling", "The gate is conservative on complaint-only external data."],
            ["Clarify or split other", "The residual class is broad and difficult."],
            ["Add location access negative examples", "Location mentions are not always complaints."],
            ["Add Chinese, Malay-related, and code-mixed samples", "Low-resource language coverage remains limited."],
            ["Expand user study", "More tourism managers can strengthen the applied AI claim."],
        ],
    )

    doc.add_heading("Appendix A: Software Engineering Evidence", level=1)
    add_para(doc, "Software materials are stored in docs/software_engineering_materials.")
    add_para(doc, "The runnable Round 11 demo package is stored in archives/round11_demo_package_2026-05-17.zip.")
    add_para(doc, "The targeted software test report shows 17 passed checks and 0 failed checks.")

    add_refs(doc)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
