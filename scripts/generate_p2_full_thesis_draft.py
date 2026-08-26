from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "P2" / "reports" / "YANG_JIONG_P2_full_thesis_draft_2026-05-17.docx"
P2_ARCHIVE_DIR = ROOT / "P2" / "archives"
ARCH_IMG = ROOT / "P2" / "software_engineering_materials" / "software_engineering_materials" / "figures" / "round11_deployment_architecture.png"
LAB_IMG = ROOT / "P2" / "software_engineering_materials" / "software_engineering_materials" / "screenshots" / "review_lab_round11_output.png"


TABLES: list[tuple[str, list[str], list[list[str]]]] = []
FIGURES: list[str] = []


def setup_doc(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    for name in ["Heading 1", "Heading 2", "Heading 3"]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.bold = True
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    doc.add_heading(text, level=level)


def add_para(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def add_caption(doc: Document, text: str, kind: str) -> None:
    if kind == "table":
        TABLES.append((text, [], []))
    else:
        FIGURES.append(text)
    p = doc.add_paragraph(text)
    p.style = doc.styles["Caption"]


def add_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]]) -> None:
    add_caption(doc, caption, "table")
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
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        for cell in row.cells:
            for para in cell.paragraphs:
                for run in para.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(10)


def add_picture(doc: Document, path: Path, caption: str) -> None:
    if not path.exists():
        return
    doc.add_picture(str(path), width=Inches(5.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_caption(doc, caption, "figure")


def add_front_matter(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("MULTILINGUAL SENTIMENT ANALYSIS AND MULTI-LABEL COMPLAINT TOPIC IDENTIFICATION IN MALAYSIAN TOURISM REVIEWS")
    r.bold = True
    r.font.size = Pt(16)
    for text in [
        "P2 Full Thesis Draft",
        "Prepared as a separate P2 document",
        "The P1 document is archived and not modified",
        "Yang Jiong",
        "Master of Artificial Intelligence",
    ]:
        p = doc.add_paragraph(text)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    add_heading(doc, "Declaration", 1)
    add_para(
        doc,
        "This P2 draft is prepared as a continuation of the P1 research work. It uses the P1 data and model foundation, but it is stored as a separate document. The P1 document is not edited in this P2 drafting process."
    )
    doc.add_page_break()

    add_heading(doc, "Abstract", 1)
    add_para(
        doc,
        "This P2 thesis draft extends the P1 study on Malaysian tourism review intelligence. The P1 stage established the multilingual review corpus, the complaint topic benchmark, the MY-TourXLM-R encoder, and the first Streamlit prototype. P2 focuses on the main weakness identified in P1: many tourism reviews contain more than one complaint topic. Therefore, P2 changes the complaint topic task from single-label classification to multi-label complaint topic identification. The main statistical result is based on Round 9. MY-TourXLM-R-ML achieves 0.6877 macro-F1 on the controlled test split, compared with 0.6728 for XLM-R-ML. The paired bootstrap 95% confidence interval for the difference is [0.0030, 0.0263], so the improvement is statistically secure for the controlled test setting. On the natural audit split, macro-F1 remains tied, but subset accuracy and hamming loss improve. Round 10 is used as an external audit-like stress test and shows that domain shift remains a real limitation. Round 11 is used for the final Streamlit prototype because it adds a no-complaint gate before the multi-label topic model. A small user study also shows that users value the multi-label output and the dashboard, although task-level model reasonableness remains lower on difficult examples. The P2 contribution is therefore not a new transformer architecture. It is a complete applied AI study with dataset repair, multi-label modelling, statistical testing, external robustness checking, user evaluation, and a tested software prototype."
    )

    add_heading(doc, "Abstrak", 1)
    add_para(
        doc,
        "Draf P2 ini meneruskan kajian P1 tentang analisis ulasan pelancongan Malaysia. P1 membina asas data pelbagai bahasa, penanda aras topik aduan, pengekod MY-TourXLM-R, dan prototaip Streamlit awal. P2 memberi tumpuan kepada kelemahan utama dalam P1, iaitu banyak ulasan pelancongan mempunyai lebih daripada satu topik aduan. Oleh itu, P2 menukar tugas topik aduan daripada klasifikasi satu label kepada klasifikasi pelbagai label. Keputusan statistik utama menggunakan Round 9. MY-TourXLM-R-ML mencapai macro-F1 0.6877 pada set ujian terkawal, berbanding 0.6728 untuk XLM-R-ML. Selang keyakinan bootstrap berpasangan 95% ialah [0.0030, 0.0263], maka peningkatan ini kukuh untuk set ujian terkawal. Round 10 digunakan sebagai ujian luaran dan menunjukkan bahawa peralihan domain masih menjadi batasan. Round 11 digunakan untuk prototaip akhir kerana ia menambah gerbang no-complaint sebelum model topik aduan pelbagai label. Kajian pengguna kecil juga menunjukkan bahawa pengguna menghargai output pelbagai label dan papan pemuka, tetapi contoh sukar masih memerlukan penjelasan yang lebih baik."
    )
    doc.add_page_break()

    add_heading(doc, "Acknowledgements", 1)
    add_para(doc, "The author thanks the supervisor, annotators, user study participants, and peers who provided feedback during the P2 development stage.")
    doc.add_page_break()

    add_heading(doc, "Table of Contents", 1)
    for item in [
        "CHAPTER 1: Introduction",
        "CHAPTER 2: Literature Review",
        "CHAPTER 3: Research Methodology",
        "CHAPTER 4: Results",
        "CHAPTER 5: Discussion",
        "CHAPTER 6: Conclusion and Future Work",
        "References",
        "Appendices",
    ]:
        doc.add_paragraph(item)
    doc.add_page_break()

    add_heading(doc, "List of Tables", 1)
    for item in [
        "Table FM1. List of abbreviations used in the P2 thesis draft.",
        "Table 1.1. P2 research questions.",
        "Table 1.2. P2 research objectives.",
        "Table 3.1. P2 data development stages.",
        "Table 3.2. Main P2 models.",
        "Table 4.1. Round 9 controlled test result.",
        "Table 4.2. Round 9 natural audit result.",
        "Table 4.3. Round 10 external audit-like result.",
        "Table 4.4. Round 11 deployment metrics.",
        "Table 4.5. User study questionnaire summary.",
        "Table 4.6. User study task-level summary.",
        "Table 4.7. Round 11 software checks.",
        "Table 6.1. P2 final contributions.",
        "Table 6.2. Future work.",
        "Table A1. Local model paths.",
    ]:
        doc.add_paragraph(item)
    doc.add_page_break()

    add_heading(doc, "List of Figures", 1)
    for item in [
        "Figure 3.1. Round 11 deployment architecture.",
        "Figure 4.1. Round 11 review lab output page.",
    ]:
        doc.add_paragraph(item)
    doc.add_page_break()

    add_heading(doc, "List of Symbols and Abbreviations", 1)
    add_table(
        doc,
        "Table FM1. List of abbreviations used in the P2 thesis draft.",
        ["Abbreviation", "Meaning"],
        [
            ["BERT", "Bidirectional Encoder Representations from Transformers"],
            ["CI", "Confidence interval"],
            ["IAA", "Inter-annotator agreement"],
            ["LLM", "Large language model"],
            ["ML", "Machine learning"],
            ["NLP", "Natural language processing"],
            ["P1", "First thesis progress stage"],
            ["P2", "Second thesis development stage"],
            ["TAPT", "Task adaptive pretraining"],
            ["XLM-R", "XLM-RoBERTa"],
        ],
    )
    doc.add_page_break()

    add_heading(doc, "List of Appendices", 1)
    for item in [
        "Appendix A: Model Paths",
        "Appendix B: Software Engineering Materials",
        "Appendix C: Runnable Demo Package",
    ]:
        doc.add_paragraph(item)
    doc.add_page_break()


def chapter_1(doc: Document) -> None:
    add_heading(doc, "CHAPTER 1: Introduction", 1)
    add_heading(doc, "1.1 Research Background", 2)
    add_para(
        doc,
        "Tourism reviews are a direct source of public service feedback. Managers can use these reviews to detect repeated issues in food, service, cleanliness, facilities, value, location access, and other complaint types. In Malaysia, the review setting is not simple because the collected data in this project contains English, Chinese, Malay-related, and mixed-language text. This makes the task more difficult than a clean English-only classification task."
    )
    add_para(
        doc,
        "P1 built the first working version of the study. It used a multilingual review corpus, a verified complaint topic benchmark, and a Malaysian tourism adapted XLM-R encoder called MY-TourXLM-R. P1 also showed a key limitation. Many reviews contained more than one valid complaint topic, but the first task design forced each review into only one class."
    )
    add_heading(doc, "1.2 P2 Problem Statement", 2)
    add_para(
        doc,
        "P2 addresses this limitation directly. A review such as 'the room was dirty, the staff were rude, and the location was hard to reach' should not be forced into only one topic. It should be allowed to receive cleanliness, service, and location_access labels at the same time. This means the task needs a multi-label design."
    )
    add_para(
        doc,
        "The second problem is generalisation. A model can improve on a controlled test split but still struggle on newer or more natural review data. Therefore, P2 keeps a separate external audit-like check. It also reports difficult results instead of hiding them."
    )
    add_heading(doc, "1.3 Research Aim", 2)
    add_para(doc, "The aim of P2 is to improve the complaint topic identification part of the thesis through multi-label modelling, targeted label repair, statistical testing, external robustness checking, and software prototype evaluation.")
    add_heading(doc, "1.4 Research Questions", 2)
    add_table(
        doc,
        "Table 1.1. P2 research questions.",
        ["RQ", "Question"],
        [
            ["RQ1", "How can the single-label complaint topic task be extended into a multi-label task that better matches real tourism complaints?"],
            ["RQ2", "Does MY-TourXLM-R-ML improve over XLM-R-ML under controlled multi-label evaluation?"],
            ["RQ3", "How well does the final prototype support practical complaint review through deployment checks and user evaluation?"],
        ],
    )
    add_heading(doc, "1.5 Research Objectives", 2)
    add_table(
        doc,
        "Table 1.2. P2 research objectives.",
        ["RO", "Objective"],
        [
            ["RO1", "Build a multi-label complaint topic dataset through targeted label repair."],
            ["RO2", "Train and evaluate MY-TourXLM-R-ML against XLM-R-ML with five seeds and paired bootstrap confidence intervals."],
            ["RO3", "Deploy a Round 11 two-stage Streamlit prototype and evaluate it with software tests and a small user study."],
        ],
    )
    add_heading(doc, "1.6 Scope of Study", 2)
    add_para(
        doc,
        "This P2 draft focuses on complaint topic identification. Sentiment analysis remains part of the broader thesis pipeline, but it is not the main P2 improvement. The main P2 work is the multi-label complaint task, the no-complaint gate for deployment, the user study, and the software engineering evidence."
    )
    add_heading(doc, "1.7 Significance of Study", 2)
    add_para(
        doc,
        "The study is significant for applied AI because it connects a multilingual NLP benchmark with a deployable dashboard. It also reports negative and difficult results. This is important because external review data can shift across platform, time, language, and business type."
    )


def chapter_2(doc: Document) -> None:
    add_heading(doc, "CHAPTER 2: Literature Review", 1)
    add_heading(doc, "2.1 Text Mining and Review Analytics", 2)
    add_para(
        doc,
        "Text mining turns large text collections into structured information. In review analytics, this often means sentiment classification, topic detection, complaint detection, and summarisation. Tourism reviews are useful because they describe real service experiences. However, they are also noisy, informal, and often multilingual."
    )
    add_heading(doc, "2.2 Sentiment Analysis", 2)
    add_para(
        doc,
        "Sentiment analysis classifies text into opinion categories such as positive, neutral, and negative. BERT-based models improved many sentiment classification tasks because they use contextual word representations (Devlin et al., 2019). In this thesis, sentiment analysis is retained as a supporting task. The main P2 contribution is not sentiment optimisation."
    )
    add_heading(doc, "2.3 Multilingual Transformers", 2)
    add_para(
        doc,
        "Multilingual transformers are suitable when the dataset contains more than one language. XLM-R is a strong multilingual model trained at scale (Conneau et al., 2020). P1 used XLM-R as a key baseline and then adapted it to Malaysian tourism text. P2 keeps this encoder and evaluates it in a multi-label setting."
    )
    add_heading(doc, "2.4 Task Adaptive Pretraining", 2)
    add_para(
        doc,
        "Task adaptive pretraining continues masked language model training on text related to a target task. Gururangan et al. (2020) show that domain and task adaptation can improve downstream performance. This supports the use of MY-TourXLM-R as a tourism adapted encoder rather than a new transformer architecture."
    )
    add_heading(doc, "2.5 Complaint Topic Identification", 2)
    add_para(
        doc,
        "Complaint topic identification is more specific than broad sentiment analysis. A negative review can complain about food, service, value, cleanliness, facilities, location access, or another issue. The topic label is important because managers need to know what action to take. P2 improves this part by allowing more than one topic per review."
    )
    add_heading(doc, "2.6 Multi-label Text Classification", 2)
    add_para(
        doc,
        "Multi-label classification allows one text to receive several labels. The common neural design replaces a softmax classifier with a sigmoid output layer. Each label has its own probability and threshold. This design matches the tourism complaint task because one review can describe several service failures."
    )
    add_heading(doc, "2.7 Statistical Validation", 2)
    add_para(
        doc,
        "A model score alone is not enough. This thesis uses five random seeds and paired bootstrap confidence intervals to test whether a difference is stable. This is important because small gains can disappear when the data split or seed changes."
    )
    add_heading(doc, "2.8 User-facing AI Prototypes", 2)
    add_para(
        doc,
        "Applied AI work should not stop at model scores. A prototype can show whether the model output is understandable to users. P2 therefore includes a Streamlit dashboard, software checks, and a small user study. These parts support the software engineering side of the thesis."
    )
    add_heading(doc, "2.9 Research Gap", 2)
    add_para(
        doc,
        "The reviewed work supports three gaps. First, Malaysian tourism review analysis still needs a stronger multilingual and multi-label benchmark. Second, complaint topic models need stricter statistical testing. Third, applied NLP systems need software evidence and user evaluation, not only offline model scores. P2 addresses these gaps through targeted label repair, MY-TourXLM-R-ML, Round 10 external checking, Round 11 deployment, and user study evidence."
    )


def chapter_3(doc: Document) -> None:
    add_heading(doc, "CHAPTER 3: Research Methodology", 1)
    add_heading(doc, "3.1 Research Design", 2)
    add_para(
        doc,
        "P2 uses an applied experimental design. It keeps the P1 corpus and model foundation, then upgrades the complaint topic task into a multi-label task. The work has four parts: data repair, model comparison, external robustness checking, and prototype evaluation."
    )
    add_heading(doc, "3.2 Data and Annotation Rounds", 2)
    add_table(
        doc,
        "Table 3.1. P2 data development stages.",
        ["Round", "Role", "Use in thesis"],
        [
            ["Round 5", "Initial multi-label extension", "Introduced MY-TourXLM-R-ML and multi-label gold data."],
            ["Round 6 to Round 8", "Targeted repair and ablation", "Repaired weak examples and tested threshold, cue, and label-correlation ideas."],
            ["Round 9", "Main statistical result", "Used for the main MY-TourXLM-R-ML vs XLM-R-ML comparison."],
            ["Round 10", "External audit-like stress test", "Used only for robustness checking."],
            ["Round 11", "Deployment upgrade", "Added no-complaint gate and final prototype pipeline."],
        ],
    )
    add_heading(doc, "3.3 Labels", 2)
    add_para(
        doc,
        "The complaint topic labels are food, service, facility_condition, cleanliness, value, location_access, and other. P2 also adds a no-complaint gate for deployment. The gate is not a replacement for the topic model. It is a first-stage routing step."
    )
    add_heading(doc, "3.4 Models", 2)
    add_table(
        doc,
        "Table 3.2. Main P2 models.",
        ["Model", "Description", "Role"],
        [
            ["XLM-R-ML", "xlm-roberta-base with sigmoid multi-label head", "Direct baseline"],
            ["MY-TourXLM-R-ML", "MY-TourXLM-R encoder with sigmoid multi-label head", "Main proposed P2 model"],
            ["Round 11 no-complaint gate", "Binary gate using the same domain adapted encoder", "Deployment routing component"],
            ["Round 11 topic model", "Round 11 MY-TourXLM-R-ML model", "Final Streamlit prototype topic model"],
        ],
    )
    add_heading(doc, "3.5 Evaluation", 2)
    add_para(
        doc,
        "The multi-label task uses macro-F1, micro-F1, samples-F1, subset accuracy, and hamming loss. Macro-F1 shows class-balanced performance. Subset accuracy checks whether the complete predicted label set exactly matches the gold label set. Hamming loss measures label-level errors. Paired bootstrap confidence intervals are used for model comparison."
    )
    add_heading(doc, "3.6 Prototype and Database", 2)
    add_para(
        doc,
        "The prototype is built with Streamlit and SQLite. The final app is app_upgrade.py. It reads the SQLite database, loads Round 11 models, shows review-level predictions, and displays management response suggestions. The database stores raw reviews, predictions, model evidence, user study summaries, Round 10 external records, and Round 11 deployment status."
    )
    add_picture(doc, ARCH_IMG, "Figure 3.1. Round 11 deployment architecture.")
    add_heading(doc, "3.7 User Study", 2)
    add_para(
        doc,
        "The user study uses a small applied evaluation. It records questionnaire responses and task-level judgements. The purpose is not to prove full production readiness. The purpose is to test whether users understand the multi-label output, find it useful, and identify interface or prediction weaknesses."
    )


def chapter_4(doc: Document) -> None:
    add_heading(doc, "CHAPTER 4: Results", 1)
    add_heading(doc, "4.1 Development From Round 5 to Round 11", 2)
    add_para(
        doc,
        "P2 developed through several rounds because the task problem was not only a model problem. It was also a label quality and task definition problem. Round 5 moved from single-label to multi-label classification. Rounds 6 to 9 repaired weak cases. Round 10 tested external robustness. Round 11 added a no-complaint gate for deployment."
    )
    add_heading(doc, "4.2 Round 9 Main Statistical Result", 2)
    add_table(
        doc,
        "Table 4.1. Round 9 controlled test result.",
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
        "The controlled test result supports the main P2 claim. MY-TourXLM-R-ML improves macro-F1 over XLM-R-ML, and the confidence interval does not cross zero. The model also wins in all five seeds."
    )
    add_heading(doc, "4.3 Natural Audit Result", 2)
    add_table(
        doc,
        "Table 4.2. Round 9 natural audit result.",
        ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"],
        [
            ["macro-F1", "0.6967", "0.6976", "+0.0008", "[-0.0189, 0.0193]"],
            ["micro-F1", "0.7506", "0.7590", "+0.0084", "[-0.0069, 0.0243]"],
            ["samples-F1", "0.7556", "0.7700", "+0.0143", "[-0.0024, 0.0316]"],
            ["subset accuracy", "0.4752", "0.5178", "+0.0426", "[0.0109, 0.0760]"],
            ["hamming loss", "0.1055", "0.0976", "-0.0080", "[-0.0150, -0.0014]"],
        ],
    )
    add_para(
        doc,
        "The natural audit result is mixed. Macro-F1 is tied, but subset accuracy and hamming loss improve. This means the model is better at matching complete topic sets, although class-level performance is still affected by domain shift and label boundary issues."
    )
    add_heading(doc, "4.4 Round 10 External Audit-like Stress Test", 2)
    add_table(
        doc,
        "Table 4.3. Round 10 external audit-like result.",
        ["Metric", "Value"],
        [
            ["Rows", "300"],
            ["macro-F1", "0.3949"],
            ["supported-label macro-F1", "0.4607"],
            ["micro-F1", "0.5682"],
            ["samples-F1", "0.5870"],
            ["subset accuracy", "0.2700"],
            ["hamming loss", "0.1838"],
        ],
    )
    add_para(
        doc,
        "Round 10 is lower than the controlled result. This is reported as evidence of domain shift. The result shows why the final thesis should not claim that the current model has solved all external generalisation problems."
    )
    add_heading(doc, "4.5 Round 11 Deployment Upgrade", 2)
    add_table(
        doc,
        "Table 4.4. Round 11 deployment metrics.",
        ["Component", "Split", "Metrics"],
        [
            ["Topic model", "Controlled test", "macro-F1 0.7021; subset accuracy 0.5303; hamming loss 0.1066"],
            ["Topic model", "Natural audit", "macro-F1 0.7365; subset accuracy 0.5853; hamming loss 0.0808"],
            ["No-complaint gate", "Controlled test", "F1 0.9524; precision 0.9302; recall 0.9756"],
            ["No-complaint gate", "Round 10 complaint-only stress set", "F1 0.7152; precision 1.0000; recall 0.5567"],
        ],
    )
    add_para(
        doc,
        "Round 11 is used for the final demo because it is more practical. It adds a no-complaint gate before the complaint topic model. This helps the system avoid forcing every review into a complaint topic. However, Round 11 is not used as the main statistical claim because the cleanest significant comparison remains Round 9."
    )
    add_heading(doc, "4.6 User Study", 2)
    add_table(
        doc,
        "Table 4.5. User study questionnaire summary.",
        ["Question", "n", "Mean", "Std", "Median"],
        [
            ["Topic labels are clear", "34", "4.412", "0.500", "4.0"],
            ["Multi-label output is more useful than single-label output", "34", "4.706", "0.462", "5.0"],
            ["Management response is useful", "34", "4.235", "0.496", "4.0"],
            ["Dashboard is easy to use", "34", "4.059", "0.489", "4.0"],
            ["Response time is acceptable", "34", "4.235", "0.496", "4.0"],
            ["User would use or recommend the tool", "34", "4.529", "0.507", "5.0"],
        ],
    )
    add_table(
        doc,
        "Table 4.6. User study task-level summary.",
        ["Task metric", "n", "Mean", "Std", "Min", "Max"],
        [
            ["Model prediction is reasonable", "160", "3.819", "1.355", "1", "5"],
            ["Multi-label output is useful", "160", "3.825", "0.994", "1", "5"],
        ],
    )
    add_para(
        doc,
        "The user study supports the prototype direction. Users rate the usefulness of multi-label output highly. At the same time, task-level model reasonableness is lower. This means the interface must keep confidence values, label explanations, and manual-review warnings."
    )
    add_heading(doc, "4.7 Software Testing", 2)
    add_table(
        doc,
        "Table 4.7. Round 11 software checks.",
        ["Area", "Result"],
        [
            ["Total checks", "17"],
            ["Passed", "17"],
            ["Failed", "0"],
            ["Checked items", "App file, model files, tokenizers, SQLite database, key tables, and app compilation"],
        ],
    )
    add_picture(doc, LAB_IMG, "Figure 4.1. Round 11 review lab output page.")


def chapter_5(doc: Document) -> None:
    add_heading(doc, "CHAPTER 5: Discussion", 1)
    add_heading(doc, "5.1 Answer to RQ1", 2)
    add_para(
        doc,
        "RQ1 asks how the single-label complaint topic task can be extended. P2 answers this by changing the task into multi-label classification and repairing weak labels through targeted annotation rounds. This is a task-design improvement rather than only a model change."
    )
    add_heading(doc, "5.2 Answer to RQ2", 2)
    add_para(
        doc,
        "RQ2 asks whether MY-TourXLM-R-ML improves over XLM-R-ML. Round 9 shows a statistically secure controlled-test gain. The natural audit result is more cautious because macro-F1 remains tied. This means the model improvement is real in the controlled setting, but external robustness remains a limitation."
    )
    add_heading(doc, "5.3 Answer to RQ3", 2)
    add_para(
        doc,
        "RQ3 asks whether the prototype supports practical complaint review. Round 11 and the user study support this objective. The software passes targeted checks, and users rate the multi-label output as useful. However, the task-level model reasonableness score shows that difficult cases still require explanation and manual review."
    )
    add_heading(doc, "5.4 Research Contribution", 2)
    add_para(
        doc,
        "The P2 contribution is an applied AI contribution. It does not claim a new transformer block. It contributes a repaired multi-label benchmark, a domain adapted multilingual encoder evaluated in a multi-label setting, statistical validation, external audit-like testing, a deployment pipeline, and user evaluation."
    )
    add_heading(doc, "5.5 Limitations", 2)
    add_para(
        doc,
        "Several limitations remain. First, Round 10 shows that external data is still difficult. Second, the no-complaint gate is conservative on the complaint-only external stress set. Third, the other label is broad and can hide several different problems. Fourth, location_access can be over-predicted when a review mentions location but is not actually complaining about access. Fifth, Chinese, Malay-related, and code-mixed examples remain more limited than English examples."
    )
    add_heading(doc, "5.6 Publication Positioning", 2)
    add_para(
        doc,
        "The most suitable publication framing is not a pure model-architecture paper. The stronger framing is a multilingual tourism review benchmark and applied NLP pipeline paper. The dataset, multi-label task design, strict evaluation, negative findings, user study, and working prototype make the study suitable for applied AI, text mining, tourism informatics, or language resource venues."
    )


def chapter_6(doc: Document) -> None:
    add_heading(doc, "CHAPTER 6: Conclusion and Future Work", 1)
    add_heading(doc, "6.1 Conclusion", 2)
    add_para(
        doc,
        "P2 upgrades the thesis from a single-label complaint classifier into a multi-label complaint topic analysis system. Round 9 provides the main statistical result. Round 10 provides external robustness evidence. Round 11 provides the final two-stage prototype. The user study and software checks add applied AI and software engineering value."
    )
    add_heading(doc, "6.2 Final Contributions", 2)
    add_table(
        doc,
        "Table 6.1. P2 final contributions.",
        ["Area", "Contribution"],
        [
            ["Data", "Targeted multi-label repair improves the complaint topic benchmark."],
            ["Model", "MY-TourXLM-R-ML applies the tourism adapted encoder to multi-label classification."],
            ["Evaluation", "Round 9 provides a statistically secure controlled-test gain over XLM-R-ML."],
            ["Robustness", "Round 10 reports external audit-like weakness instead of hiding it."],
            ["Software", "Round 11 deploys a two-stage no-complaint gate plus topic model in Streamlit."],
            ["User study", "User feedback supports usefulness but identifies hard-case limitations."],
        ],
    )
    add_heading(doc, "6.3 Future Work", 2)
    add_table(
        doc,
        "Table 6.2. Future work.",
        ["Direction", "Action"],
        [
            ["Independent audit data", "Collect new Google Reviews, Tripadvisor reviews, and Google Play reviews from later time periods or different businesses."],
            ["No-complaint gate", "Add more positive, neutral, and mixed-boundary examples."],
            ["Other label", "Split the residual class or add clearer codebook examples."],
            ["Location access", "Add negative examples where location is mentioned but is not a complaint."],
            ["Low-resource languages", "Collect more Chinese, Malay-related, and code-mixed examples."],
            ["Interface", "Add confidence display, severity score, batch export, and clearer label explanations."],
            ["User study", "Test with more tourism managers and service staff."],
        ],
    )


def references_and_appendices(doc: Document) -> None:
    doc.add_page_break()
    add_heading(doc, "References", 1)
    refs = [
        "Artstein, R., & Poesio, M. (2008). Inter-coder agreement for computational linguistics. Computational Linguistics, 34(4), 555-596.",
        "Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzman, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. Proceedings of ACL 2020, 8440-8451.",
        "Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. Proceedings of NAACL-HLT 2019, 4171-4186.",
        "Efron, B., & Tibshirani, R. J. (1993). An introduction to the bootstrap. Chapman & Hall.",
        "Gururangan, S., Marasovic, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). Don't stop pretraining: Adapt language models to domains and tasks. Proceedings of ACL 2020, 8342-8360.",
        "Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. Biometrics, 33(1), 159-174.",
        "Liu, B. (2012). Sentiment analysis and opinion mining. Morgan & Claypool Publishers.",
        "Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A robustly optimized BERT pretraining approach. arXiv preprint arXiv:1907.11692.",
        "Pang, B., & Lee, L. (2008). Opinion mining and sentiment analysis. Foundations and Trends in Information Retrieval, 2(1-2), 1-135.",
        "Read, J., Pfahringer, B., Holmes, G., & Frank, E. (2011). Classifier chains for multi-label classification. Machine Learning, 85, 333-359.",
        "Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. Information Processing & Management, 45(4), 427-437.",
        "Tourism Malaysia. (2024). Malaysia tourism performance 2024. Tourism Malaysia.",
        "Tsoumakas, G., & Katakis, I. (2007). Multi-label classification: An overview. International Journal of Data Warehousing and Mining, 3(3), 1-13.",
        "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention is all you need. Advances in Neural Information Processing Systems, 30.",
        "Zhang, M. L., & Zhou, Z. H. (2014). A review on multi-label learning algorithms. IEEE Transactions on Knowledge and Data Engineering, 26(8), 1819-1837.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)

    doc.add_page_break()
    add_heading(doc, "Appendix A: Model Paths", 1)
    add_table(
        doc,
        "Table A1. Local model paths.",
        ["Component", "Path"],
        [
            ["Round 9 research model", "models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42"],
            ["Round 11 no-complaint gate", "models/round11_no_complaint_gate_my_tourxlm_r_seed42/seed_42"],
            ["Round 11 topic model", "models/round11_multilabel_my_tourxlm_r_ml_seed42/seed_42"],
            ["Round 11 Streamlit app", "app_upgrade.py"],
            ["SQLite database", "data/db/reviews.db"],
        ],
    )
    add_heading(doc, "Appendix B: Software Engineering Materials", 1)
    add_para(doc, "The software evidence folder is P2/software_engineering_materials. It contains screenshots, architecture figures, database table inventories, model evidence, and software testing results.")
    add_heading(doc, "Appendix C: Runnable Demo Package", 1)
    add_para(doc, "The runnable demo package is P2/demo_package/round11_demo_package_2026-05-17.zip. It contains the final Streamlit app, database, models, and run instructions.")


def main() -> None:
    doc = Document()
    setup_doc(doc)
    add_front_matter(doc)
    chapter_1(doc)
    doc.add_page_break()
    chapter_2(doc)
    doc.add_page_break()
    chapter_3(doc)
    doc.add_page_break()
    chapter_4(doc)
    doc.add_page_break()
    chapter_5(doc)
    doc.add_page_break()
    chapter_6(doc)
    references_and_appendices(doc)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
