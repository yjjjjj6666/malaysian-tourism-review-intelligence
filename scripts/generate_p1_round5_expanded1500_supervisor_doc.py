from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "thesis_drafts"
ASSET_DIR = OUT_DIR / "p1_round5_expanded1500_assets"
OUT_DOCX = OUT_DIR / "YANG_JIONG_P1_SUPERVISOR_READY_ROUND5_EXPANDED1500_2026-05-13_v2.docx"


def read_json(path: str) -> dict:
    with (ROOT / path).open("r", encoding="utf-8") as f:
        return json.load(f)


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.bold = bold
    for paragraph in cell.paragraphs:
        paragraph.paragraph_format.space_after = Pt(0)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], caption: str) -> None:
    p = doc.add_paragraph()
    p.style = doc.styles["Caption"]
    p.add_run(caption).bold = True
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[i], header, bold=True)
        shade_cell(table.rows[0].cells[i], "D9EAF7")
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            set_cell_text(cells[i], value)
    doc.add_paragraph()


def add_para(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def add_left_para(doc: Document, text: str) -> None:
    p = doc.add_paragraph(text)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(item)


def make_figures(summary: dict, bootstrap: dict) -> tuple[Path, Path]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    fig1 = ASSET_DIR / "round5_multilabel_result.png"
    fig2 = ASSET_DIR / "round5_system_architecture.png"

    metrics = [
        ("Macro-F1", "test_macro_f1_mean"),
        ("Micro-F1", "test_micro_f1_mean"),
        ("Samples-F1", "test_samples_f1_mean"),
        ("Subset Acc.", "test_subset_accuracy_mean"),
    ]
    x = range(len(metrics))
    xlmr = [summary["xlmr_ml"][key] for _, key in metrics]
    my = [summary["my_tourxlm_r_ml"][key] for _, key in metrics]

    plt.figure(figsize=(8, 4.8), dpi=180)
    width = 0.35
    plt.bar([i - width / 2 for i in x], xlmr, width=width, label="XLM-R-ML baseline", color="#94A3B8")
    plt.bar([i + width / 2 for i in x], my, width=width, label="MY-TourXLM-R-ML", color="#0F766E")
    plt.xticks(list(x), [name for name, _ in metrics])
    plt.ylim(0.25, 0.75)
    plt.ylabel("Score")
    plt.title("Round 5 expanded-1500 multi-label test results")
    plt.legend(loc="lower right")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig1)
    plt.close()

    plt.figure(figsize=(10.5, 5.3), dpi=180)
    ax = plt.gca()
    ax.axis("off")
    boxes = [
        (0.04, 0.58, 0.16, 0.24, "Data sources\nGoogle Play\nTripadvisor\nGoogle Reviews\nRound 5 gold"),
        (0.25, 0.58, 0.16, 0.24, "Preprocessing\ncleaning\ndeduplication\nlanguage grouping\nsafe split"),
        (0.46, 0.58, 0.16, 0.24, "Tokenizer\nXLM-R tokenizer\nmax length 192\nmultilingual tokens"),
        (0.67, 0.68, 0.23, 0.18, "Baseline\nXLM-R-ML\nxlm-roberta-base\nsigmoid head"),
        (0.67, 0.42, 0.23, 0.20, "Proposed\nMY-TourXLM-R-ML\nTAPT encoder\nsigmoid multi-label head"),
        (0.25, 0.16, 0.26, 0.18, "SQLite database\ndata/db/reviews.db\nRound 5 tables\nmodel summaries"),
        (0.58, 0.16, 0.22, 0.18, "Evaluation\nmacro-F1, micro-F1\nsamples-F1\npaired bootstrap CI"),
        (0.84, 0.16, 0.12, 0.18, "Streamlit\napp_upgrade.py\nreview input\nmanager actions"),
    ]
    for x0, y0, w, h, text in boxes:
        face = "#CCFBF1" if "Proposed" in text else "#E0F2FE"
        rect = plt.Rectangle((x0, y0), w, h, facecolor=face, edgecolor="#0F172A", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center", fontsize=9, color="#0F172A")

    arrows = [
        ((0.20, 0.70), (0.25, 0.70)),
        ((0.41, 0.70), (0.46, 0.70)),
        ((0.62, 0.70), (0.67, 0.76)),
        ((0.62, 0.70), (0.67, 0.52)),
        ((0.785, 0.42), (0.69, 0.34)),
        ((0.51, 0.25), (0.58, 0.25)),
        ((0.80, 0.25), (0.84, 0.25)),
        ((0.31, 0.58), (0.34, 0.34)),
    ]
    for start, end in arrows:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.5, color="#334155"))
    ax.set_title("Current thesis system architecture", fontsize=14, fontweight="bold", pad=8)
    plt.tight_layout()
    plt.savefig(fig2)
    plt.close()
    return fig1, fig2


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.2)
    section.right_margin = Cm(2.5)

    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"]._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    styles["Normal"].font.size = Pt(12)
    styles["Normal"].paragraph_format.line_spacing = 1.5
    styles["Normal"].paragraph_format.space_after = Pt(6)

    for name, size in [("Title", 16), ("Heading 1", 14), ("Heading 2", 13), ("Heading 3", 12)]:
        styles[name].font.name = "Times New Roman"
        styles[name]._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        styles[name].font.size = Pt(size)
        styles[name].font.bold = True

    styles["Caption"].font.name = "Times New Roman"
    styles["Caption"].font.size = Pt(11)
    styles["Caption"].paragraph_format.space_before = Pt(6)
    styles["Caption"].paragraph_format.space_after = Pt(3)


def build_doc() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = read_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/aggregate_summary.json")
    boot_test = read_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/bootstrap_my_vs_xlmr_test.json")
    boot_audit = read_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/bootstrap_my_vs_xlmr_natural_audit.json")
    model_manifest = read_json("models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42/model_manifest.json")
    fig_result, fig_arch = make_figures(summary, boot_test)

    doc = Document()
    configure_document(doc)

    # Cover page
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run("UNIVERSITI MALAYA").bold = True
    doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews").bold = True
    for line in [
        "YANG JIONG",
        "Matric No.: 24212432",
        "Programme: Master of Artificial Intelligence",
        "Supervisor: Dr. Uzair Ishtiaq",
        "Department of Computer Science",
        "Faculty of Computer Science and Information Technology",
        "P1 Supervisor Review Version - Updated 13 May 2026",
    ]:
        pp = doc.add_paragraph(line)
        pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    doc.add_heading("Universiti Malaya Original Literary Work Declaration", level=1)
    for line in [
        "Name of Candidate: YANG JIONG",
        "Matric No.: 24212432",
        "Name of Degree: Master of Artificial Intelligence",
        "Title of Project Paper: Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews",
        "Field of Study: Natural Language Processing / Applied Artificial Intelligence",
    ]:
        add_para(doc, line)
    add_para(doc, "I do solemnly and sincerely declare that:")
    for item in [
        "(1) I am the sole author/writer of this Work.",
        "(2) This Work is original.",
        "(3) Any use of any work in which copyright exists was done by way of fair dealing and for permitted purposes. Any excerpt or extract from, reference to, or reproduction of any copyright work has been disclosed expressly and sufficiently. The title of the Work and its authorship have been acknowledged in this Work.",
        "(4) I do not have any actual knowledge, nor do I ought reasonably to know, that the making of this Work constitutes an infringement of any copyright work.",
        "(5) I hereby assign all and every right in the copyright to this Work to Universiti Malaya. Universiti Malaya shall be the owner of the copyright in this Work.",
        "(6) I am fully aware that if I have infringed any copyright in the course of making this Work, whether intentionally or otherwise, I may be subject to legal action or any other action determined by Universiti Malaya.",
    ]:
        add_para(doc, item)
    add_para(doc, "Candidate's Signature: ____________________      Date: ____________________")
    add_para(doc, "Witness's Signature: ____________________        Date: ____________________")
    doc.add_page_break()

    doc.add_heading("Abstract", level=1)
    add_para(
        doc,
        "Online tourism reviews are useful service signals for Malaysia. In 2024, Malaysia recorded 37,961,485 visitor arrivals and RM106.8 billion in tourism receipts (Tourism Malaysia, 2024). These reviews are too large to read by hand. This study builds a multilingual NLP workflow for Malaysian tourism reviews. The collected dataset includes English, Chinese, Malay, mixed-language, and unknown-language text from Google Play, Tripadvisor, and Google Reviews.",
    )
    add_para(
        doc,
        "The study has two tasks. The first task is three-class sentiment classification on 21,532 reviews. The second and main task is complaint topic identification. The early stage used a seven-class single-label setting. The later stage extends it into a multi-label setting because many complaints mention more than one issue. For sentiment classification, plain mBERT is the strongest model with a test macro-F1 of 0.7668. For complaint topic identification, this study proposes MY-TourXLM-R-ML. It uses the MY-TourXLM-R encoder and replaces the single-label head with a sigmoid multi-label head.",
    )
    add_para(
        doc,
        "The latest Round 5 expanded-1500 experiment uses 1,500 final multi-label gold rows and an expanded training set of 2,040 rows. MY-TourXLM-R-ML reaches 0.6188 test macro-F1, while the XLM-R-ML baseline reaches 0.6032. The paired bootstrap 95% confidence interval for the macro-F1 gain is [0.0026, 0.0294], and all five seeds favour MY-TourXLM-R-ML. The audit-set macro-F1 is 0.6423, with no clear audit regression. The outputs are connected to a SQLite-backed Streamlit prototype. The current demo uses the Round 5 expanded-1500 model and passes four software tests covering model files, database tables, prediction examples, and Streamlit launch.",
    )
    add_para(
        doc,
        "The study contributes a Malaysian multilingual tourism review benchmark, a verified multi-label complaint-topic gold set, a domain-adapted multilingual encoder, a statistically checked evaluation process, and a working research prototype.",
    )
    add_para(doc, "Keywords: multilingual sentiment analysis, multi-label complaint topic identification, Malaysian tourism reviews, task-adaptive pretraining, paired bootstrap confidence intervals.")

    doc.add_heading("Abstrak", level=1)
    add_para(
        doc,
        "Ulasan pelancongan dalam talian ialah sumber maklum balas yang penting untuk perkhidmatan pelancongan Malaysia. Pada tahun 2024, Malaysia merekodkan 37,961,485 ketibaan pelawat dan RM106.8 bilion dalam penerimaan pelancongan (Tourism Malaysia, 2024). Jumlah ulasan yang besar sukar dibaca secara manual. Kajian ini membina aliran kerja NLP pelbagai bahasa untuk ulasan pelancongan Malaysia. Data kajian merangkumi teks bahasa Inggeris, Cina, Melayu, campuran bahasa, dan bahasa yang tidak dikenal pasti daripada Google Play, Tripadvisor, dan Google Reviews.",
    )
    add_para(
        doc,
        "Kajian ini mempunyai dua tugas. Tugas pertama ialah pengelasan sentimen tiga kelas untuk 21,532 ulasan. Tugas kedua dan utama ialah pengenalpastian topik aduan. Peringkat awal menggunakan tetapan satu label. Peringkat terkini menukarkannya kepada tetapan pelbagai label kerana banyak ulasan mengandungi lebih daripada satu aduan. Untuk sentimen, mBERT biasa memberikan keputusan terbaik dengan makro-F1 ujian 0.7668. Untuk topik aduan, kajian ini mencadangkan MY-TourXLM-R-ML, iaitu pengekod MY-TourXLM-R dengan kepala klasifikasi sigmoid pelbagai label.",
    )
    add_para(
        doc,
        "Eksperimen Round 5 expanded-1500 menggunakan 1,500 baris emas pelbagai label dan set latihan yang diperluas kepada 2,040 baris. MY-TourXLM-R-ML mencapai makro-F1 ujian 0.6188, berbanding 0.6032 untuk XLM-R-ML. Selang keyakinan bootstrap berpasangan 95% ialah [0.0026, 0.0294], dan kelima-lima seed memihak kepada MY-TourXLM-R-ML. Model ini juga disambungkan kepada prototaip Streamlit yang menggunakan pangkalan data SQLite. Prototaip semasa lulus empat ujian perisian utama.",
    )
    add_para(doc, "Kata kunci: analisis sentimen pelbagai bahasa, pengenalpastian topik aduan pelbagai label, ulasan pelancongan Malaysia, pra-latihan adaptif tugas, selang keyakinan bootstrap berpasangan.")
    doc.add_page_break()

    doc.add_heading("Table of Contents", level=1)
    for item in [
        "Chapter 1: Introduction",
        "Chapter 2: Literature Review",
        "Chapter 3: Research Methodology",
        "Chapter 4: Current Results and Discussion",
        "Chapter 5: Work Plan and Supervisor Discussion Points",
        "References",
        "Appendices",
    ]:
        add_para(doc, item)
    doc.add_heading("List of Figures", level=1)
    add_para(doc, "Figure 3.1: Current thesis system architecture.")
    add_para(doc, "Figure 4.1: Round 5 expanded-1500 multi-label test results.")
    doc.add_heading("List of Tables", level=1)
    for item in [
        "Table 3.1: Sentiment corpus summary.",
        "Table 3.2: Round 5 complaint-topic data assets.",
        "Table 3.3: Current model design.",
        "Table 4.1: Sentiment classification summary.",
        "Table 4.2: Round 4 single-label complaint-topic result.",
        "Table 4.3: Round 5 expanded-1500 multi-label result.",
        "Table 4.4: Current database and prototype checks.",
        "Table 5.1: Remaining work plan.",
    ]:
        add_para(doc, item)
    doc.add_heading("List of Symbols and Abbreviations", level=1)
    add_table(
        doc,
        ["Abbreviation", "Meaning"],
        [
            ["ABSA", "Aspect-Based Sentiment Analysis"],
            ["API", "Application Programming Interface"],
            ["BERT", "Bidirectional Encoder Representations from Transformers"],
            ["CI", "Confidence Interval"],
            ["IAA", "Inter-Annotator Agreement"],
            ["LLM", "Large Language Model"],
            ["MLM", "Masked Language Modelling"],
            ["NLP", "Natural Language Processing"],
            ["TAPT", "Task-Adaptive Pretraining"],
            ["XLM-R", "XLM-RoBERTa"],
            ["κ", "Cohen's kappa coefficient"],
        ],
        "Abbreviation list.",
    )
    doc.add_page_break()

    # Chapter 1
    doc.add_heading("Chapter 1: Introduction", level=1)
    doc.add_heading("1.1 Research Background", level=2)
    add_para(
        doc,
        "Tourism managers need fast and clear feedback. Online reviews provide this feedback because travellers write about hotels, restaurants, attractions, booking apps, transport, and staff service after their trips. Star ratings show a quick signal, but they do not explain the service problem. A manager still needs to know whether the problem is food, service, cleanliness, value, facility condition, location access, or another issue.",
    )
    add_para(
        doc,
        "Malaysia is a useful setting for this problem. Tourism Malaysia reports 37,961,485 visitor arrivals and RM106.8 billion in tourism receipts for 2024 (Tourism Malaysia, 2024). This large market produces many public reviews. In the dataset collected for this study, the reviews include English, Chinese, Malay, mixed-language, and unknown-language text. This language variety makes the task harder than a clean English-only setting.",
    )
    add_para(
        doc,
        "Recent NLP work shows that transformer models can handle multilingual text better than older sparse-feature models (Conneau et al., 2020; Xu et al., 2022). At the same time, task-adaptive pretraining can make a pretrained model more suitable for a target domain (Gururangan et al., 2020). This study uses these ideas in a practical tourism review pipeline.",
    )

    doc.add_heading("1.2 Research Motivation", level=2)
    add_para(
        doc,
        "The first motivation is practical. Tourism managers cannot manually read thousands of reviews every week. They need a tool that turns review text into structured signals. A useful tool should show sentiment, complaint topic, and suggested management action.",
    )
    add_para(
        doc,
        "The second motivation is methodological. Early experiments showed that a single-label complaint task is too strict for many reviews. A review can complain about food and service in the same sentence. If the gold label allows only one topic, a reasonable second topic is counted as an error. The Round 5 stage therefore moves from single-label complaint classification to multi-label complaint topic identification.",
    )

    doc.add_heading("1.3 Problem Statement", level=2)
    add_para(
        doc,
        "This study addresses four linked problems. First, Malaysian tourism review data in this project is multilingual and sometimes mixed-language. Second, sentiment alone is too broad for operational action. Third, many complaint reviews contain more than one valid topic. Fourth, model claims need statistical validation, because small gains from one seed can be unstable.",
    )

    doc.add_heading("1.4 Research Questions", level=2)
    add_bullets(
        doc,
        [
            "RQ1: How do classical models and multilingual transformers compare on three-class sentiment classification for Malaysian tourism reviews?",
            "RQ2: Can a domain-adapted XLM-R encoder improve complaint-topic classification when compared with a vanilla XLM-R baseline?",
            "RQ3: Does a multi-label complaint-topic formulation better match the real structure of tourism complaints?",
            "RQ4: Does MY-TourXLM-R-ML significantly improve over XLM-R-ML under five-seed and paired-bootstrap evaluation?",
            "RQ5: Can the final models be integrated into a database-backed Streamlit prototype with simple software tests?",
        ],
    )

    doc.add_heading("1.5 Research Objectives", level=2)
    add_bullets(
        doc,
        [
            "RO1: To build and evaluate a multilingual sentiment benchmark from 21,532 Malaysian tourism reviews.",
            "RO2: To construct verified complaint-topic gold data and extend it from a single-label setting to a multi-label setting.",
            "RO3: To propose MY-TourXLM-R and MY-TourXLM-R-ML as domain-adapted multilingual encoders for Malaysian tourism reviews.",
            "RO4: To evaluate the models with macro-F1, micro-F1, samples-F1, subset accuracy, Hamming loss, and paired bootstrap confidence intervals.",
            "RO5: To connect the outputs to a SQLite-backed Streamlit prototype and test the main software functions.",
        ],
    )

    doc.add_heading("1.6 Scope of Study", level=2)
    add_para(
        doc,
        "The study uses public review text from Google Play, Tripadvisor, and Google Reviews. The sentiment task uses 21,532 reviews. The complaint task uses a verified Round 4 pool and a newer Round 5 multi-label extension. The current Round 5 expanded-1500 gold set contains 1,500 final multi-label rows. The current supervised training set contains 2,040 rows, with separate validation, test, and natural audit sets.",
    )
    add_para(
        doc,
        "The implementation scope includes data cleaning, model training, evaluation, a SQLite database, and a Streamlit prototype. The study does not claim a new transformer architecture. It claims a domain-adapted multilingual encoder, a more suitable multi-label task design, and a tested applied prototype.",
    )

    doc.add_heading("1.7 Significance of Study", level=2)
    add_para(
        doc,
        "The study is useful for three reasons. First, it gives a realistic multilingual tourism benchmark for Malaysia. Second, it shows why multi-label modelling is more suitable than single-label modelling for complaint reviews. Third, it connects model outputs to an applied prototype, so the research does not stop at a metric table.",
    )

    # Chapter 2
    doc.add_heading("Chapter 2: Literature Review", level=1)
    doc.add_heading("2.1 Online Tourism Reviews and Tourism NLP", level=2)
    add_para(
        doc,
        "Tourism review text is widely used to study service quality and customer experience. Recent tourism studies use machine learning and transformer models to analyse hotel reviews, Airbnb experiences, and tourism service feedback (Wen et al., 2023; Zhang et al., 2024). These studies show that review text can support decision making, but many studies still focus on sentiment or broad topics.",
    )

    doc.add_heading("2.2 Multilingual Sentiment Analysis", level=2)
    add_para(
        doc,
        "Sentiment analysis assigns a polarity label to text. Cross-lingual sentiment analysis is harder because different languages have different scripts, word order, and ways of expressing emotion. Xu et al. (2022) show that low-resource languages often lack enough labelled sentiment data. This is relevant to the Malay and Chinese parts of this study.",
    )
    add_para(
        doc,
        "Code-mixed text is also difficult. Hashmi et al. (2024) show that multilingual transformers are useful for code-mixed sentiment tasks, but performance still depends on the dataset and label design. This supports the use of mBERT and XLM-R in this study.",
    )

    doc.add_heading("2.3 Transformer Models and Task-Adaptive Pretraining", level=2)
    add_para(
        doc,
        "BERT introduced bidirectional transformer pretraining for many NLP tasks (Devlin et al., 2019). XLM-R extends multilingual masked language modelling to 100 languages and is a strong backbone for cross-lingual NLP (Conneau et al., 2020). Gururangan et al. (2020) show that continued pretraining on task or domain text can improve downstream classification. This study follows that idea by building MY-TourXLM-R from xlm-roberta-base.",
    )

    doc.add_heading("2.4 Multi-label Text Classification", level=2)
    add_para(
        doc,
        "Multi-label classification allows one input to receive more than one label. This is a better match when one review mentions several complaint topics. Recent surveys describe multi-label classification as a standard setting for text data where multiple concepts can appear together (Han et al., 2023). In this study, the multi-label setting is not added for appearance. It is added because the Round 4 error analysis showed many true multi-label complaints.",
    )

    doc.add_heading("2.5 Large Language Model Zero-Shot Baselines", level=2)
    add_para(
        doc,
        "Large language models can be used as zero-shot classifiers through prompts. However, recent evidence shows that smaller fine-tuned models can still outperform zero-shot generative models in text classification (Bucher & Martini, 2024). This study therefore treats LLM zero-shot testing as a useful comparison, not as a replacement for supervised fine-tuning.",
    )

    doc.add_heading("2.6 Statistical Validation and Annotation Quality", level=2)
    add_para(
        doc,
        "NLP results can change across random seeds. Dodge et al. (2019) recommend clearer reporting of experimental results. This study uses five seeds for neural complaint models and paired bootstrap confidence intervals for main comparisons. Annotation quality is also checked through inter-annotator agreement. Cohen's kappa is used for categorical labels (Cohen, 1960), and the interpretation follows Landis and Koch (1977).",
    )

    doc.add_heading("2.7 Research Gap", level=2)
    add_para(
        doc,
        "The literature shows clear progress in tourism review mining, multilingual sentiment analysis, transformer modelling, and evaluation. Five gaps remain for this project. First, there is limited work on Malaysian multilingual tourism reviews with verified labels. Second, many studies report overall accuracy but do not test statistical confidence. Third, sentiment alone does not provide a clear complaint action. Fourth, single-label complaint classification is too narrow for reviews with several issues. Fifth, many studies do not connect the model, database, and prototype in a tested workflow.",
    )
    add_para(
        doc,
        "This study addresses these gaps with a multilingual sentiment benchmark, a verified complaint-topic benchmark, a domain-adapted encoder, a Round 5 multi-label model, paired bootstrap evaluation, and a database-backed Streamlit prototype.",
    )

    # Chapter 3
    doc.add_heading("Chapter 3: Research Methodology", level=1)
    doc.add_heading("3.1 Research Design", level=2)
    add_para(
        doc,
        "The study follows a staged NLP design. First, it builds a sentiment benchmark. Second, it builds a single-label complaint benchmark. Third, it uses the single-label error analysis to motivate the Round 5 multi-label extension. Fourth, it integrates the final model into a Streamlit prototype backed by SQLite.",
    )

    doc.add_heading("3.2 Data Sources", level=2)
    add_table(
        doc,
        ["Source / split", "Rows", "Purpose"],
        [
            ["Google Play", "16,327", "Mobile booking apps and travel-service reviews for sentiment corpus."],
            ["Tripadvisor", "4,994", "Hotel, restaurant, and attraction reviews."],
            ["Google Reviews", "211", "Location-based tourism reviews."],
            ["Full sentiment warehouse", "21,532", "Three-class sentiment classification."],
            ["Sentiment train / val / test", "14,798 / 3,171 / 3,172", "Controlled sentiment evaluation."],
        ],
        "Table 3.1: Sentiment corpus summary.",
    )

    add_table(
        doc,
        ["Round 5 asset", "Rows", "Use"],
        [
            ["Round 5 final gold after expansion", "1,500", "Final multi-label gold rows after adjudication."],
            ["Expanded train split", "2,040", "Training rows for Round 5 expanded-1500 experiments."],
            ["Validation split", "523", "Threshold and checkpoint selection."],
            ["Test split", "528", "Main reported model comparison."],
            ["Natural audit split", "258", "Natural-distribution robustness check."],
        ],
        "Table 3.2: Round 5 complaint-topic data assets.",
    )

    doc.add_heading("3.3 Preprocessing", level=2)
    add_para(
        doc,
        "The preprocessing pipeline removes duplicated rows, empty text, broken markup, and non-review noise. It keeps meaningful multilingual text. The pipeline groups language into English, Chinese, Malay-related, mixed-language, and unknown where needed. For complaint modelling, the labels are food, service, facility_condition, cleanliness, value, location_access, and other.",
    )
    add_para(
        doc,
        "For multi-label training, each row becomes a seven-element binary vector. A value of 1 means the topic is present. A value of 0 means the topic is absent. This lets one review receive several topics.",
    )

    doc.add_heading("3.4 Model Design", level=2)
    add_table(
        doc,
        ["Model", "Role", "Design"],
        [
            ["mBERT", "Sentiment baseline", "bert-base-multilingual-cased with a three-class classifier."],
            ["XLM-R-ML", "Main complaint baseline", "xlm-roberta-base with a sigmoid multi-label head."],
            ["MY-TourXLM-R", "Domain-adapted encoder", "xlm-roberta-base after 30,000 steps of masked language model pretraining."],
            ["MY-TourXLM-R-ML", "Proposed current model", "MY-TourXLM-R encoder with a sigmoid seven-label complaint head."],
        ],
        "Table 3.3: Current model design.",
    )
    add_para(
        doc,
        "MY-TourXLM-R-ML is not a new transformer architecture. The transformer structure remains XLM-R. The improvement is the domain-adapted encoder weights and the multi-label output head. The model uses binary cross-entropy style multi-label learning and per-label thresholds selected on validation data.",
    )

    doc.add_picture(str(fig_arch), width=Inches(6.3))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.style = doc.styles["Caption"]
    p.add_run("Figure 3.1: Current thesis system architecture.").bold = True

    doc.add_heading("3.5 Training and Evaluation", level=2)
    add_para(
        doc,
        "The Round 5 transformer experiments use five seeds: 13, 42, 77, 123, and 3407. The main setting uses max sequence length 192, batch size 16, gradient accumulation 2, learning rate 2e-5, weight decay 0.01, warmup ratio 0.08, dropout 0.2, and early stopping on validation macro-F1. The primary metric is macro-F1. The study also reports micro-F1, samples-F1, subset accuracy, and Hamming loss.",
    )
    add_para(
        doc,
        "The main statistical comparison uses 1000-resample paired bootstrap confidence intervals. A result is reported as statistically secure only when the 95% confidence interval does not cross zero.",
    )

    doc.add_heading("3.6 Database, Prototype, and Testing", level=2)
    add_para(
        doc,
        "The current prototype is `app_upgrade.py`. It runs with `streamlit run app_upgrade.py`. The database is `data/db/reviews.db`. The current demo model is stored in `models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42`. The model manifest identifies it as MY-TourXLM-R-ML for multi-label complaint topic identification.",
    )

    # Chapter 4
    doc.add_heading("Chapter 4: Current Results and Discussion", level=1)
    doc.add_heading("4.1 Sentiment Classification", level=2)
    add_table(
        doc,
        ["Model", "Test macro-F1", "Note"],
        [
            ["TF-IDF + MultinomialNB", "0.5701", "Weak classical baseline."],
            ["TF-IDF + LinearSVC", "0.6384", "Stronger classical baseline."],
            ["XLM-R", "0.7264", "Neural baseline."],
            ["mBERT", "0.7668", "Best sentiment model."],
        ],
        "Table 4.1: Sentiment classification summary.",
    )
    add_para(
        doc,
        "mBERT is the strongest sentiment model in this project. The sentiment task remains useful for the prototype, but the main research contribution is the complaint-topic task.",
    )

    doc.add_heading("4.2 Round 4 Single-label Complaint Result", level=2)
    add_table(
        doc,
        ["Model", "Test macro-F1", "Interpretation"],
        [
            ["XLM-R baseline", "0.6430", "Main single-label baseline."],
            ["MY-TourXLM-R", "0.6549", "Positive trend over XLM-R, but CI crossed zero."],
            ["Hard-voting ensemble", "0.6715", "Best test-only single-label ensemble, not used as final model."],
        ],
        "Table 4.2: Round 4 single-label complaint-topic result.",
    )
    add_para(
        doc,
        "The single-label result showed that task-adaptive pretraining was useful but limited. The gain over XLM-R was positive, but it was not statistically secure. The error analysis then showed the main reason: many reviews contain more than one valid complaint topic. This finding led to the Round 5 multi-label extension.",
    )

    doc.add_heading("4.3 Round 5 Multi-label Complaint Result", level=2)
    add_table(
        doc,
        ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta / note"],
        [
            ["Test macro-F1", f"{summary['xlmr_ml']['test_macro_f1_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['test_macro_f1_mean']:.4f}", "+0.0152 bootstrap mean delta."],
            ["Test micro-F1", f"{summary['xlmr_ml']['test_micro_f1_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['test_micro_f1_mean']:.4f}", "+0.0211 bootstrap mean delta."],
            ["Test samples-F1", f"{summary['xlmr_ml']['test_samples_f1_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['test_samples_f1_mean']:.4f}", "+0.0190 bootstrap mean delta."],
            ["Test subset accuracy", f"{summary['xlmr_ml']['test_subset_accuracy_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['test_subset_accuracy_mean']:.4f}", "+0.0704 bootstrap mean delta."],
            ["Test Hamming loss", f"{summary['xlmr_ml']['test_hamming_loss_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['test_hamming_loss_mean']:.4f}", "-0.0169; lower is better."],
            ["Audit macro-F1", f"{summary['xlmr_ml']['audit_macro_f1_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['audit_macro_f1_mean']:.4f}", "Audit CI crosses zero."],
        ],
        "Table 4.3: Round 5 expanded-1500 multi-label result.",
    )
    add_para(
        doc,
        f"The main Round 5 result is statistically secure on the test split. MY-TourXLM-R-ML improves over XLM-R-ML by a bootstrap mean macro-F1 delta of {boot_test['bootstrap']['macro_f1']['mean_delta']:.4f}. The 95% confidence interval is [{boot_test['bootstrap']['macro_f1']['ci_low']:.4f}, {boot_test['bootstrap']['macro_f1']['ci_high']:.4f}], and all five seeds favour MY-TourXLM-R-ML. This is stronger than the earlier single-label claim because the confidence interval does not cross zero.",
    )
    add_para(
        doc,
        f"The natural audit result is more conservative. MY-TourXLM-R-ML has audit macro-F1 {summary['my_tourxlm_r_ml']['audit_macro_f1_mean']:.4f}. The audit bootstrap mean delta is {boot_audit['bootstrap']['macro_f1']['mean_delta']:.4f}, with 95% CI [{boot_audit['bootstrap']['macro_f1']['ci_low']:.4f}, {boot_audit['bootstrap']['macro_f1']['ci_high']:.4f}]. This means the final model improves the controlled test split and does not show a clear audit collapse.",
    )
    doc.add_picture(str(fig_result), width=Inches(5.8))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.style = doc.styles["Caption"]
    p.add_run("Figure 4.1: Round 5 expanded-1500 multi-label test results.").bold = True

    doc.add_heading("4.4 Database and Prototype Testing", level=2)
    add_table(
        doc,
        ["Check", "Status", "Detail"],
        [
            ["Model artifact", "PASS", "model_state.pt exists; size 1060.75 MB."],
            ["Database tables", "PASS", "Round 5 train, test, audit, gold, and model-summary tables are present."],
            ["Prediction examples", "PASS", "English, Chinese, and Malay-English examples return expected complaint topics."],
            ["Streamlit launch", "PASS", "The upgraded app returns HTTP 200 in smoke testing."],
        ],
        "Table 4.4: Current database and prototype checks.",
    )
    add_left_para(
        doc,
        "The database contains 58 tables. The key Round 5 tables include thesis_round5_expanded1500_train (2,040 rows), thesis_round5_expanded1500_test (528 rows), thesis_round5_expanded1500_audit (258 rows), thesis_round5_expansion_final_gold_1000 (1,000 rows), and thesis_round5_final_gold_500 (500 rows). This makes the prototype reproducible at the data and model level.",
    )

    doc.add_heading("4.5 Discussion", level=2)
    add_para(
        doc,
        "The current thesis story is now clearer than the earlier single-label version. The first result showed that domain-adapted XLM-R helped only slightly in a single-label setting. The error analysis then showed that the task design was too narrow. The Round 5 extension changed the task into multi-label classification and added more adjudicated gold data. After that change, MY-TourXLM-R-ML becomes significantly better than XLM-R-ML on the test split.",
    )
    add_para(
        doc,
        "The result should still be stated carefully. The test split shows a statistically secure gain. The audit split shows no clear collapse, but the audit gain is not statistically secure. Therefore, the main claim should be: MY-TourXLM-R-ML significantly improves over XLM-R-ML on the controlled Round 5 test split, while audit performance remains comparable.",
    )

    doc.add_heading("4.6 Limitations", level=2)
    add_bullets(
        doc,
        [
            "The Round 5 gold set is stronger than the Round 4 single-label set, but it is still not large enough to support very fine subgroup claims.",
            "The audit split is smaller than the test split, so the audit confidence interval remains wide.",
            "The current public release of the review data must follow platform terms and university guidance.",
            "The prototype is a research prototype. It supports demonstration and testing, but it is not yet a production deployment.",
            "The LLM zero-shot results used in earlier experiments were accessed through a third-party gateway. They should be treated as supporting evidence, not as the main reproducible benchmark.",
        ],
    )

    # Chapter 5
    doc.add_heading("Chapter 5: Work Plan and Supervisor Discussion Points", level=1)
    add_para(
        doc,
        "The project now has a complete P1 research base. The data warehouse, sentiment benchmark, single-label complaint benchmark, Round 5 multi-label extension, main model, database, and Streamlit prototype are in place. The next work should focus on writing quality, data release decisions, and stronger validation.",
    )
    add_table(
        doc,
        ["Work item", "Purpose", "Priority"],
        [
            ["Supervisor review of Round 5 framing", "Confirm that the final thesis should use MY-TourXLM-R-ML as the main complaint model.", "High"],
            ["Thesis writing cleanup", "Turn current P1 into Chapter 1-3 and keep Round 5 results for Chapter 4.", "High"],
            ["Data and model release check", "Check platform terms before public release of data, codebook, and checkpoint.", "High"],
            ["Optional extra annotation", "Add more multi-label gold rows if time allows.", "Medium"],
            ["Prototype user feedback", "Ask several target users to test dashboard clarity and usefulness.", "Medium"],
        ],
        "Table 5.1: Remaining work plan.",
    )
    add_para(
        doc,
        "The main supervisor discussion point is whether the thesis should now freeze the Round 5 expanded-1500 model as the final model. The technical recommendation is yes. It is the first version where the proposed model has a statistically secure test-set gain over its direct baseline.",
    )

    # References
    doc.add_section(WD_SECTION.NEW_PAGE)
    doc.add_heading("References", level=1)
    references = [
        "Bucher, M. J. J., & Martini, M. (2024). Fine-tuned 'small' LLMs (still) significantly outperform zero-shot generative AI models in text classification. arXiv. https://doi.org/10.48550/arXiv.2406.08660",
        "Cohen, J. (1960). A coefficient of agreement for nominal scales. Educational and Psychological Measurement, 20(1), 37-46. https://doi.org/10.1177/001316446002000104",
        "Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzman, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, 8440-8451. https://doi.org/10.18653/v1/2020.acl-main.747",
        "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. Proceedings of NAACL-HLT 2019, 4171-4186. https://doi.org/10.18653/v1/N19-1423",
        "Dodge, J., Gururangan, S., Card, D., Schwartz, R., & Smith, N. A. (2019). Show your work: Improved reporting of experimental results. Proceedings of EMNLP-IJCNLP 2019, 2185-2194. https://doi.org/10.18653/v1/D19-1224",
        "Gururangan, S., Marasovic, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). Don't stop pretraining: Adapt language models to domains and tasks. Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, 8342-8360. https://doi.org/10.18653/v1/2020.acl-main.740",
        "Han, Y., Chen, J., Wang, Z., & Liu, H. (2023). A survey of multi-label classification based on supervised and semi-supervised learning. International Journal of Machine Learning and Cybernetics, 14, 697-724. https://doi.org/10.1007/s13042-022-01658-9",
        "Hashmi, E., Yildirim-Yayilgan, S., & Shaikh, S. (2024). Augmenting sentiment prediction capabilities for code-mixed tweets with multilingual transformers. Social Network Analysis and Mining, 14, Article 86. https://doi.org/10.1007/s13278-024-01245-6",
        "Hua, Y. C., Denny, P., Wicker, J., & Taskova, K. (2024). A systematic review of aspect-based sentiment analysis: Domains, methods, and trends. Artificial Intelligence Review, 57, Article 296. https://doi.org/10.1007/s10462-024-10906-z",
        "Krippendorff, K. (2019). Content analysis: An introduction to its methodology (4th ed.). SAGE Publications.",
        "Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. Biometrics, 33(1), 159-174. https://doi.org/10.2307/2529310",
        "Tourism Malaysia. (2024). Malaysia tourism key performance indicators 2024. Malaysia Tourism Data Portal. https://data.tourism.gov.my/frontend/pdf/2024/publications/kpi/kpi_2024.pdf",
        "Wen, Y., Liang, Y., & Zhu, X. (2023). Sentiment analysis of hotel online reviews using the BERT model and ERNIE model: Data from China. PLOS ONE, 18(3), Article e0275382. https://doi.org/10.1371/journal.pone.0275382",
        "Xu, Y., Cao, H., Du, W., & Wang, W. (2022). A survey of cross-lingual sentiment analysis: Methodologies, models and evaluations. Data Science and Engineering, 7, 279-299. https://doi.org/10.1007/s41019-022-00187-3",
        "Zhang, H., Liu, R., & Egger, R. (2024). Unlocking uniqueness: Analyzing online reviews of Airbnb Experiences using BERT-based models. Journal of Travel Research, 63(7), 1688-1708. https://doi.org/10.1177/00472875231197381",
    ]
    for ref in references:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Cm(1.27)
        p.paragraph_format.first_line_indent = Cm(-1.27)
        p.paragraph_format.line_spacing = 1.5

    doc.add_page_break()
    doc.add_heading("Appendix A: Current Model and Demo Paths", level=1)
    add_para(doc, f"Current model name: {model_manifest['model_name']}.")
    add_para(doc, f"Current model directory: {model_manifest['model_dir']}.")
    add_para(doc, "Demo command: streamlit run app_upgrade.py.")
    add_para(doc, "Database path: data/db/reviews.db.")

    doc.add_heading("Appendix B: Complaint Topic Labels", level=1)
    add_bullets(doc, ["food", "service", "facility_condition", "cleanliness", "value", "location_access", "other"])

    doc.save(OUT_DOCX)
    print(OUT_DOCX)


if __name__ == "__main__":
    build_doc()
