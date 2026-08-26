from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "thesis_drafts"
MD_PATH = OUT_DIR / "YANG_JIONG_P1_FINAL_PRESENTATION_SCRIPT_WITH_MODEL_DEMO_2026-07-02.md"
DOCX_PATH = OUT_DIR / "YANG_JIONG_P1_FINAL_PRESENTATION_SCRIPT_WITH_MODEL_DEMO_2026-07-02.docx"


slides = [
    (
        "Slide 1 - Cover",
        "Good morning, Dr. Uzair and panel members. My name is Yang Jiong. My P1 project is titled "
        "'Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews.' "
        "This study focuses on applied AI for tourism review intelligence. The goal is not only to classify whether a review is positive or negative, "
        "but also to identify the specific complaint topics that tourism managers can act on.",
    ),
    (
        "Slide 2 - Research Introduction",
        "Online tourism reviews are an important source of service feedback. In Malaysia, tourism is economically important, with 37.96 million foreign visitors "
        "and RM106.8 billion in foreign visitor expenditure in 2024. However, managers cannot manually read thousands of reviews across platforms and languages. "
        "The collected dataset contains 21,532 reviews from Google Play, Tripadvisor, and Google Reviews. These reviews include English, Chinese, Malay, and code-mixed text. "
        "This creates a practical need for multilingual NLP.",
    ),
    (
        "Slide 3 - Research Problem",
        "The thesis is motivated by three main research problems. First, the input is multilingual, so an English-only method is not enough. "
        "Second, sentiment alone is not actionable. A negative label does not tell whether the problem is food, service, cleanliness, value, or location access. "
        "Third, many real reviews contain more than one complaint topic. A single-label setting can hide valid secondary complaints. "
        "Statistical validation is treated as a cross-cutting requirement across these problems.",
    ),
    (
        "Slide 4 - Research Questions",
        "The three research questions follow directly from the three problems. RQ1 asks how TF-IDF, mBERT, and XLM-R compare on three-class sentiment classification. "
        "RQ2 asks whether task-adaptive pretraining on Malaysian tourism text improves complaint topic classification. "
        "RQ3 asks whether extending the complaint task to a multi-label formulation improves over a direct XLM-R-ML baseline.",
    ),
    (
        "Slide 5 - Research Objectives and Alignment",
        "The research objectives are matched to the research questions. RO1 builds the multilingual sentiment benchmark and compares classical and transformer baselines. "
        "RO2 builds a 150,000-sentence Malaysian tourism corpus and trains MY-TourXLM-R through task-adaptive pretraining. "
        "RO3 extends complaint identification to multi-label prediction and evaluates MY-TourXLM-R-ML under controlled and audit splits. "
        "This slide is important because it shows that the study has a clear problem-question-objective-method chain.",
    ),
    (
        "Slide 6 - Literature Review 1",
        "Nawawi et al. (2024) is useful because it is close to my domain. It studies Southeast Asian tourism reviews using aspect-based sentiment analysis. "
        "Its strength is that it shows service-level signals can be extracted from tourism reviews. "
        "However, it does not provide a controlled trilingual Malaysian benchmark, a verified complaint-topic gold set, or multi-seed statistical testing. "
        "This helps justify my dataset and evaluation design.",
    ),
    (
        "Slide 7 - Literature Review 2",
        "Jin and Aletras (2020) is important because it studies complaint identification with transformer networks. "
        "It shows that pretrained transformers can improve complaint detection. "
        "However, their setting is English social media and mainly binary or single-label complaint identification. "
        "My study extends this direction to multilingual Malaysian tourism reviews and multi-label complaint topics.",
    ),
    (
        "Slide 8 - Literature Review 3",
        "Gururangan et al. (2020) provides the methodological basis for continued pretraining. "
        "Their work shows that language models can benefit from domain-adaptive and task-adaptive pretraining. "
        "My study applies this idea to Malaysian tourism reviews by continuing masked language model pretraining on a language-balanced tourism corpus.",
    ),
    (
        "Slide 9 - Literature Synthesis and Research Gap",
        "The research gap is not only model accuracy. It is a combination of benchmark, task design, and validation. "
        "Existing tourism NLP studies often focus on sentiment or unsupervised topics. "
        "There is limited work on a verified Malaysian multilingual complaint benchmark, especially with multi-label complaint topics and statistical validation. "
        "This study addresses that gap.",
    ),
    (
        "Slide 10 - Research Design and Methodology Overview",
        "The methodology connects task definition, model comparison, statistical validation, and prototype deployment. "
        "The study starts from the task gap: sentiment alone is not enough. Then it compares baselines, adapts XLM-R through tourism pretraining, and evaluates with five seeds, paired bootstrap confidence intervals, IAA, error analysis, and an audit split. "
        "The Streamlit and SQLite prototype shows how the output can be used in a working review intelligence system.",
    ),
    (
        "Slide 11 - End-to-End Workflow",
        "This workflow shows the full pipeline. First, public reviews are collected and verified. Second, sentiment and complaint models are trained and compared. "
        "Third, the evaluation is done on controlled test and natural audit splits. Finally, the trained outputs are integrated into a prototype. "
        "The main point is that this is not only a model experiment. It is a complete applied AI workflow.",
    ),
    (
        "Slide 12 - Method Justifications",
        "Each method is selected for a reason. TF-IDF gives a classical baseline. mBERT and XLM-R give multilingual transformer baselines. "
        "MY-TourXLM-R tests whether tourism-specific pretraining helps. The sigmoid multi-label head is used because one review may contain multiple complaint topics. "
        "Five seeds and paired bootstrap confidence intervals prevent overclaiming from one random seed or one split.",
    ),
    (
        "Slide 13 - Datasets and Procedure",
        "The data source-level warehouse contains 21,532 reviews. The Round 4 verified complaint pool contains 4,787 rows, and the complaint modelling subset contains 2,886 rows. "
        "Round 5 adds 1,500 adjudicated rows to support the multi-label extension. "
        "The preprocessing includes text cleaning, deduplication, language grouping, train-validation-test split, and a separate natural audit set. "
        "For complaint modelling, the seven labels are food, service, facility condition, cleanliness, value, location access, and other.",
    ),
    (
        "Slide 14 - Preliminary Feasibility Results",
        "This is the main preliminary P1 result. The direct baseline is XLM-R-ML, and the proposed candidate is MY-TourXLM-R-ML. "
        "On the controlled test split, XLM-R-ML reaches 0.6032 macro-F1, while MY-TourXLM-R-ML reaches 0.6188. "
        "The gain is 0.0156, the 95 percent paired bootstrap confidence interval is [0.0026, 0.0294], and all five seeds favour MY-TourXLM-R-ML. "
        "This means the controlled-test improvement is statistically supported. "
        "However, the natural audit gain is almost zero, so I do not claim significant audit improvement. I report the audit result as comparable performance and treat external generalisation as future work.",
    ),
    (
        "Slide 15 - Conclusion",
        "To conclude, the study contributes a multilingual sentiment benchmark, a domain-adapted encoder, a multi-label complaint model, and a working research prototype. "
        "RO1 shows that plain mBERT is strongest for three-class sentiment, with macro-F1 of 0.7668. "
        "RO2 produces MY-TourXLM-R through 30,000-step task-adaptive pretraining. "
        "RO3 shows that MY-TourXLM-R-ML improves the controlled multi-label complaint result over XLM-R-ML. "
        "The main limitation is that natural audit improvement is not yet significant.",
    ),
    (
        "Slide 16 - Model Name and Prototype Snapshot",
        "This slide explains the model name once. MY means Malaysian context. Tour means tourism review domain. XLM-R means the XLM-RoBERTa multilingual encoder. ML means multi-label output. "
        "So MY-TourXLM-R-ML means a Malaysian tourism-adapted XLM-R model for multi-label complaint topic identification. "
        "The screenshot shows the prototype interface. It is a deployment view, while the P1 statistical claim remains based on the Round 5 controlled-test result.",
    ),
    (
        "Slide 17 - References",
        "These are the key references used in the presentation. The full APA 7 reference list is provided in the P1 report. "
        "Thank you. I am ready to answer questions.",
    ),
]


qa = [
    (
        "If the panel asks: Did your model improve?",
        "Yes, but the claim is specific. MY-TourXLM-R-ML improves controlled multi-label complaint topic classification over XLM-R-ML. "
        "The test macro-F1 increases from 0.6032 to 0.6188, with a 95 percent confidence interval of [0.0026, 0.0294]. "
        "For the natural audit split, I report comparable performance rather than significant improvement.",
    ),
    (
        "If the panel asks: Why is the audit result not significantly improved?",
        "The audit split has a more natural distribution, so it is harder and may contain different language, domain, and label proportions. "
        "This means the model direction is supported on the controlled test split, but external robustness still needs more work.",
    ),
    (
        "If the panel asks: Why not use a new Transformer architecture?",
        "The identified bottleneck is not mainly architecture novelty. It is task definition, multilingual data quality, multi-label labels, and reliable evaluation. "
        "Therefore, the study keeps the XLM-R architecture and tests whether domain adaptation plus multi-label formulation improves the task.",
    ),
    (
        "If the panel asks: Where is the data processing evidence?",
        "I would show master_all_raw.csv as the 21,532-row raw warehouse, then dashboard_dataset.csv or dataset_master.csv for cleaned text, language groups, sentiment labels, and splits. "
        "For complaint modelling, I would show the Round 5 train, validation, test, and audit files with complete multi-label sets and seven binary label columns.",
    ),
]


def write_markdown():
    lines = [
        "# YANG JIONG P1 10-Minute Presentation Script",
        "",
        "Version: synced with `YANG_JIONG_P1_FINAL_PRESENTATION_WITH_MODEL_DEMO_READABILITY_2026-06-27.pptx`.",
        "",
        "## Slide-by-slide script",
        "",
    ]
    for title, text in slides:
        lines.extend([f"### {title}", text, ""])
    lines.extend(["## Short Q&A defence lines", ""])
    for q, a in qa:
        lines.extend([f"### {q}", a, ""])
    MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def write_docx():
    doc = Document()
    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"].font.size = Pt(12)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("YANG JIONG P1 10-Minute Presentation Script")
    run.bold = True
    run.font.size = Pt(16)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("Synced with the 17-slide model-demo readability PPT version").italic = True

    doc.add_paragraph()
    doc.add_heading("Slide-by-slide script", level=1)
    for title_text, body in slides:
        doc.add_heading(title_text, level=2)
        p = doc.add_paragraph(body)
        p.paragraph_format.space_after = Pt(8)

    doc.add_heading("Short Q&A defence lines", level=1)
    for q, a in qa:
        doc.add_heading(q, level=2)
        p = doc.add_paragraph(a)
        p.paragraph_format.space_after = Pt(8)

    doc.save(DOCX_PATH)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_markdown()
    write_docx()
    print(MD_PATH)
    print(DOCX_PATH)


if __name__ == "__main__":
    main()
