from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "thesis_drafts"
MD_PATH = OUT_DIR / "YANG_JIONG_P1_FINAL_PRESENTATION_SCRIPT_P1_OPENING_NO_DEMO_2026-07-02.md"
DOCX_PATH = OUT_DIR / "YANG_JIONG_P1_FINAL_PRESENTATION_SCRIPT_P1_OPENING_NO_DEMO_2026-07-02.docx"


slides = [
    ("Slide 1 - Cover", "Good morning, Dr. Uzair and panel members. My name is Yang Jiong. My P1 project is titled 'Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews.' This presentation focuses on the research problem, objectives, literature gap, methodology, and preliminary feasibility result."),
    ("Slide 2 - Research Introduction", "Online tourism reviews are an important source of service feedback. In Malaysia, tourism is economically important, with 37.96 million foreign visitors and RM106.8 billion in foreign visitor expenditure in 2024. However, managers cannot manually read thousands of reviews across platforms and languages. The collected dataset contains 21,532 reviews from Google Play, Tripadvisor, and Google Reviews, including English, Chinese, Malay, and code-mixed text."),
    ("Slide 3 - Research Problem", "This study is motivated by three research problems. First, the review input is multilingual. Second, sentiment alone is not actionable because a negative label does not show whether the issue is food, service, cleanliness, value, or access. Third, many reviews contain more than one complaint topic, so a single-label task can hide valid secondary complaints. Statistical validation runs across all three problems."),
    ("Slide 4 - Research Questions", "The research questions follow from these three problems. RQ1 compares classical and multilingual transformer models for sentiment classification. RQ2 tests whether task-adaptive pretraining on Malaysian tourism text improves complaint topic classification. RQ3 tests whether a multi-label formulation improves over a direct XLM-R-ML baseline."),
    ("Slide 5 - Research Objectives and Alignment", "The objectives are matched to the research questions. RO1 builds the multilingual sentiment benchmark and compares TF-IDF, mBERT, and XLM-R. RO2 builds a 150,000-sentence tourism corpus and trains MY-TourXLM-R through task-adaptive pretraining. RO3 extends complaint identification to multi-label prediction and evaluates MY-TourXLM-R-ML under controlled and audit splits."),
    ("Slide 6 - Literature Review 1", "Nawawi et al. (2024) is close to my domain because it studies Southeast Asian tourism reviews. It shows that service-level signals can be extracted from tourism reviews. However, it does not provide a controlled trilingual Malaysian benchmark, a verified complaint-topic gold set, or multi-seed statistical comparison. This helps justify my benchmark design."),
    ("Slide 7 - Literature Review 2", "Jin and Aletras (2020) is important because it studies complaint identification with transformer networks. It supports using pretrained transformers for complaint detection. However, its setting is English social media and mainly binary or single-label complaint identification. My study extends this line to multilingual Malaysian tourism reviews and multi-label complaint topics."),
    ("Slide 8 - Literature Review 3", "Gururangan et al. (2020) provides the methodological basis for continued pretraining. Their work shows that language models can benefit from domain-adaptive and task-adaptive pretraining. My study applies this idea to Malaysian tourism reviews by continuing masked language model pretraining on a language-balanced tourism corpus."),
    ("Slide 9 - Literature Synthesis and Research Gap", "The research gap is not only about model accuracy. It is a combination of benchmark, task design, and validation. Existing tourism NLP studies often focus on sentiment or unsupervised topics. There is limited work on a verified Malaysian multilingual complaint benchmark, especially with multi-label complaint topics and statistical validation."),
    ("Slide 10 - Research Design and Methodology Overview", "The methodology connects task definition, model comparison, statistical validation, and applied planning. The study starts from the task gap, compares baselines, adapts XLM-R through tourism pretraining, and evaluates with five seeds, paired bootstrap confidence intervals, IAA, error analysis, and an audit split. The prototype is part of the later applied output, but this P1 presentation focuses on the research design."),
    ("Slide 11 - End-to-End Workflow", "The workflow moves from public reviews to statistically checked complaint intelligence. First, public reviews are collected and verified. Second, sentiment and complaint models are trained and compared. Third, evaluation is done on controlled test and natural audit splits. The key point is that the study is designed as a complete applied AI workflow, not only a single model run."),
    ("Slide 12 - Method Justifications", "Each method is selected for a reason. TF-IDF gives a classical baseline. mBERT and XLM-R give multilingual transformer baselines. MY-TourXLM-R tests whether tourism-specific continued pretraining helps. The sigmoid multi-label head is used because one review may contain multiple complaint topics. Five seeds and paired bootstrap confidence intervals reduce overclaiming."),
    ("Slide 13 - Datasets and Procedure", "The source-level warehouse contains 21,532 reviews. The Round 4 verified complaint pool contains 4,787 rows, and the complaint modelling subset contains 2,886 rows. Round 5 adds 1,500 adjudicated rows to support the multi-label extension. Preprocessing includes text cleaning, deduplication, language grouping, fixed train, validation, test splits, and a separate natural audit set."),
    ("Slide 14 - Preliminary Feasibility Results", "This is the main preliminary P1 result. The direct baseline is XLM-R-ML, and the proposed candidate is MY-TourXLM-R-ML. On the controlled test split, XLM-R-ML reaches 0.6032 macro-F1, while MY-TourXLM-R-ML reaches 0.6188. The gain is 0.0156, the paired bootstrap 95 percent confidence interval is [0.0026, 0.0294], and all five seeds favour MY-TourXLM-R-ML. The audit gain is almost zero, so I report audit performance as comparable rather than significantly improved."),
    ("Slide 15 - Conclusion", "To conclude, the study contributes a multilingual sentiment benchmark, a domain-adapted encoder, a multi-label complaint model candidate, and a clear research design for applied tourism review intelligence. The strongest P1 claim is the controlled-test improvement of MY-TourXLM-R-ML over XLM-R-ML. The main limitation is that natural audit improvement is not yet significant, so external generalisation remains a key direction for P2."),
    ("Slide 16 - Model Name Clarification", "This slide explains the proposed model name once. MY means Malaysian context. Tour means tourism review domain. XLM-R means the XLM-RoBERTa multilingual encoder. ML means multi-label output. In simple terms, the model keeps the XLM-R architecture, adapts the encoder to Malaysian tourism text, and predicts more than one complaint topic when a review contains several issues. I reserve the live system demonstration for later stages, because P1 is focused on the research plan and preliminary evidence."),
    ("Slide 17 - References", "These are the key references used in the presentation. The full APA 7 reference list is provided in the P1 report. Thank you. I am ready to answer questions."),
]


qa = [
    ("If asked why no live demo is shown", "This is a P1 proposal presentation. The assessment focuses on research problem, objectives, literature review, and methodology. The prototype is part of the later applied output, so I only mention it as planned integration rather than demonstrate it here."),
    ("If asked whether the model improved", "Yes, the specific claim is that MY-TourXLM-R-ML improves controlled multi-label complaint classification over XLM-R-ML. The macro-F1 improves from 0.6032 to 0.6188 with a 95 percent confidence interval of [0.0026, 0.0294]. The natural audit split shows comparable performance, not significant improvement."),
    ("If asked where the data processing evidence is", "I can show master_all_raw.csv for the 21,532-row raw warehouse, dashboard_dataset.csv or dataset_master.csv for cleaned text, language groups, sentiment labels, and splits, and the Round 5 split files for multi-label complaint topics and seven binary label columns."),
    ("If asked what P2 should improve", "P2 should focus on robustness under natural review distributions, label quality, low-resource language coverage, and external audit-like evaluation, rather than only adding model complexity."),
]


def write_markdown():
    lines = [
        "# YANG JIONG P1 10-Minute Presentation Script",
        "",
        "Version: no-demo P1 opening version, synced with `YANG_JIONG_P1_FINAL_PRESENTATION_P1_OPENING_NO_DEMO_2026-07-02.pptx`.",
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
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(12)
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("YANG JIONG P1 10-Minute Presentation Script")
    run.bold = True
    run.font.size = Pt(16)
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run("No-demo P1 opening version").italic = True

    doc.add_heading("Slide-by-slide script", level=1)
    for title_text, body in slides:
        doc.add_heading(title_text, level=2)
        doc.add_paragraph(body)

    doc.add_heading("Short Q&A defence lines", level=1)
    for q, a in qa:
        doc.add_heading(q, level=2)
        doc.add_paragraph(a)

    doc.save(DOCX_PATH)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_markdown()
    write_docx()
    print(MD_PATH)
    print(DOCX_PATH)


if __name__ == "__main__":
    main()
