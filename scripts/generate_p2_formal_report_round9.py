"""Generate the formal P2 thesis report draft with Round 9 results.

This script creates a new Word file. It does not overwrite the P1 document.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(
    r"D:\下载软件\微信\xwechat_files\wxid_ymueevx6ugxh22_96d8\msg\file\2026-04\thesis-amp-dissertation-ms-word-template-2017_Updated 10082024.docx"
)
P1_DOC = ROOT / "YANG_JIONG_P1_final.docx"
OUT_DOCX = ROOT / "thesis_drafts" / "YANG_JIONG_P2_formal_report_round9_2026-05-16.docx"
OUT_MD = ROOT / "docs" / "YANG_JIONG_P2_formal_report_round9_2026-05-16.md"

BOOT_DIR = ROOT / "results" / "round9_targeted_eval_outputs" / "round9_targeted_eval_5seed_len256_ep12_per_label"
DIAG_DIR = ROOT / "results" / "round9_targeted_eval_diagnostics"
CAL_DIR = ROOT / "results" / "round9_decision_rule_calibration"
USER_DIR = ROOT / "results" / "round9_user_study"
ROUND10_DIR = ROOT / "results" / "round10_new_audit_like_eval"


def clear_document(document: Document) -> None:
    body = document._element.body
    for child in list(body):
        if child.tag.endswith("sectPr"):
            continue
        body.remove(child)


def set_styles(document: Document) -> None:
    for style_name in ["Normal", "Heading 1", "Heading 2", "Heading 3", "Title"]:
        if style_name in document.styles:
            style = document.styles[style_name]
            style.font.name = "Times New Roman"
            if style_name == "Normal":
                style.font.size = Pt(12)
    for section in document.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1)


def add_center(document: Document, text: str, size: int = 12, bold: bool = False) -> None:
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold


def add_para(document: Document, text: str = "") -> None:
    p = document.add_paragraph(text)
    p.paragraph_format.line_spacing = 1.5


def add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        p = document.add_paragraph(item, style="List Bullet")
        p.paragraph_format.line_spacing = 1.2


def add_table(document: Document, headers: list[str], rows: list[list[object]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = str(header)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)


def add_caption(document: Document, text: str) -> None:
    p = document.add_paragraph(text)
    p.paragraph_format.line_spacing = 1.0
    for run in p.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(11)
        run.bold = True


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def ci_text(obj: dict) -> str:
    return f"[{fmt(obj['ci_low'])}, {fmt(obj['ci_high'])}]"


def metric_row(name: str, point: dict, boot: dict) -> list[str]:
    return [
        name,
        fmt(point["model_a"]),
        fmt(point["model_b"]),
        fmt(point["delta_model_b_minus_model_a"]),
        ci_text(boot),
    ]


def table_to_md(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def get_references_from_p1() -> list[str]:
    if not P1_DOC.exists():
        return []
    doc = Document(P1_DOC)
    refs: list[str] = []
    in_refs = False
    for para in doc.paragraphs:
        text = para.text.strip()
        if text == "References":
            in_refs = True
            continue
        if in_refs and text.startswith("List of Publications"):
            break
        if in_refs and text:
            refs.append(text)
    return refs


def build_tables() -> dict[str, list[list[str]]]:
    test = load_json(BOOT_DIR / "bootstrap_my_vs_xlmr_test.json")
    audit = load_json(BOOT_DIR / "bootstrap_my_vs_xlmr_natural_audit.json")
    label_diag = pd.read_csv(DIAG_DIR / "round9_by_label_5seed_mean.csv")
    lang_delta = pd.read_csv(DIAG_DIR / "round9_by_language_delta.csv")
    domain_delta = pd.read_csv(DIAG_DIR / "round9_by_domain_delta.csv")
    cal_summary = pd.read_csv(CAL_DIR / "round9_decision_rule_summary.csv")
    likert = pd.read_csv(USER_DIR / "round9_user_study_likert_summary.csv")
    task_scores = pd.read_csv(USER_DIR / "round9_user_study_task_score_summary.csv")
    round10_report = load_json(ROUND10_DIR / "round10_new_audit_like_eval_report.json")
    round10_label = pd.read_csv(ROUND10_DIR / "round10_new_audit_like_per_label.csv")
    round10_platform = pd.read_csv(ROUND10_DIR / "round10_new_audit_like_by_platform.csv")
    round10_language = pd.read_csv(ROUND10_DIR / "round10_new_audit_like_by_language.csv")

    test_rows = [
        metric_row("Macro F1", test["point_estimates"]["macro_f1"], test["bootstrap"]["macro_f1"]),
        metric_row("Micro F1", test["point_estimates"]["micro_f1"], test["bootstrap"]["micro_f1"]),
        metric_row("Samples F1", test["point_estimates"]["samples_f1"], test["bootstrap"]["samples_f1"]),
        metric_row("Subset accuracy", test["point_estimates"]["subset_accuracy"], test["bootstrap"]["subset_accuracy"]),
        metric_row("Hamming loss", test["point_estimates"]["hamming_loss"], test["bootstrap"]["hamming_loss"]),
    ]
    audit_rows = [
        metric_row("Macro F1", audit["point_estimates"]["macro_f1"], audit["bootstrap"]["macro_f1"]),
        metric_row("Micro F1", audit["point_estimates"]["micro_f1"], audit["bootstrap"]["micro_f1"]),
        metric_row("Samples F1", audit["point_estimates"]["samples_f1"], audit["bootstrap"]["samples_f1"]),
        metric_row("Subset accuracy", audit["point_estimates"]["subset_accuracy"], audit["bootstrap"]["subset_accuracy"]),
        metric_row("Hamming loss", audit["point_estimates"]["hamming_loss"], audit["bootstrap"]["hamming_loss"]),
    ]
    weak_rows = (
        label_diag[
            (label_diag["model"] == "my_tourxlm_r_ml")
            & (label_diag["split"].isin(["test", "natural_audit"]))
            & (label_diag["label"].isin(["other", "location_access"]))
        ][["split", "label", "precision", "recall", "f1", "support", "pred_count"]]
        .round(4)
        .astype(str)
        .values.tolist()
    )
    lang_rows = (
        lang_delta[["split", "lang_group_final", "n_my", "macro_f1_my", "macro_f1_xlmr", "macro_f1_delta_my_minus_xlmr"]]
        .round(4)
        .astype(str)
        .values.tolist()
    )
    domain_rows = (
        domain_delta[["split", "domain", "n_my", "macro_f1_my", "macro_f1_xlmr", "macro_f1_delta_my_minus_xlmr"]]
        .round(4)
        .astype(str)
        .values.tolist()
    )
    current = cal_summary[(cal_summary["strategy"] == "current")]
    calibrated = cal_summary[(cal_summary["strategy"] == "all_label_coordinate_macro_plus_rules")]
    cal_rows = []
    for split in ["val", "test", "natural_audit"]:
        cur = current[current["split"] == split].iloc[0]
        cal = calibrated[calibrated["split"] == split].iloc[0]
        cal_rows.append(
            [
                split,
                fmt(float(cur["macro_f1"])),
                fmt(float(cal["macro_f1"])),
                fmt(float(cal["macro_f1"] - cur["macro_f1"])),
                fmt(float(cur["subset_accuracy"])),
                fmt(float(cal["subset_accuracy"])),
            ]
        )
    user_rows = likert.astype(str).values.tolist()
    task_rows = task_scores.astype(str).values.tolist()
    round10_metric_rows = [
        ["Rows", str(round10_report["n"])],
        ["Macro F1", fmt(float(round10_report["metrics"]["macro_f1"]))],
        ["Supported-label macro F1", fmt(float(round10_report["supported_label_macro_f1"]))],
        ["Micro F1", fmt(float(round10_report["metrics"]["micro_f1"]))],
        ["Samples F1", fmt(float(round10_report["metrics"]["samples_f1"]))],
        ["Subset accuracy", fmt(float(round10_report["metrics"]["subset_accuracy"]))],
        ["Hamming loss", fmt(float(round10_report["metrics"]["hamming_loss"]))],
    ]
    round10_label_rows = (
        round10_label[["label", "support", "predicted", "precision", "recall", "f1"]]
        .round(4)
        .astype(str)
        .values.tolist()
    )
    round10_platform_rows = (
        round10_platform[["platform", "n", "macro_f1", "micro_f1", "samples_f1", "subset_accuracy", "hamming_loss"]]
        .round(4)
        .astype(str)
        .values.tolist()
    )
    round10_language_rows = (
        round10_language[["lang_group_final", "n", "macro_f1", "micro_f1", "samples_f1", "subset_accuracy", "hamming_loss"]]
        .round(4)
        .astype(str)
        .values.tolist()
    )
    return {
        "test": test_rows,
        "audit": audit_rows,
        "weak": weak_rows,
        "language": lang_rows,
        "domain": domain_rows,
        "calibration": cal_rows,
        "user": user_rows,
        "task": task_rows,
        "round10_metrics": round10_metric_rows,
        "round10_labels": round10_label_rows,
        "round10_platform": round10_platform_rows,
        "round10_language": round10_language_rows,
    }


def add_front_matter(document: Document) -> None:
    add_center(document, "MULTILINGUAL SENTIMENT ANALYSIS AND MULTI-LABEL COMPLAINT TOPIC IDENTIFICATION IN MALAYSIAN TOURISM REVIEWS", 14, True)
    document.add_paragraph()
    add_center(document, "YANG JIONG", 12, True)
    document.add_paragraph()
    add_center(document, "Research Project Report", 12, False)
    add_center(document, "Master of Artificial Intelligence", 12, False)
    add_center(document, "Supervisor: [Supervisor Name]", 12, False)
    add_center(document, "Universiti Malaya", 12, False)
    add_center(document, "2026", 12, False)
    document.add_page_break()

    document.add_heading("Declaration", level=1)
    add_para(document, "I declare that this research project report is based on my own work, except where quotations, citations, or references have been clearly acknowledged. This draft is prepared for supervisor review and will be revised according to faculty requirements before final submission.")
    document.add_page_break()

    document.add_heading("Abstract", level=1)
    add_para(
        document,
        "This study investigates multilingual sentiment analysis and multi-label complaint topic identification in Malaysian tourism reviews. The study uses 21,532 tourism-related reviews from Google Play, Tripadvisor, and Google Reviews. It first evaluates three-class sentiment classification and then focuses on seven-class complaint topic identification. The final P2 model is MY-TourXLM-R-ML, a multi-label extension of the Malaysian tourism adapted XLM-R encoder. Round 9 targeted label repair is used as the current main result. On the controlled test split, MY-TourXLM-R-ML significantly outperforms XLM-R-ML with macro F1 of 0.6877 compared with 0.6728. The paired bootstrap 95% confidence interval for the macro F1 difference is [0.0030, 0.0263], and the proposed model wins in all five seeds. On the natural audit split, macro F1 remains tied, but subset accuracy and hamming loss improve significantly. A diagnostic analysis shows that the main remaining difficulties are the broad other label, over-prediction of location access complaints, weaker Chinese rows, and weaker attraction rows. A small user study also supports the applied value of the Streamlit prototype. The study contributes a multilingual tourism review benchmark, a domain adapted multilingual encoder, a multi-label complaint topic model, a statistically validated evaluation process, and a tested applied prototype."
    )
    add_para(document, "Keywords: multilingual NLP, tourism reviews, complaint topic identification, multi-label classification, MY-TourXLM-R, paired bootstrap, Streamlit prototype")

    document.add_heading("Abstrak", level=1)
    add_para(
        document,
        "Kajian ini menilai analisis sentimen pelbagai bahasa dan pengenalpastian topik aduan pelbagai label dalam ulasan pelancongan Malaysia. Data kajian merangkumi 21,532 ulasan daripada Google Play, Tripadvisor, dan Google Reviews. Kajian ini menilai klasifikasi sentimen tiga kelas dan kemudian memberi tumpuan kepada pengenalpastian topik aduan tujuh kelas. Model akhir P2 ialah MY-TourXLM-R-ML, iaitu sambungan pelbagai label kepada pengekod XLM-R yang disesuaikan dengan domain pelancongan Malaysia. Keputusan Round 9 menunjukkan peningkatan yang signifikan pada set ujian terkawal berbanding XLM-R-ML. Walau bagaimanapun, macro F1 pada set audit semula jadi masih setara. Metrik operasi pelbagai label seperti subset accuracy dan hamming loss menunjukkan peningkatan yang signifikan. Kajian pengguna kecil juga menunjukkan bahawa prototaip Streamlit berguna untuk pemantauan ulasan pelancongan."
    )

    document.add_heading("Acknowledgements", level=1)
    add_para(document, "I would like to thank my supervisor, annotators, and study participants for their guidance and support throughout this project.")

    document.add_heading("Table of Contents", level=1)
    add_para(document, "This table should be updated in Microsoft Word before submission.")
    document.add_page_break()

    document.add_heading("List of Tables", level=1)
    list_tables = [
        "Table 4.1. Round 9 controlled test result.",
        "Table 4.2. Round 9 natural audit result.",
        "Table 4.3. Weak label diagnostic results.",
        "Table 4.4. Language breakdown of Round 9 results.",
        "Table 4.5. Domain breakdown of Round 9 results.",
        "Table 4.6. Decision-rule calibration ablation.",
        "Table 4.7. Round 9 user study questionnaire summary.",
        "Table 4.8. Round 9 user study task-level score summary.",
        "Table 4.9. Round 10 external audit-like stress test metrics.",
        "Table 4.10. Round 10 per-label diagnostic results.",
        "Table 4.11. Round 10 platform breakdown.",
        "Table 4.12. Round 10 language breakdown.",
    ]
    add_bullets(document, list_tables)

    document.add_heading("List of Figures", level=1)
    add_para(document, "No figures are included in this draft. Figures can be added later for the final thesis, such as the system architecture diagram and user study score charts.")

    document.add_heading("List of Symbols and Abbreviations", level=1)
    abbrev_rows = [
        ["CI", "Confidence interval"],
        ["F1", "Harmonic mean of precision and recall"],
        ["IAA", "Inter-annotator agreement"],
        ["LLM", "Large language model"],
        ["ML", "Machine learning"],
        ["NLP", "Natural language processing"],
        ["TAPT", "Task adaptive pretraining"],
        ["XLM-R", "XLM-RoBERTa"],
        ["MY-TourXLM-R", "Malaysian tourism adapted XLM-R encoder"],
        ["MY-TourXLM-R-ML", "Multi-label complaint topic model based on MY-TourXLM-R"],
    ]
    add_table(document, ["Abbreviation", "Meaning"], abbrev_rows)
    document.add_page_break()


def add_chapter_1(document: Document) -> None:
    document.add_heading("CHAPTER 1: Introduction", level=1)
    document.add_heading("1.1 Research Background", level=2)
    add_para(document, "Online tourism reviews are an important source of service feedback. They help managers understand food, service, cleanliness, value, facility, and access problems. In Malaysia, the review environment is multilingual. The data collected for this study contains English, Chinese, Malay-related, and mixed-language text. This makes review analysis harder than a clean English-only setting.")
    document.add_heading("1.2 Problem Statement", level=2)
    add_bullets(document, [
        "Tourism reviews are multilingual and often informal.",
        "Sentiment labels alone do not explain the concrete service issue.",
        "Many complaint reviews contain more than one topic, so single-label classification is too restrictive.",
        "Applied systems need statistical validation, audit evaluation, and prototype testing, not only one score table.",
    ])
    document.add_heading("1.3 Research Questions", level=2)
    add_bullets(document, [
        "RQ1: How well do classical and transformer models perform on multilingual tourism sentiment classification?",
        "RQ2: Can a Malaysian tourism adapted XLM-R encoder improve supervised complaint topic identification?",
        "RQ3: Does the multi-label extension MY-TourXLM-R-ML improve complaint topic identification and applied prototype usefulness?",
    ])
    document.add_heading("1.4 Research Objectives", level=2)
    add_bullets(document, [
        "RO1: To evaluate multilingual sentiment classification on Malaysian tourism reviews.",
        "RO2: To build and evaluate a domain adapted multilingual encoder for complaint topic identification.",
        "RO3: To extend the complaint task to multi-label classification and validate the resulting prototype with statistical tests and user feedback.",
    ])
    document.add_heading("1.5 Scope and Significance", level=2)
    add_para(document, "The study focuses on Malaysian tourism reviews and seven complaint topics: food, service, facility condition, cleanliness, value, location access, and other. The final model is not claimed as a new transformer architecture. The contribution is an applied multilingual NLP benchmark, a domain adapted encoder, a multi-label complaint model, rigorous evaluation, and a working Streamlit prototype.")


def add_chapter_2(document: Document) -> None:
    document.add_heading("CHAPTER 2: Literature Review", level=1)
    topics = [
        ("2.1 Online Tourism Reviews", "Online reviews are widely used in tourism and hospitality research because they provide direct service feedback. They also contain noise, short informal text, and mixed topics."),
        ("2.2 Sentiment Analysis", "Sentiment analysis is useful for broad polarity monitoring, but it does not show what needs to be fixed. A negative label may refer to food, price, cleanliness, staff, or access."),
        ("2.3 Multilingual and Code-mixed NLP", "Multilingual reviews require models that can handle different languages in one system. XLM-R and mBERT are suitable baselines because they are trained on many languages."),
        ("2.4 Domain Adaptive and Task Adaptive Pretraining", "Task adaptive pretraining can adapt a general transformer encoder to a specific corpus. This supports the use of MY-TourXLM-R as a tourism adapted encoder."),
        ("2.5 Complaint Topic Identification", "Complaint topic identification gives more actionable outputs than sentiment classification. A multi-label formulation is more realistic because one review can mention several issues."),
        ("2.6 Statistical Validation and User-facing Systems", "Applied NLP systems should use multiple random seeds, confidence intervals, audit sets, and prototype testing. This study follows that direction."),
        ("2.7 Research Gap", "Prior work does not provide a complete Malaysian trilingual tourism complaint benchmark with domain adapted encoder evaluation, multi-label complaint labels, bootstrap validation, audit diagnostics, and a tested Streamlit prototype."),
    ]
    for title, body in topics:
        document.add_heading(title, level=2)
        add_para(document, body)


def add_chapter_3(document: Document) -> None:
    document.add_heading("CHAPTER 3: Research Methodology", level=1)
    document.add_heading("3.1 Research Design", level=2)
    add_para(document, "The study uses a two-task design. The first task is three-class sentiment classification. The second and main task is multi-label complaint topic identification.")
    document.add_heading("3.2 Data", level=2)
    add_bullets(document, [
        "Sentiment corpus: 21,532 reviews from Google Play, Tripadvisor, and Google Reviews.",
        "Round 4 verified complaint pool: 4,787 rows.",
        "Multi-label Round 9 evaluation data: train and validation remain fixed, while targeted held-out test and natural audit labels are repaired.",
        "Round 9 targeted repair: 263 additional held-out weak cases, with 205 test rows and 58 natural audit rows updated.",
    ])
    document.add_heading("3.3 Models", level=2)
    add_bullets(document, [
        "Sentiment baselines: TF-IDF, mBERT, and XLM-R variants.",
        "Complaint baseline: XLM-R-ML, using xlm-roberta-base with a sigmoid multi-label head.",
        "Proposed model: MY-TourXLM-R-ML, using the MY-TourXLM-R encoder with a sigmoid multi-label head.",
        "Ablations: decision-rule calibration and label-correlation head.",
    ])
    document.add_heading("3.4 Evaluation", level=2)
    add_para(document, "The complaint model is evaluated with macro F1, micro F1, samples F1, subset accuracy, hamming loss, and paired bootstrap confidence intervals. Five random seeds are used. The natural audit set is kept separate and is not used for training.")
    document.add_heading("3.5 Prototype and User Study", level=2)
    add_para(document, "The final prototype is implemented with Streamlit and SQLite. It loads the Round 9 seed 42 model and predicts multiple complaint topics. A small user study evaluates topic clarity, multi-label usefulness, management response usefulness, ease of use, response time, and willingness to use or recommend.")


def add_chapter_4(document: Document, tables: dict[str, list[list[str]]]) -> None:
    document.add_heading("CHAPTER 4: Results", level=1)
    document.add_heading("4.1 Sentiment Classification", level=2)
    add_para(document, "For three-class sentiment classification, the strongest model remains plain mBERT, with test macro F1 of 0.7668. This task is retained as a supporting task. The main P2 contribution is the multi-label complaint topic model.")
    document.add_heading("4.2 Earlier Single-label Complaint Result", level=2)
    add_para(document, "In the earlier single-label setting, MY-TourXLM-R showed a positive trend over vanilla XLM-R, but the confidence interval crossed zero. This result motivated a deeper error analysis. The error analysis showed that many counted errors were true multi-label cases. Therefore, P2 moved from single-label classification to multi-label complaint topic identification.")
    document.add_heading("4.3 Round 9 Main Result", level=2)
    add_para(document, "Round 9 is the current main P2 result. On the controlled test split, MY-TourXLM-R-ML significantly outperforms XLM-R-ML. The macro F1 score increases from 0.6728 to 0.6877. The paired bootstrap 95% confidence interval is [0.0030, 0.0263], and MY-TourXLM-R-ML wins in all five seeds.")
    add_caption(document, "Table 4.1. Round 9 controlled test result.")
    add_table(document, ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"], tables["test"])
    document.add_heading("4.4 Natural Audit Result", level=2)
    add_para(document, "On the natural audit split, macro F1 remains statistically tied. This result is reported honestly. However, subset accuracy and hamming loss improve with confidence intervals excluding zero. This means the model gives better complete label-set matching, even though macro F1 does not significantly increase.")
    add_caption(document, "Table 4.2. Round 9 natural audit result.")
    add_table(document, ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"], tables["audit"])
    document.add_heading("4.5 Diagnostic Analysis", level=2)
    add_para(document, "The audit macro F1 tie is mainly caused by two labels. The other label has low precision because it is a broad residual category. The location access label has high recall but lower precision, which means the model over-predicts access complaints.")
    add_caption(document, "Table 4.3. Weak label diagnostic results.")
    add_table(document, ["Split", "Label", "Precision", "Recall", "F1", "Support", "Predicted count"], tables["weak"])
    add_para(document, "Language and domain diagnostics show that Chinese test rows and attraction test rows remain weaker. This is a future data coverage issue rather than a reason to reject the Round 9 model.")
    add_caption(document, "Table 4.4. Language breakdown of Round 9 results.")
    add_table(document, ["Split", "Language", "n", "MY macro F1", "XLM-R macro F1", "Delta"], tables["language"])
    add_caption(document, "Table 4.5. Domain breakdown of Round 9 results.")
    add_table(document, ["Split", "Domain", "n", "MY macro F1", "XLM-R macro F1", "Delta"], tables["domain"])
    document.add_heading("4.6 Decision Rule Calibration Ablation", level=2)
    add_para(document, "Decision-rule calibration was tested as a non-training ablation. It gives small five-seed mean gains, but it is not deployed because the seed 42 demo checkpoint does not benefit from it. It is reported as an ablation.")
    add_caption(document, "Table 4.6. Decision-rule calibration ablation.")
    add_table(document, ["Split", "Current macro F1", "Calibrated macro F1", "Delta", "Current subset accuracy", "Calibrated subset accuracy"], tables["calibration"])
    document.add_heading("4.7 Prototype User Study", level=2)
    add_para(document, "The user study includes 34 valid questionnaire records and 160 review-level task judgements. Because response files used different completion patterns, the two numbers are reported separately.")
    add_caption(document, "Table 4.7. Round 9 user study questionnaire summary.")
    add_table(document, ["Question", "n", "Mean", "Std", "Median", "Min", "Max"], tables["user"])
    add_caption(document, "Table 4.8. Round 9 user study task-level score summary.")
    add_table(document, ["Task metric", "n", "Mean", "Std", "Median", "Min", "Max"], tables["task"])
    add_para(document, "Participants rated topic clarity at 4.41 out of 5 and multi-label usefulness at 4.71 out of 5. The willingness-to-use score is 4.53 out of 5. The task-level model reasonableness score is 3.82 out of 5, which shows that users value the prototype but still notice model errors in difficult cases.")
    add_para(document, "Open comments show four repeated points. Users find multi-label output useful because one review can contain several issues. Users also ask for clearer examples for the other label, better handling of no-complaint or positive reviews, confidence scores, and severity or sentiment strength indicators.")
    document.add_heading("4.8 Round 10 External Audit-like Stress Test", level=2)
    add_para(document, "Round 10 is a newly collected external audit-like stress test. It is not used for training. It contains 300 newly annotated rows from Google Play, Google Reviews, and Tripadvisor. The data is harder than the controlled Round 9 test because it contains more Google Play rows, more no-complaint boundary cases, and no supported cleanliness examples. Therefore, Round 10 is reported as a robustness diagnosis, not as a replacement for the Round 9 main result.")
    add_caption(document, "Table 4.9. Round 10 external audit-like stress test metrics.")
    add_table(document, ["Metric", "Value"], tables["round10_metrics"])
    add_caption(document, "Table 4.10. Round 10 per-label diagnostic results.")
    add_table(document, ["Label", "Support", "Predicted", "Precision", "Recall", "F1"], tables["round10_labels"])
    add_caption(document, "Table 4.11. Round 10 platform breakdown.")
    add_table(document, ["Platform", "n", "Macro F1", "Micro F1", "Samples F1", "Subset accuracy", "Hamming loss"], tables["round10_platform"])
    add_caption(document, "Table 4.12. Round 10 language breakdown.")
    add_table(document, ["Language", "n", "Macro F1", "Micro F1", "Samples F1", "Subset accuracy", "Hamming loss"], tables["round10_language"])


def add_chapter_5(document: Document) -> None:
    document.add_heading("CHAPTER 5: Discussion", level=1)
    document.add_heading("5.1 Meaning of the Controlled Test Result", level=2)
    add_para(document, "The controlled test result is the strongest model claim in this thesis. It shows that MY-TourXLM-R-ML is statistically stronger than XLM-R-ML in the repaired controlled setting. The gain is modest, but it is consistent across five seeds and the confidence interval excludes zero.")
    document.add_heading("5.2 Audit Macro F1 and Generalisation", level=2)
    add_para(document, "The natural audit result is more conservative. Macro F1 remains tied, so this thesis does not claim that audit generalisation is solved. The audit result still has applied value because subset accuracy and hamming loss improve. This means the model is better at complete multi-label matching.")
    add_para(document, "The Round 10 external audit-like test confirms that generalisation is still the main open issue. The model remains useful on many service, value, and other cases, but performance drops when the input distribution shifts toward Google Play and no-complaint boundary reviews. This result should be framed as honest robustness evidence and as motivation for future external data collection.")
    document.add_heading("5.3 Why Multi-label Output Matters", level=2)
    add_para(document, "Tourism managers need to know which service areas are affected. A review may mention food and value, or cleanliness and facility condition, at the same time. Multi-label output is therefore more useful than forcing one label.")
    document.add_heading("5.4 Software Engineering Value", level=2)
    add_para(document, "The Streamlit prototype connects the model, database, prediction output, and management response. The user study shows that users understand the output and find multi-label prediction useful. The remaining interface improvements are confidence display, severity signal, clearer other label examples, and better no-complaint handling.")
    document.add_heading("5.5 Why Current Audit Data Should Not Be Used for Training", level=2)
    add_para(document, "The current natural audit set is an evaluation set. It can be used for diagnosis, but it should not be used for training or threshold tuning. Doing so would create data leakage. If stronger audit results are needed later, the correct method is to collect a new independent audit-like sample.")


def add_chapter_6(document: Document) -> None:
    document.add_heading("CHAPTER 6: Conclusion and Future Work", level=1)
    document.add_heading("6.1 Conclusion", level=2)
    add_para(document, "This P2 report completes the main model upgrade from single-label complaint classification to multi-label complaint topic identification. Round 9 is the current main result. MY-TourXLM-R-ML significantly improves controlled test macro F1 over XLM-R-ML and improves audit subset accuracy and hamming loss. The user study supports the applied value of the prototype.")
    document.add_heading("6.2 Contributions", level=2)
    add_bullets(document, [
        "A multilingual Malaysian tourism review dataset and complaint benchmark.",
        "A Malaysian tourism adapted multilingual encoder, MY-TourXLM-R.",
        "A multi-label complaint topic model, MY-TourXLM-R-ML.",
        "A statistically validated evaluation with five seeds, paired bootstrap confidence intervals, diagnostics, and ablation.",
        "A Streamlit and SQLite prototype evaluated with user feedback.",
    ])
    document.add_heading("6.3 Future Work", level=2)
    add_bullets(document, [
        "Collect a new independent audit-like sample from Google Reviews, Tripadvisor, and Google Play.",
        "Improve the other label by splitting or clarifying the residual category.",
        "Add negative examples for location access so the model does not over-predict that label.",
        "Collect more Chinese, Malay-related, hotel, and attraction examples.",
        "Collect more place-based Google Reviews and Tripadvisor rows because Round 10 is dominated by Google Play.",
        "Add explicit no-complaint handling for positive or neutral rows before complaint-topic prediction.",
        "Add confidence scores, severity scores, and clearer label explanations to the prototype.",
    ])


def add_references_and_appendices(document: Document) -> None:
    references = get_references_from_p1()
    document.add_page_break()
    document.add_heading("References", level=1)
    if references:
        for ref in references:
            add_para(document, ref)
    else:
        add_para(document, "References should be inserted from the P1 reference list and checked in APA 7 format before final submission.")

    document.add_page_break()
    document.add_heading("Appendix A: Complaint Topic Codebook", level=1)
    add_bullets(document, [
        "food: food, drinks, taste, menu, serving quality.",
        "service: staff attitude, waiting time, communication, complaint handling.",
        "facility_condition: room, equipment, air-conditioning, lift, furniture, physical condition.",
        "cleanliness: hygiene, smell, insects, dirty tables, dirty rooms, poor cleaning.",
        "value: price, refund, charge, value for money.",
        "location_access: location, transport, parking, access difficulty.",
        "other: policy, booking, photo mismatch, or issues outside the six main categories.",
    ])
    document.add_heading("Appendix B: Current Round 9 Artifacts", level=1)
    add_bullets(document, [
        "Model: models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42/",
        "Demo: app_upgrade.py",
        "Database: data/db/reviews.db",
        "Round 9 results: results/round9_targeted_eval_outputs/",
        "Diagnostics: results/round9_targeted_eval_diagnostics/",
        "User study: results/round9_user_study/",
        "Round 10 external audit-like check: results/round10_new_audit_like_eval/",
    ])


def build_markdown(tables: dict[str, list[list[str]]]) -> str:
    parts = [
        "# P2 Formal Report Round 9",
        "",
        "This Markdown file mirrors the generated Word report and is used for quick review.",
        "",
        "## Key Result",
        "",
        "MY-TourXLM-R-ML significantly outperforms XLM-R-ML on controlled test macro F1: 0.6877 vs 0.6728, delta +0.0150, 95% CI [0.0030, 0.0263]. Natural audit macro F1 remains tied, but subset accuracy and hamming loss improve.",
        "",
        "## Controlled Test",
        "",
        table_to_md(["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"], tables["test"]),
        "",
        "## Natural Audit",
        "",
        table_to_md(["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"], tables["audit"]),
        "",
        "## User Study",
        "",
        table_to_md(["Question", "n", "Mean", "Std", "Median", "Min", "Max"], tables["user"]),
        "",
        "## Round 10 External Audit-like Stress Test",
        "",
        table_to_md(["Metric", "Value"], tables["round10_metrics"]),
        "",
        table_to_md(["Label", "Support", "Predicted", "Precision", "Recall", "F1"], tables["round10_labels"]),
    ]
    return "\n".join(parts) + "\n"


def main() -> None:
    tables = build_tables()
    if TEMPLATE.exists():
        document = Document(TEMPLATE)
        clear_document(document)
    else:
        document = Document()
    set_styles(document)
    add_front_matter(document)
    add_chapter_1(document)
    add_chapter_2(document)
    add_chapter_3(document)
    add_chapter_4(document, tables)
    add_chapter_5(document)
    add_chapter_6(document)
    add_references_and_appendices(document)
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUT_DOCX)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(build_markdown(tables), encoding="utf-8")
    print(f"created {OUT_DOCX}")
    print(f"created {OUT_MD}")


if __name__ == "__main__":
    main()
