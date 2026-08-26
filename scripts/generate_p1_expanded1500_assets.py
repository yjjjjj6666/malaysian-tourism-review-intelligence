from __future__ import annotations

import json
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Inches as PptInches
from pptx.util import Pt as PptPt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "thesis_drafts"
DATE = "2026-05-13"
DOCX_OUT = OUT_DIR / f"YANG_JIONG_P1_CURRENT_FINAL_ROUND5_EXPANDED1500_REPORT_{DATE}.docx"
PPTX_OUT = OUT_DIR / f"YANG_JIONG_P1_ROUND5_EXPANDED1500_PRESENTATION_{DATE}.pptx"
BRIEF_OUT = OUT_DIR / f"YANG_JIONG_P1_ROUND5_EXPANDED1500_PRESENTATION_BRIEF_{DATE}.md"
LEDGER_OUT = OUT_DIR / f"RESULTS_CURRENT_ROUND5_EXPANDED1500_{DATE}.md"
PACK_OUT = OUT_DIR / f"YANG_JIONG_P1_ROUND5_EXPANDED1500_PRESENTATION_PACK_{DATE}.zip"


def load_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


gold500 = load_json("data/round5_multilabel_annotation/final_gold_2026-05-12/round5_multilabel_final_gold_summary.json")
gold1000 = load_json("data/round5_multilabel_annotation/expansion_final_gold_2026-05-13/round5_expansion_final_gold_summary.json")
data1500 = load_json("data/complaint_multilabel_round5_expanded1500/round5_expanded1500_data_summary.json")
main = load_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/aggregate_summary.json")
main_boot = load_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/bootstrap_my_vs_xlmr_test.json")
audit_boot = load_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/bootstrap_my_vs_xlmr_natural_audit.json")
len256 = load_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len256_ep12_per_label/aggregate_summary.json")
len256_boot = load_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len256_ep12_per_label/bootstrap_my_vs_xlmr_test.json")
test_report = load_json("software_testing/round5_demo_test_results.json")


def fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def add_para(doc: Document, text: str, style: str | None = None):
    para = doc.add_paragraph(style=style)
    para.paragraph_format.line_spacing = 1.5
    para.paragraph_format.space_after = Pt(6)
    para.add_run(text)
    return para


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        para = doc.add_paragraph(style="List Bullet")
        para.paragraph_format.line_spacing = 1.5
        para.paragraph_format.space_after = Pt(3)
        para.add_run(item)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], caption: str) -> None:
    add_para(doc, caption)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for idx, header in enumerate(headers):
        cell = table.rows[0].cells[idx]
        cell.text = header
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = str(value)
    doc.add_paragraph()


def set_doc_styles(doc: Document) -> None:
    styles = doc.styles
    for name in ["Normal", "Title", "Heading 1", "Heading 2", "Heading 3"]:
        styles[name].font.name = "Times New Roman"
    styles["Normal"].font.size = Pt(12)
    styles["Heading 1"].font.size = Pt(16)
    styles["Heading 2"].font.size = Pt(14)
    styles["Heading 3"].font.size = Pt(12)
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)


def add_references(doc: Document) -> None:
    doc.add_section(WD_SECTION.NEW_PAGE)
    doc.add_heading("References", level=1)
    refs = [
        "Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzman, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (pp. 8440-8451). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.acl-main.747",
        "Gururangan, S., Marasovic, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). Don't stop pretraining: Adapt language models to domains and tasks. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (pp. 8342-8360). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.acl-main.740",
        "Han, M., Wu, H., Chen, Z., Li, M., & Zhang, X. (2023). A survey of multi-label classification based on supervised and semi-supervised learning. International Journal of Machine Learning and Cybernetics, 14, 697-724. https://doi.org/10.1007/s13042-022-01658-9",
        "Lepagnol, P., Gerald, T., Ghannay, S., Servan, C., & Rosset, S. (2024). Small language models are good too: An empirical study of zero-shot classification. In Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024) (pp. 14923-14936). ELRA and ICCL. https://aclanthology.org/2024.lrec-main.1299/",
        "Tourism Malaysia. (2024). Malaysia tourism key performance indicators 2024. https://data.tourism.gov.my/frontend/pdf/2024/publications/kpi/kpi_2024.pdf",
        "Xu, Y., Cao, H., Du, W., & Wang, W. (2022). A survey of cross-lingual sentiment analysis: Methodologies, models and evaluations. Data Science and Engineering, 7, 279-299. https://doi.org/10.1007/s41019-022-00187-3",
        "Zhang, H., Liu, R., & Egger, R. (2024). Unlocking uniqueness: Analyzing online reviews of Airbnb experiences using BERT-based models. Journal of Travel Research, 63(7), 1688-1708. https://doi.org/10.1177/00472875231197381",
    ]
    for ref in refs:
        para = doc.add_paragraph()
        para.paragraph_format.line_spacing = 1.5
        para.paragraph_format.first_line_indent = Inches(-0.5)
        para.paragraph_format.left_indent = Inches(0.5)
        para.paragraph_format.space_after = Pt(6)
        para.add_run(ref)


def build_docx() -> None:
    doc = Document()
    set_doc_styles(doc)
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("UNIVERSITI MALAYA\n").bold = True
    title.add_run("Current P1 Presentation Report - Round 5 Expanded-1500 Update\n").bold = True
    title.add_run("Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews\n").bold = True
    title.add_run("\nYANG JIONG\nMatric No.: 24212432\nProgramme: Master of Artificial Intelligence\nSupervisor: Dr. Uzair Ishtiaq\nDate: 13 May 2026")

    doc.add_page_break()
    doc.add_heading("Abstract", level=1)
    add_para(
        doc,
        "This P1 update summarises the current thesis state after the Round 5 expanded-1500 multi-label experiment. The project investigates multilingual tourism review intelligence for Malaysia. It has two linked tasks. The first task is three-class sentiment classification on 21,532 reviews from Google Play, Tripadvisor, and Google Reviews. The second and main task is complaint topic identification. The earlier P1 stage used a single-label seven-class setup and proposed MY-TourXLM-R, a Malaysian tourism-adapted XLM-R encoder produced by task-adaptive masked language model pretraining. That single-label model showed a positive trend over vanilla XLM-R, but the confidence interval crossed zero. Error analysis then showed that many counted errors were caused by true multi-label complaint content. Round 5 therefore changed the task formulation. The current model, MY-TourXLM-R-ML, keeps the MY-TourXLM-R encoder and adds a sigmoid multi-label head. The latest expanded training set uses 1,500 final Round 5 gold rows and produces a 2,040-row training split while keeping the original 528-row test split and 258-row natural audit split unchanged. In five-seed evaluation, MY-TourXLM-R-ML reaches 0.6188 test macro-F1 compared with 0.6032 for XLM-R-ML. The paired bootstrap 95% confidence interval for macro-F1 is [0.0026, 0.0294], with 5/5 seed wins. This is the current secure model improvement. The natural audit result is almost tied, so it is reported as robustness evidence rather than an audit improvement claim. The Streamlit demo and SQLite database have also been updated to use the expanded-1500 model and artifacts.",
    )
    add_para(doc, "Keywords: multilingual sentiment analysis, multi-label complaint topic identification, Malaysian tourism reviews, MY-TourXLM-R, task-adaptive pretraining, paired bootstrap confidence intervals.")

    doc.add_heading("1. Current Thesis Claim", level=1)
    add_para(
        doc,
        "The thesis should now be presented as a problem-driven upgrade. It does not claim a new transformer architecture. It claims a domain-adapted multilingual encoder, a verified multi-label complaint benchmark, a statistically validated model comparison, and a working Streamlit prototype.",
    )
    add_bullets(
        doc,
        [
            "MY-TourXLM-R is a tourism-adapted XLM-R encoder, not a new transformer architecture.",
            "MY-TourXLM-R-ML is the current final model: MY-TourXLM-R encoder plus a sigmoid multi-label head.",
            "The direct baseline is XLM-R-ML: xlm-roberta-base plus the same sigmoid multi-label head.",
            "The secure claim is MY-TourXLM-R-ML significantly outperforms XLM-R-ML on the main 528-row multi-label test split.",
            "The expanded data made the task harder, so the absolute macro-F1 is lower than the earlier smaller Round 5 setting. This is expected and should be reported honestly.",
        ],
    )

    doc.add_heading("2. Data Status", level=1)
    add_table(
        doc,
        ["Data item", "Value"],
        [
            ["Original Round 5 final gold", str(gold500["n_final_rows"])],
            ["Expansion final gold", str(gold1000["n_final_rows"])],
            ["Total Round 5 final gold after expansion", str(data1500["final_gold_rows_total_after_dedup"])],
            ["Safe complaint-training rows", str(data1500["safe_complaint_training_rows"])],
            ["Expanded training split", str(data1500["expanded_train_rows"])],
            ["Validation / test / audit", f"{data1500['val_rows']} / {data1500['test_rows']} / {data1500['natural_audit_rows']}"],
            ["Train mean label count", fmt(data1500["train_mean_label_count"])],
            ["Leakage policy", data1500["leakage_policy"]],
        ],
        "Table 1. Round 5 expanded-1500 data status.",
    )

    doc.add_heading("3. Model and Evaluation", level=1)
    add_para(
        doc,
        "Both XLM-R-ML and MY-TourXLM-R-ML use the same multi-label classification design. Each model predicts seven binary labels: food, service, facility_condition, cleanliness, value, location_access, and other. Per-label thresholds are tuned on the validation set and then frozen for test evaluation. The comparison uses five seeds and paired bootstrap confidence intervals.",
    )
    add_table(
        doc,
        ["Model", "Test macro-F1", "Test micro-F1", "Samples-F1", "Subset accuracy", "Hamming loss", "Audit macro-F1"],
        [
            [
                "XLM-R-ML",
                fmt(main["xlmr_ml"]["test_macro_f1_mean"]),
                fmt(main["xlmr_ml"]["test_micro_f1_mean"]),
                fmt(main["xlmr_ml"]["test_samples_f1_mean"]),
                fmt(main["xlmr_ml"]["test_subset_accuracy_mean"]),
                fmt(main["xlmr_ml"]["test_hamming_loss_mean"]),
                fmt(main["xlmr_ml"]["audit_macro_f1_mean"]),
            ],
            [
                "MY-TourXLM-R-ML",
                fmt(main["my_tourxlm_r_ml"]["test_macro_f1_mean"]),
                fmt(main["my_tourxlm_r_ml"]["test_micro_f1_mean"]),
                fmt(main["my_tourxlm_r_ml"]["test_samples_f1_mean"]),
                fmt(main["my_tourxlm_r_ml"]["test_subset_accuracy_mean"]),
                fmt(main["my_tourxlm_r_ml"]["test_hamming_loss_mean"]),
                fmt(main["my_tourxlm_r_ml"]["audit_macro_f1_mean"]),
            ],
        ],
        "Table 2. Main expanded-1500 five-seed result.",
    )
    macro = main_boot["bootstrap"]["macro_f1"]
    micro = main_boot["bootstrap"]["micro_f1"]
    hamming = main_boot["bootstrap"]["hamming_loss"]
    add_table(
        doc,
        ["Metric", "Mean delta", "95% CI", "Interpretation"],
        [
            ["Macro-F1", fmt(macro["mean_delta"]), f"[{fmt(macro['ci_low'])}, {fmt(macro['ci_high'])}]", "Significant"],
            ["Micro-F1", fmt(micro["mean_delta"]), f"[{fmt(micro['ci_low'])}, {fmt(micro['ci_high'])}]", "Significant"],
            ["Hamming loss", fmt(hamming["mean_delta"]), f"[{fmt(hamming['ci_low'])}, {fmt(hamming['ci_high'])}]", "Significantly lower; lower is better"],
        ],
        "Table 3. Paired bootstrap result for MY-TourXLM-R-ML minus XLM-R-ML.",
    )

    doc.add_heading("4. Interpretation", level=1)
    add_para(
        doc,
        f"The main interpretation is clear. MY-TourXLM-R-ML improves over XLM-R-ML by {fmt(macro['mean_delta'])} macro-F1 with a 95% CI above zero. It also wins in {main_boot['seed_wins_macro_f1']['wins']}/5 seeds. The model therefore has a statistically secure test-set improvement after the multi-label data expansion.",
    )
    add_para(
        doc,
        f"The audit result is different. The audit macro-F1 delta is {fmt(audit_boot['bootstrap']['macro_f1']['mean_delta'])}, and the confidence interval crosses zero. The thesis should not claim audit improvement for expanded1500. It should say the audit score is roughly maintained while the main test-set improvement is significant.",
    )
    add_para(
        doc,
        "The longer-context experiment with max length 256 and 12 epochs did not become the selected model. It still improves over XLM-R-ML on the test split, but it does not improve the absolute score over the simpler len192 setting. The current selected setting is therefore expanded1500 len192 with per-label thresholds.",
    )

    doc.add_heading("5. Demo and Database Update", level=1)
    add_para(
        doc,
        "The upgraded demo is app_upgrade.py. It now loads the current deployed model from models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42. The SQLite database has been synced with expanded-1500 data, model summaries, prediction artifacts, and model inventory entries. The software test suite passed 4 of 4 checks, including model artifact checks, database table checks, prediction examples, and Streamlit launch smoke test.",
    )
    add_table(
        doc,
        ["Software check", "Status"],
        [[row["name"], row["status"]] for row in test_report["results"]],
        "Table 4. Round 5 expanded-1500 demo software test status.",
    )

    doc.add_heading("6. Suggested P1 Presentation Wording", level=1)
    add_para(
        doc,
        "Use this wording in the presentation: The first version of the complaint model showed that adapting XLM-R to Malaysian tourism text was useful, but the single-label task had a ceiling. Error analysis showed that many reviews had more than one valid complaint topic. I therefore upgraded the task into multi-label classification, added adjudicated Round 5 labels, and trained MY-TourXLM-R-ML. In the current expanded-1500 experiment, MY-TourXLM-R-ML significantly outperforms XLM-R-ML on the main test set.",
    )

    add_references(doc)
    doc.save(DOCX_OUT)


NAVY = RGBColor(16, 35, 63)
BLUE = RGBColor(38, 104, 172)
TEAL = RGBColor(0, 150, 136)
ORANGE = RGBColor(239, 137, 47)
GREY = RGBColor(90, 102, 120)
WHITE = RGBColor(255, 255, 255)
PALE = RGBColor(247, 250, 252)
LIGHT_BLUE = RGBColor(232, 242, 255)
MINT = RGBColor(224, 247, 244)


def add_text(slide, x, y, w, h, text, size=20, color=NAVY, bold=False, align=None):
    box = slide.shapes.add_textbox(PptInches(x), PptInches(y), PptInches(w), PptInches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE
    p = tf.paragraphs[0]
    if align is not None:
        p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = "Aptos"
    run.font.size = PptPt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_box(slide, x, y, w, h, fill, line=RGBColor(210, 220, 230)):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PptInches(x), PptInches(y), PptInches(w), PptInches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = line
    box.line.width = PptPt(1)
    return box


def add_title(slide, title: str, subtitle: str | None = None):
    add_text(slide, 0.55, 0.28, 12.2, 0.55, title, 28, NAVY, True)
    if subtitle:
        add_text(slide, 0.58, 0.86, 11.8, 0.35, subtitle, 12, GREY)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptInches(0.58), PptInches(1.22), PptInches(1.35), PptInches(0.04))
    line.fill.solid()
    line.fill.fore_color.rgb = TEAL
    line.line.color.rgb = TEAL


def add_footer(slide):
    add_text(slide, 0.55, 7.16, 12.2, 0.18, "YANG JIONG | P1 Round 5 Expanded-1500 Update | 2026-05-13", 7, GREY)


def add_metric(slide, x, y, value, label, fill=WHITE, color=TEAL):
    add_box(slide, x, y, 2.35, 1.15, fill)
    add_text(slide, x + 0.12, y + 0.15, 2.1, 0.45, value, 24, color, True, PP_ALIGN.CENTER)
    add_text(slide, x + 0.15, y + 0.68, 2.0, 0.32, label, 9, GREY, False, PP_ALIGN.CENTER)


def add_chart(slide, x, y, w, h, labels, values, colors):
    chart_data = CategoryChartData()
    chart_data.categories = labels
    chart_data.add_series("macro-F1", values)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, PptInches(x), PptInches(y), PptInches(w), PptInches(h), chart_data).chart
    chart.has_legend = False
    chart.value_axis.minimum_scale = 0.55
    chart.value_axis.maximum_scale = 0.66
    chart.value_axis.tick_labels.font.size = PptPt(8)
    chart.category_axis.tick_labels.font.size = PptPt(9)
    chart.plots[0].has_data_labels = True
    chart.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    chart.plots[0].data_labels.font.size = PptPt(9)
    for point, color in zip(chart.series[0].points, colors):
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = color


def add_bullet_text(slide, x, y, w, h, title, bullets, accent=BLUE):
    add_text(slide, x, y, w, 0.35, title, 16, accent, True)
    add_text(slide, x, y + 0.5, w, h - 0.5, "\n".join(f"- {b}" for b in bullets), 13, NAVY)


def new_slide(prs: Presentation, bg=PALE):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rect = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg
    rect.line.color.rgb = bg
    return slide


def build_pptx() -> None:
    prs = Presentation()
    prs.slide_width = PptInches(13.333)
    prs.slide_height = PptInches(7.5)

    slide = new_slide(prs, WHITE)
    left = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptInches(0), PptInches(0), PptInches(4.2), PptInches(7.5))
    left.fill.solid()
    left.fill.fore_color.rgb = NAVY
    left.line.color.rgb = NAVY
    add_text(slide, 0.55, 0.62, 3.2, 0.4, "P1 CURRENT FINAL STATE", 12, RGBColor(160, 220, 215), True)
    add_text(slide, 0.55, 1.50, 3.3, 0.55, "Round 5", 28, WHITE, True)
    add_text(slide, 0.55, 2.13, 3.3, 0.55, "Expanded-1500", 24, WHITE, True)
    add_text(slide, 0.55, 2.75, 3.3, 1.05, "Multi-label Model", 26, WHITE, True)
    add_text(slide, 0.58, 4.45, 3.25, 0.95, "Malaysian tourism review intelligence", 14, RGBColor(210, 230, 240))
    add_text(slide, 5.0, 1.0, 7.3, 0.8, "MY-TourXLM-R-ML", 40, NAVY, True)
    add_text(slide, 5.05, 1.9, 6.9, 0.65, "Domain-adapted encoder + sigmoid multi-label complaint head", 18, GREY)
    add_metric(slide, 5.1, 3.1, "0.6188", "MY test macro-F1", MINT, TEAL)
    add_metric(slide, 7.7, 3.1, "+0.0152", "delta vs XLM-R-ML", WHITE, ORANGE)
    add_metric(slide, 10.3, 3.1, "CI > 0", "significant", LIGHT_BLUE, BLUE)
    add_text(slide, 5.1, 5.35, 6.8, 0.35, "YANG JIONG (24212432) | Master of Artificial Intelligence", 13, NAVY, True)

    slide = new_slide(prs)
    add_title(slide, "Why the thesis changed", "The model upgrade follows the P1 error analysis.")
    add_metric(slide, 0.85, 1.6, "46%", "sampled errors were true multi-label", WHITE, ORANGE)
    add_metric(slide, 3.55, 1.6, "500", "first Round 5 gold rows", MINT, TEAL)
    add_metric(slide, 6.25, 1.6, "+1000", "new expansion rows", MINT, TEAL)
    add_metric(slide, 8.95, 1.6, "2040", "expanded train rows", WHITE, BLUE)
    add_text(slide, 1.0, 4.05, 11.2, 0.75, "The stronger story is not 'add a random module'. The stronger story is 'fix the task and labels, then test the model again'.", 23, NAVY, True, PP_ALIGN.CENTER)
    add_footer(slide)

    slide = new_slide(prs)
    add_title(slide, "Current data status", "The latest experiment uses the 1500-row Round 5 final gold pool.")
    add_bullet_text(
        slide,
        0.9,
        1.55,
        5.4,
        4.9,
        "Final gold",
        [
            "500 rows from the first Round 5 adjudication",
            "1000 rows from the expansion adjudication",
            f"{data1500['safe_complaint_training_rows']} rows safe for complaint training",
            "Original val/test/audit rows excluded from training",
        ],
        TEAL,
    )
    add_bullet_text(
        slide,
        7.0,
        1.55,
        5.2,
        4.9,
        "Experiment split",
        [
            f"Train: {data1500['expanded_train_rows']}",
            f"Validation: {data1500['val_rows']}",
            f"Test: {data1500['test_rows']}",
            f"Natural audit: {data1500['natural_audit_rows']}",
        ],
        BLUE,
    )
    add_footer(slide)

    slide = new_slide(prs, WHITE)
    add_title(slide, "Main result: statistically secure improvement", "Five-seed paired bootstrap on the 528-row test split.")
    add_chart(slide, 0.95, 1.55, 5.2, 3.6, ["XLM-R-ML", "MY-TourXLM-R-ML"], [main["xlmr_ml"]["test_macro_f1_mean"], main["my_tourxlm_r_ml"]["test_macro_f1_mean"]], [BLUE, TEAL])
    add_metric(slide, 7.1, 1.55, "+0.0152", "macro-F1 delta", MINT, TEAL)
    add_metric(slide, 9.85, 1.55, "5 / 5", "seed wins", WHITE, ORANGE)
    add_metric(slide, 7.1, 3.0, "[0.0026, 0.0294]", "95% CI", WHITE, BLUE)
    add_metric(slide, 9.85, 3.0, "0.6423", "audit macro-F1", MINT, TEAL)
    add_text(slide, 7.1, 4.75, 5.0, 0.65, "Claim: MY-TourXLM-R-ML significantly improves over the direct XLM-R-ML baseline on the main test split.", 18, NAVY, True, PP_ALIGN.CENTER)
    add_footer(slide)

    slide = new_slide(prs)
    add_title(slide, "How to explain the lower absolute score", "This is important for supervisor questions.")
    add_bullet_text(
        slide,
        0.95,
        1.55,
        11.4,
        4.8,
        "Strict interpretation",
        [
            "The expanded labels make the task more realistic and harder.",
            "The absolute macro-F1 is lower than earlier smaller Round 5 runs.",
            "The comparison is still valid because both models use the same data and head.",
            "The key result is the significant margin over XLM-R-ML, not a 0.9 accuracy claim.",
            "Audit macro-F1 is maintained, not significantly improved.",
        ],
        ORANGE,
    )
    add_footer(slide)

    slide = new_slide(prs)
    add_title(slide, "Updated demo and software engineering evidence", "The prototype now runs the expanded-1500 model.")
    add_bullet_text(
        slide,
        0.9,
        1.55,
        5.4,
        4.9,
        "Demo",
        [
            "app_upgrade.py loads the expanded-1500 seed_42 checkpoint",
            "Shows multi-label topics, probabilities, and thresholds",
            "Provides management action by predicted topic",
            "Uses SQLite-backed thesis artifact tables",
        ],
        TEAL,
    )
    add_bullet_text(
        slide,
        7.0,
        1.55,
        5.2,
        4.9,
        "Software tests",
        [
            "Model artifact check: PASS",
            "Database table check: PASS",
            "Prediction examples: PASS",
            "Streamlit launch smoke test: PASS",
        ],
        BLUE,
    )
    add_footer(slide)

    slide = new_slide(prs, WHITE)
    add_title(slide, "Final P1 message", "Say this clearly and do not overclaim.")
    add_text(slide, 1.0, 1.65, 11.3, 1.25, "The project started with multilingual sentiment and single-label complaint classification. Error analysis showed that single-label modelling was the wrong ceiling. Round 5 fixes this by using multi-label annotation and a multi-label transformer head.", 22, NAVY, True, PP_ALIGN.CENTER)
    add_text(slide, 1.2, 3.65, 10.9, 0.75, "The current secure claim is: MY-TourXLM-R-ML significantly outperforms XLM-R-ML on the main 528-row multi-label test split.", 24, TEAL, True, PP_ALIGN.CENTER)
    add_text(slide, 1.6, 5.55, 10.1, 0.45, "Next: expand external validation and make the benchmark release-ready.", 16, GREY, False, PP_ALIGN.CENTER)
    add_footer(slide)

    prs.save(PPTX_OUT)


def build_brief_and_ledger() -> None:
    macro = main_boot["bootstrap"]["macro_f1"]
    audit_macro = audit_boot["bootstrap"]["macro_f1"]
    brief = f"""# P1 Round 5 Expanded-1500 Brief - {DATE}

## Current final model
MY-TourXLM-R-ML = MY-TourXLM-R encoder + sigmoid multi-label classification head.

## Main baseline
XLM-R-ML = xlm-roberta-base + the same sigmoid multi-label head.

## Data
- Total Round 5 final gold after expansion: {data1500['final_gold_rows_total_after_dedup']}
- Expanded train rows: {data1500['expanded_train_rows']}
- Validation/test/audit: {data1500['val_rows']} / {data1500['test_rows']} / {data1500['natural_audit_rows']}

## Main result
- XLM-R-ML test macro-F1: {fmt(main['xlmr_ml']['test_macro_f1_mean'])}
- MY-TourXLM-R-ML test macro-F1: {fmt(main['my_tourxlm_r_ml']['test_macro_f1_mean'])}
- Delta: {fmt(macro['mean_delta'])}
- 95% CI: [{fmt(macro['ci_low'])}, {fmt(macro['ci_high'])}]
- Seed wins: {main_boot['seed_wins_macro_f1']['wins']}/5

## Audit
- MY audit macro-F1: {fmt(main['my_tourxlm_r_ml']['audit_macro_f1_mean'])}
- Audit delta: {fmt(audit_macro['mean_delta'])}
- Audit CI: [{fmt(audit_macro['ci_low'])}, {fmt(audit_macro['ci_high'])}]

## Demo
Run: `streamlit run app_upgrade.py`

Current demo model:
`models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42`
"""
    BRIEF_OUT.write_text(brief, encoding="utf-8")
    LEDGER_OUT.write_text(brief, encoding="utf-8")


def build_pack() -> None:
    if PACK_OUT.exists():
        PACK_OUT.unlink()
    with zipfile.ZipFile(PACK_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in [DOCX_OUT, PPTX_OUT, BRIEF_OUT, LEDGER_OUT, ROOT / "software_testing" / "ROUND5_DEMO_TEST_REPORT.md"]:
            zf.write(path, path.relative_to(ROOT))


def main_entry() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_docx()
    build_pptx()
    build_brief_and_ledger()
    build_pack()
    print(DOCX_OUT)
    print(PPTX_OUT)
    print(BRIEF_OUT)
    print(LEDGER_OUT)
    print(PACK_OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main_entry())
