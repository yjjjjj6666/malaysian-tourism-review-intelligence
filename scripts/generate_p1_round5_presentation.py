from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_AUTO_SIZE
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "thesis_drafts" / "YANG_JIONG_P1_ROUND5_PRESENTATION_2026-05-13.pptx"

NAVY = RGBColor(16, 35, 63)
BLUE = RGBColor(38, 104, 172)
TEAL = RGBColor(0, 150, 136)
MINT = RGBColor(224, 247, 244)
LIGHT_BLUE = RGBColor(232, 242, 255)
ORANGE = RGBColor(239, 137, 47)
GREY = RGBColor(90, 102, 120)
PALE = RGBColor(247, 250, 252)
WHITE = RGBColor(255, 255, 255)


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


gold = load_json("data/round5_multilabel_annotation/final_gold_2026-05-12/round5_multilabel_final_gold_summary.json")
data = load_json("data/complaint_multilabel_round5_extended/round5_extended_data_summary.json")
main = load_json("results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192/aggregate_summary.json")
boot = load_json("results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192/bootstrap_my_vs_xlmr_test.json")
clean = load_json("results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len256_ep12/aggregate_summary.json")
clean_boot = load_json("results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len256_ep12/bootstrap_my_vs_xlmr_clean_test.json")


def fmt(x: float, digits: int = 4) -> str:
    return f"{float(x):.{digits}f}"


def set_text(box, text: str, size: int, color= NAVY, bold: bool = False, align=None):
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
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return box


def add_text(slide, x, y, w, h, text, size=20, color=NAVY, bold=False, align=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    return set_text(box, text, size, color, bold, align)


def add_box(slide, x, y, w, h, fill, line=RGBColor(210, 220, 230), radius=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shape = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line
    shape.line.width = Pt(1)
    return shape


def add_label_box(slide, x, y, w, h, title, body, fill=LIGHT_BLUE, accent=BLUE):
    box = add_box(slide, x, y, w, h, fill)
    add_text(slide, x + 0.18, y + 0.15, w - 0.36, 0.35, title, 14, accent, True)
    add_text(slide, x + 0.18, y + 0.58, w - 0.36, h - 0.72, body, 11, NAVY)
    return box


def add_title(slide, title, subtitle=None):
    add_text(slide, 0.55, 0.28, 12.2, 0.55, title, 28, NAVY, True)
    if subtitle:
        add_text(slide, 0.58, 0.86, 11.8, 0.35, subtitle, 12, GREY)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.58), Inches(1.22), Inches(1.35), Inches(0.04))
    line.fill.solid()
    line.fill.fore_color.rgb = TEAL
    line.line.color.rgb = TEAL


def add_footer(slide, text="YANG JIONG | P1 Current Final State | 2026-05-13"):
    add_text(slide, 0.55, 7.16, 12.2, 0.18, text, 7, GREY)


def add_metric(slide, x, y, value, label, fill=WHITE, color=TEAL):
    add_box(slide, x, y, 2.2, 1.15, fill, RGBColor(205, 215, 225))
    add_text(slide, x + 0.12, y + 0.15, 1.95, 0.45, value, 24, color, True, PP_ALIGN.CENTER)
    add_text(slide, x + 0.15, y + 0.68, 1.9, 0.32, label, 9, GREY, False, PP_ALIGN.CENTER)


def add_bullets(slide, x, y, w, h, title, bullets, accent=BLUE):
    add_text(slide, x, y, w, 0.35, title, 16, accent, True)
    text = "\n".join([f"- {item}" for item in bullets])
    box = add_text(slide, x, y + 0.45, w, h - 0.45, text, 13, NAVY)
    for p in box.text_frame.paragraphs:
        p.space_after = Pt(4)


def add_arrow(slide, x1, y1, x2, y2, color=GREY):
    line = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color
    line.line.width = Pt(2)
    line.line.end_arrowhead = True
    return line


def add_chart(slide, x, y, w, h, labels, values, colors):
    chart_data = CategoryChartData()
    chart_data.categories = labels
    chart_data.add_series("macro-F1", values)
    chart = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(x),
        Inches(y),
        Inches(w),
        Inches(h),
        chart_data,
    ).chart
    chart.has_legend = False
    chart.value_axis.minimum_scale = 0.55
    chart.value_axis.maximum_scale = 0.70
    chart.value_axis.tick_labels.font.size = Pt(8)
    chart.category_axis.tick_labels.font.size = Pt(9)
    chart.plots[0].has_data_labels = True
    chart.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    chart.plots[0].data_labels.font.size = Pt(9)
    points = chart.series[0].points
    for point, color in zip(points, colors):
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = color
    return chart


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]


def new_slide(bg=PALE):
    slide = prs.slides.add_slide(blank)
    rect = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg
    rect.line.color.rgb = bg
    return slide


# 1 Cover
slide = new_slide(WHITE)
shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(4.25), Inches(7.5))
shape.fill.solid(); shape.fill.fore_color.rgb = NAVY; shape.line.color.rgb = NAVY
add_text(slide, 0.55, 0.62, 3.2, 0.4, "P1 CURRENT FINAL STATE", 12, RGBColor(160, 220, 215), True)
add_text(slide, 0.55, 1.55, 3.35, 2.6, "Multilingual Tourism Review Intelligence", 28, WHITE, True)
add_text(slide, 0.58, 4.25, 3.25, 0.95, "From single-label complaint detection to Round 5 multi-label modelling", 14, RGBColor(210, 230, 240))
add_text(slide, 5.0, 1.0, 7.2, 0.8, "MY-TourXLM-R-ML", 40, NAVY, True)
add_text(slide, 5.05, 1.9, 6.8, 0.65, "A domain-adapted multilingual encoder with a sigmoid multi-label complaint head", 18, GREY)
add_metric(slide, 5.1, 3.1, "0.6467", "MY test macro-F1", MINT, TEAL)
add_metric(slide, 7.65, 3.1, "+0.0212", "delta vs XLM-R-ML", WHITE, ORANGE)
add_metric(slide, 10.2, 3.1, "CI > 0", "significant main result", LIGHT_BLUE, BLUE)
add_text(slide, 5.1, 5.25, 6.8, 0.45, "YANG JIONG (24212432) | Master of Artificial Intelligence", 13, NAVY, True)
add_text(slide, 5.1, 5.75, 6.8, 0.35, "Supervisor: Dr. Uzair Ishtiaq | Universiti Malaya", 11, GREY)

# 2 Problem
slide = new_slide()
add_title(slide, "Problem: review volume is easy to collect, but hard to read", "Tourism reviews contain sentiment, complaints, and action signals.")
add_label_box(slide, 0.75, 1.6, 3.6, 2.0, "Operational problem", "Managers need to monitor complaints quickly. Manual reading does not scale when reviews come from several platforms.", WHITE, BLUE)
add_label_box(slide, 4.85, 1.6, 3.6, 2.0, "NLP problem", "One review can mention several issues at once. A single-label classifier forces one topic and creates false errors.", WHITE, ORANGE)
add_label_box(slide, 8.95, 1.6, 3.6, 2.0, "Research problem", "The system needs multilingual modelling, statistical validation, and a demo that can explain results clearly.", WHITE, TEAL)
add_text(slide, 1.0, 4.35, 11.2, 0.7, "Key turn in the project: P1 error analysis showed that the task definition, not only model architecture, was the real bottleneck.", 22, NAVY, True, PP_ALIGN.CENTER)
add_footer(slide)

# 3 Data
slide = new_slide()
add_title(slide, "Data: from review collection to verified multi-label gold", "The data pipeline now has both the original P1 benchmark and the Round 5 extension.")
add_metric(slide, 0.75, 1.55, "21,532", "sentiment reviews", WHITE, BLUE)
add_metric(slide, 3.25, 1.55, "4,787", "Round 4 verified pool", WHITE, BLUE)
add_metric(slide, 5.75, 1.55, "2,886", "complaint modelling rows", WHITE, BLUE)
add_metric(slide, 8.25, 1.55, "500", "Round 5 gold rows", MINT, TEAL)
add_metric(slide, 10.75, 1.55, "337", "multi-label rows", MINT, TEAL)
add_text(slide, 0.9, 3.35, 11.7, 0.45, "Round 5 annotation result", 18, NAVY, True)
rows = [
    ("Manual adjudicated", str(gold["n_manual_adjudicated"])),
    ("Auto-majority", str(gold["n_auto_majority"])),
    ("Validation issues", str(gold["n_validation_issue_rows"])),
    ("One-label / two-label / three-label", f"{gold['label_count_distribution']['1']} / {gold['label_count_distribution']['2']} / {gold['label_count_distribution']['3']}"),
]
y = 4.0
for label, value in rows:
    add_text(slide, 1.2, y, 5.2, 0.28, label, 13, GREY)
    add_text(slide, 6.6, y, 4.2, 0.28, value, 13, NAVY, True)
    y += 0.44
add_footer(slide)

# 4 Story pivot
slide = new_slide(WHITE)
add_title(slide, "Why the project changed: single-label was the bottleneck", "The model upgrade follows directly from error analysis.")
add_box(slide, 0.85, 1.65, 3.3, 1.6, LIGHT_BLUE)
add_text(slide, 1.05, 1.95, 2.85, 0.75, "P1 single-label model", 22, BLUE, True, PP_ALIGN.CENTER)
add_text(slide, 1.15, 2.72, 2.6, 0.28, "MY-TourXLM-R", 12, GREY, False, PP_ALIGN.CENTER)
add_arrow(slide, 4.25, 2.45, 5.35, 2.45)
add_box(slide, 5.5, 1.45, 2.45, 2.0, RGBColor(255, 245, 232))
add_text(slide, 5.75, 1.8, 1.95, 0.7, "46%", 36, ORANGE, True, PP_ALIGN.CENTER)
add_text(slide, 5.72, 2.48, 2.0, 0.45, "sampled errors were true multi-label cases", 11, GREY, False, PP_ALIGN.CENTER)
add_arrow(slide, 8.1, 2.45, 9.2, 2.45)
add_box(slide, 9.35, 1.65, 3.1, 1.6, MINT)
add_text(slide, 9.55, 1.95, 2.7, 0.75, "Round 5 upgrade", 22, TEAL, True, PP_ALIGN.CENTER)
add_text(slide, 9.7, 2.72, 2.4, 0.28, "MY-TourXLM-R-ML", 12, GREY, False, PP_ALIGN.CENTER)
add_text(slide, 1.1, 4.55, 11.2, 0.65, "The thesis should be presented as a problem-driven upgrade: the data showed that one review often has more than one valid complaint topic.", 20, NAVY, True, PP_ALIGN.CENTER)
add_footer(slide)

# 5 Model
slide = new_slide()
add_title(slide, "Model architecture: same comparison head, adapted encoder", "This is an encoder adaptation and task-formulation contribution, not a new transformer block.")
add_label_box(slide, 0.8, 1.55, 3.3, 1.85, "Baseline: XLM-R-ML", "xlm-roberta-base\n+ sigmoid multi-label head\n+ per-label thresholds", WHITE, BLUE)
add_label_box(slide, 5.0, 1.35, 3.4, 2.25, "Proposed: MY-TourXLM-R-ML", "MY-TourXLM-R encoder\n+ domain-adapted weights\n+ same sigmoid multi-label head\n+ same evaluation protocol", MINT, TEAL)
add_label_box(slide, 9.3, 1.55, 3.1, 1.85, "Output", "One review can receive one or more labels:\nfood, service, cleanliness, value, etc.", WHITE, ORANGE)
add_arrow(slide, 4.15, 2.45, 4.9, 2.45)
add_arrow(slide, 8.45, 2.45, 9.2, 2.45)
add_text(slide, 1.0, 4.35, 11.4, 0.45, "Core method references: XLM-R (Conneau et al., 2020), TAPT (Gururangan et al., 2020), multi-label classification (Han et al., 2023).", 13, GREY, False, PP_ALIGN.CENTER)
add_footer(slide)

# 6 Main result
slide = new_slide(WHITE)
add_title(slide, "Main result: Round 5 gives the first secure model improvement", "Five-seed paired bootstrap comparison on the 528-row test split.")
add_chart(
    slide,
    0.95,
    1.55,
    5.2,
    3.6,
    ["XLM-R-ML", "MY-TourXLM-R-ML"],
    [main["xlmr_ml"]["test_macro_f1_mean"], main["my_tourxlm_r_ml"]["test_macro_f1_mean"]],
    [BLUE, TEAL],
)
add_metric(slide, 7.1, 1.65, "+0.0212", "macro-F1 delta", MINT, TEAL)
add_metric(slide, 9.65, 1.65, "5 / 5", "seed wins", WHITE, ORANGE)
add_metric(slide, 7.1, 3.05, "[0.0071, 0.0351]", "95% CI", WHITE, BLUE)
add_metric(slide, 9.65, 3.05, "0.6844", "audit macro-F1", MINT, TEAL)
add_text(slide, 7.2, 4.75, 4.6, 0.6, "Claim: MY-TourXLM-R-ML significantly outperforms the direct XLM-R-ML baseline on the main multi-label test split.", 18, NAVY, True, PP_ALIGN.CENTER)
add_footer(slide)

# 7 Clean heldout
slide = new_slide()
add_title(slide, "Clean held-out check: useful, but not the main significance claim", "A smaller clean Round 5 test set confirms the positive direction.")
add_chart(
    slide,
    0.95,
    1.55,
    5.2,
    3.6,
    ["XLM-R-ML", "MY-TourXLM-R-ML"],
    [clean["xlmr_ml"]["test_macro_f1_mean"], clean["my_tourxlm_r_ml"]["test_macro_f1_mean"]],
    [BLUE, TEAL],
)
add_bullets(
    slide,
    7.0,
    1.65,
    5.5,
    3.4,
    "How to report this",
    [
        "Clean test macro-F1 reaches 0.6993.",
        "Macro-F1 CI still crosses zero because n=84.",
        "Use it as robustness evidence, not as the only claim.",
        "Main claim remains the 528-row test result.",
    ],
    TEAL,
)
add_footer(slide)

# 8 Negative findings
slide = new_slide(WHITE)
add_title(slide, "Negative findings are part of the contribution", "They explain why the final model should be multi-label, not more gated.")
add_label_box(slide, 0.75, 1.55, 3.7, 1.6, "Domain gates", "Hard gate and soft gate did not beat the stronger baselines. Domain identity was already easy to infer from text.", WHITE, ORANGE)
add_label_box(slide, 4.9, 1.55, 3.7, 1.6, "Focal / cue additions", "Extra objective or symbolic cue features did not become the final model. The gains were not secure enough.", WHITE, ORANGE)
add_label_box(slide, 9.05, 1.55, 3.5, 1.6, "Task formulation", "The secure improvement came from changing the task to multi-label and adding better labels.", MINT, TEAL)
add_text(slide, 1.0, 4.25, 11.2, 0.75, "Presentation wording: I did not hide failed variants. I used them to show why the final model design is justified.", 22, NAVY, True, PP_ALIGN.CENTER)
add_footer(slide)

# 9 Demo
slide = new_slide()
add_title(slide, "Demo: the prototype now uses the latest model", "The Streamlit app is aligned with the current final thesis result.")
add_label_box(slide, 0.8, 1.45, 3.4, 2.2, "Input", "A tourism review in English, Chinese, Malay, or mixed text.\n\nExample: dirty room + rude staff + poor food.", WHITE, BLUE)
add_arrow(slide, 4.35, 2.55, 5.1, 2.55)
add_label_box(slide, 5.25, 1.25, 3.45, 2.6, "Latest model", "app_upgrade.py loads:\nmodels/my_tourxlm_r_ml_round5_seed42\n\nIt predicts multiple complaint topics with probabilities and thresholds.", MINT, TEAL)
add_arrow(slide, 8.85, 2.55, 9.6, 2.55)
add_label_box(slide, 9.75, 1.45, 2.9, 2.2, "Output", "Sentiment\nComplaint state\nMulti-label topics\nGovernance action", WHITE, ORANGE)
add_text(slide, 1.0, 5.1, 11.2, 0.48, "Run command: streamlit run app_upgrade.py", 20, NAVY, True, PP_ALIGN.CENTER)
add_footer(slide)

# 10 Contributions
slide = new_slide(WHITE)
add_title(slide, "What the thesis has completed", "This is the final P1 story to present.")
add_bullets(
    slide,
    0.9,
    1.55,
    5.6,
    4.8,
    "Technical contributions",
    [
        "A multilingual Malaysian tourism review corpus.",
        "A verified complaint-topic benchmark.",
        "MY-TourXLM-R: tourism-adapted multilingual encoder.",
        "MY-TourXLM-R-ML: Round 5 multi-label extension.",
        "Five-seed paired-bootstrap evaluation.",
    ],
    BLUE,
)
add_bullets(
    slide,
    7.0,
    1.55,
    5.2,
    4.8,
    "Engineering contributions",
    [
        "SQLite-backed Streamlit research prototype.",
        "Latest transformer model loaded in the demo.",
        "Review-level topic probabilities and thresholds.",
        "Governance recommendation view.",
        "Clear separation of main claim and limitations.",
    ],
    TEAL,
)
add_footer(slide)

# 11 Talk track
slide = new_slide()
add_title(slide, "Suggested 8-minute talk track", "Use this order when presenting to the supervisor.")
steps = [
    ("1 min", "Problem and data"),
    ("1 min", "Sentiment task as support"),
    ("1.5 min", "Original MY-TourXLM-R and honest single-label result"),
    ("1.5 min", "Error analysis: why multi-label is needed"),
    ("1.5 min", "Round 5 model and significant result"),
    ("1 min", "Demo and next steps"),
]
y = 1.55
for time, label in steps:
    add_text(slide, 1.05, y, 1.2, 0.28, time, 14, TEAL, True)
    add_text(slide, 2.35, y, 9.5, 0.28, label, 14, NAVY)
    y += 0.65
add_footer(slide)

# 12 References
slide = new_slide(WHITE)
add_title(slide, "Key references", "Only the references needed for the live P1 explanation.")
refs = [
    "Conneau et al. (2020) - XLM-R multilingual representation learning.",
    "Gururangan et al. (2020) - task-adaptive pretraining.",
    "Han et al. (2023) - multi-label classification survey.",
    "Xu et al. (2022) - cross-lingual sentiment analysis survey.",
    "Wen et al. (2023); Zhang et al. (2024) - BERT-style models for online reviews and tourism.",
    "Lepagnol et al. (2024) - zero-shot classification limits.",
]
add_bullets(slide, 0.9, 1.55, 11.3, 4.9, "APA references are listed in the Word report", refs, BLUE)
add_footer(slide)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(OUT)
