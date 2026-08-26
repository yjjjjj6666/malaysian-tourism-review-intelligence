from __future__ import annotations

import argparse
import csv
import shutil
import statistics
from copy import deepcopy
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Cm, Inches, Pt, RGBColor
from docx.text.paragraph import Paragraph


LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]

CONTROLLED_ROOT = Path(
    "results/path_ab_native_malay_v2_20260807/v2_augmented_topic_5seed"
)
ROUND10_SOURCE = Path(
    "results/hybrid_v2gate_r11topic_20260808/"
    "round10_round9_vs_v2_per_label_attribution.csv"
)

FIGURE_43 = "Figure 4.3: Controlled per-label F1 comparison on the final v2 benchmark."
FIGURE_44 = "Figure 4.4: Round 10 per-label recall attribution across model generations."


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("C:/Windows/Fonts/timesbd.ttf" if bold else "C:/Windows/Fonts/times.ttf"),
        Path("C:/Windows/Fonts/cambriab.ttf" if bold else "C:/Windows/Fonts/cambria.ttc"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default(size=size)


def set_run_font(run, size: int, *, bold: bool = False) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.get_or_add_rPr().rFonts.set(
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia",
        "Times New Roman",
    )


def set_cell_text(cell, text: str) -> None:
    cell.text = text
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    for paragraph in cell.paragraphs:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        for run in paragraph.runs:
            set_run_font(run, 9)


def insert_paragraph_after(paragraph: Paragraph, text: str = "") -> Paragraph:
    new_node = OxmlElement("w:p")
    paragraph._p.addnext(new_node)
    new_paragraph = Paragraph(new_node, paragraph._parent)
    if text:
        new_paragraph.add_run(text)
    return new_paragraph


def clone_body_paragraph_after(anchor: Paragraph, template: Paragraph, text: str) -> Paragraph:
    paragraph = insert_paragraph_after(anchor)
    if template._p.pPr is not None:
        paragraph._p.insert(0, deepcopy(template._p.pPr))
    run = paragraph.add_run(text)
    set_run_font(run, 12)
    run.font.color.rgb = RGBColor(0, 0, 0)
    paragraph.style = template.style
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.line_spacing = 2.0
    paragraph.paragraph_format.first_line_indent = Cm(1.27)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    return paragraph


def add_picture_after(
    paragraph: Paragraph,
    image_path: Path,
    *,
    alt_text: str,
) -> Paragraph:
    picture_paragraph = insert_paragraph_after(paragraph)
    picture_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture_paragraph.paragraph_format.line_spacing = 1.0
    picture_paragraph.paragraph_format.first_line_indent = Cm(0)
    picture_paragraph.paragraph_format.space_before = Pt(6)
    picture_paragraph.paragraph_format.space_after = Pt(3)
    picture_paragraph.paragraph_format.keep_with_next = True
    shape = picture_paragraph.add_run().add_picture(str(image_path), width=Inches(6.15))
    shape._inline.docPr.set("descr", alt_text)
    shape._inline.docPr.set("title", alt_text)
    return picture_paragraph


def add_caption_after(paragraph: Paragraph, text: str, document: Document) -> Paragraph:
    caption = insert_paragraph_after(paragraph)
    caption.style = document.styles["Caption"]
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.line_spacing = 1.0
    caption.paragraph_format.first_line_indent = Cm(0)
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(6)
    run = caption.add_run(text)
    set_run_font(run, 12, bold=True)
    run.font.color.rgb = RGBColor(79, 129, 189)
    return caption


def f1_for_rows(rows: list[dict[str, str]], label: str) -> tuple[float, int]:
    truth_key = f"ml_{label}"
    pred_key = f"pred_{label}"
    truth = [int(float(row[truth_key])) for row in rows]
    pred = [int(float(row[pred_key])) for row in rows]
    tp = sum(y == 1 and p == 1 for y, p in zip(truth, pred))
    fp = sum(y == 0 and p == 1 for y, p in zip(truth, pred))
    fn = sum(y == 1 and p == 0 for y, p in zip(truth, pred))
    denominator = 2 * tp + fp + fn
    return (2 * tp / denominator if denominator else 0.0), sum(truth)


def controlled_per_label_metrics(project_root: Path) -> dict[str, dict[str, dict[str, float]]]:
    root = project_root / CONTROLLED_ROOT
    output: dict[str, dict[str, dict[str, float]]] = {}
    for model in ("xlmr_ml", "my_tourxlm_r_ml"):
        by_label: dict[str, list[float]] = {label: [] for label in LABELS}
        support: dict[str, int] | None = None
        files = sorted((root / model).glob("seed_*/test_predictions.csv"))
        if len(files) != 5:
            raise ValueError(f"Expected five controlled prediction files for {model}; found {len(files)}")
        for path in files:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            current_support: dict[str, int] = {}
            for label in LABELS:
                f1, count = f1_for_rows(rows, label)
                by_label[label].append(f1)
                current_support[label] = count
            if support is None:
                support = current_support
            elif support != current_support:
                raise ValueError("Controlled label support differs across seed prediction files")
        assert support is not None
        output[model] = {
            label: {
                "mean": statistics.mean(by_label[label]),
                "std": statistics.pstdev(by_label[label]),
                "support": float(support[label]),
            }
            for label in LABELS
        }

    expected = {
        "food": 0.7730,
        "service": 0.6959,
        "facility_condition": 0.7898,
        "cleanliness": 0.7689,
        "value": 0.8287,
        "location_access": 0.6995,
        "other": 0.4297,
    }
    for label, expected_value in expected.items():
        actual = output["my_tourxlm_r_ml"][label]["mean"]
        if round(actual, 4) != expected_value:
            raise ValueError(f"Unexpected final v2 {label} F1: {actual}")
    return output


def load_round10_metrics(project_root: Path) -> list[dict[str, str]]:
    source = project_root / ROUND10_SOURCE
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if [row["label"] for row in rows] != LABELS:
        raise ValueError("Unexpected Round 10 label order")
    value_row = next(row for row in rows if row["label"] == "value")
    if (
        int(value_row["support"]) != 111
        or round(float(value_row["round9_recall"]), 4) != 0.4324
        or round(float(value_row["v2_recall"]), 4) != 0.3333
    ):
        raise ValueError("Round 10 value attribution does not match the frozen evidence")
    return rows


def draw_grid(
    draw: ImageDraw.ImageDraw,
    *,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    maximum: float,
    tick_step: float,
    tick_font: ImageFont.FreeTypeFont,
) -> None:
    tick = 0.0
    while tick <= maximum + 1e-9:
        x = x0 + int((x1 - x0) * tick / maximum)
        draw.line((x, y0, x, y1), fill="#D9E0E7", width=2)
        text = f"{tick:.1f}"
        box = draw.textbbox((0, 0), text, font=tick_font)
        draw.text((x - (box[2] - box[0]) / 2, y1 + 18), text, font=tick_font, fill="#334155")
        tick += tick_step


def draw_controlled_figure(metrics: dict, output: Path) -> None:
    width, height = 2600, 1500
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(52, bold=True)
    subtitle_font = load_font(31)
    label_font = load_font(32, bold=True)
    value_font = load_font(27)
    tick_font = load_font(25)
    note_font = load_font(25)

    draw.text((130, 70), "Controlled test performance by complaint label", font=title_font, fill="#17324D")
    draw.text(
        (130, 138),
        "Direct XLM-R-ML and MY-TourXLM-R-ML v2; five-seed mean F1 with +/-1 SD",
        font=subtitle_font,
        fill="#475569",
    )

    x0, x1 = 650, 2300
    y0, y1 = 280, 1190
    draw_grid(draw, x0=x0, x1=x1, y0=y0, y1=y1, maximum=0.9, tick_step=0.1, tick_font=tick_font)
    draw.text((x0 + 650, 1260), "F1", font=label_font, fill="#334155")

    baseline_color = "#5B6F8A"
    v2_color = "#0F766E"
    bar_height = 34
    group_height = 122
    for index, label in enumerate(LABELS):
        group_y = y0 + 18 + index * group_height
        support = int(metrics["my_tourxlm_r_ml"][label]["support"])
        display = label.replace("_", " ")
        label_text = f"{display} (n={support})"
        label_box = draw.textbbox((0, 0), label_text, font=label_font)
        label_width = label_box[2] - label_box[0]
        draw.text((x0 - 35 - label_width, group_y + 19), label_text, font=label_font, fill="#1F2937")
        for offset, model, color in (
            (5, "xlmr_ml", baseline_color),
            (52, "my_tourxlm_r_ml", v2_color),
        ):
            mean = metrics[model][label]["mean"]
            std = metrics[model][label]["std"]
            y = group_y + offset
            end = x0 + int((x1 - x0) * mean / 0.9)
            draw.rounded_rectangle((x0, y, end, y + bar_height), radius=9, fill=color)
            center_y = y + bar_height // 2
            low = x0 + int((x1 - x0) * max(0.0, mean - std) / 0.9)
            high = x0 + int((x1 - x0) * min(0.9, mean + std) / 0.9)
            draw.line((low, center_y, high, center_y), fill="#111827", width=3)
            draw.line((low, center_y - 8, low, center_y + 8), fill="#111827", width=3)
            draw.line((high, center_y - 8, high, center_y + 8), fill="#111827", width=3)
            draw.text((max(end, high) + 14, y + 1), f"{mean:.3f}", font=value_font, fill="#111827")

    legend_y = 205
    draw.rounded_rectangle((130, legend_y, 165, legend_y + 30), radius=5, fill=baseline_color)
    draw.text((180, legend_y - 2), "XLM-R-ML", font=note_font, fill="#334155")
    draw.rounded_rectangle((420, legend_y, 455, legend_y + 30), radius=5, fill=v2_color)
    draw.text((470, legend_y - 2), "MY-TourXLM-R-ML v2", font=note_font, fill="#334155")
    draw.text(
        (130, 1405),
        "Support is fixed across seeds. Label-level differences are descriptive; no separate per-label significance claim is made.",
        font=note_font,
        fill="#475569",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, dpi=(300, 300), optimize=True)


def draw_round10_figure(rows: list[dict[str, str]], output: Path) -> None:
    width, height = 2600, 1500
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = load_font(52, bold=True)
    subtitle_font = load_font(31)
    label_font = load_font(32, bold=True)
    value_font = load_font(27)
    tick_font = load_font(25)
    note_font = load_font(25)

    draw.text((130, 70), "Round 10 recall attribution by complaint label", font=title_font, fill="#17324D")
    draw.text(
        (130, 138),
        "Frozen seed-42 cross-generation diagnostic; thresholds were not tuned on Round 10",
        font=subtitle_font,
        fill="#475569",
    )

    x0, x1 = 700, 2220
    y0, y1 = 280, 1190
    draw_grid(draw, x0=x0, x1=x1, y0=y0, y1=y1, maximum=1.0, tick_step=0.1, tick_font=tick_font)
    draw.text((x0 + 650, 1260), "Recall", font=label_font, fill="#334155")

    round9_color = "#6B7280"
    v2_color = "#C56A2D"
    bar_height = 34
    group_height = 122
    for index, row in enumerate(rows):
        label = row["label"]
        support = int(row["support"])
        group_y = y0 + 18 + index * group_height
        label_text = f"{label.replace('_', ' ')} (n={support})"
        label_box = draw.textbbox((0, 0), label_text, font=label_font)
        label_width = label_box[2] - label_box[0]
        draw.text((x0 - 35 - label_width, group_y + 19), label_text, font=label_font, fill="#1F2937")
        if support == 0:
            draw.text((x0 + 20, group_y + 34), "not estimable", font=value_font, fill="#64748B")
            continue
        round9 = float(row["round9_recall"])
        v2 = float(row["v2_recall"])
        for offset, value, color in ((5, round9, round9_color), (52, v2, v2_color)):
            y = group_y + offset
            end = x0 + int((x1 - x0) * value)
            draw.rounded_rectangle((x0, y, end, y + bar_height), radius=9, fill=color)
            draw.text((end + 14, y + 1), f"{value:.3f}", font=value_font, fill="#111827")
        delta = v2 - round9
        delta_color = "#0F766E" if delta > 0 else "#B42318" if delta < 0 else "#475569"
        draw.text((2320, group_y + 25), f"{delta:+.3f}", font=value_font, fill=delta_color)

    legend_y = 205
    draw.rounded_rectangle((130, legend_y, 165, legend_y + 30), radius=5, fill=round9_color)
    draw.text((180, legend_y - 2), "Round 9", font=note_font, fill="#334155")
    draw.rounded_rectangle((385, legend_y, 420, legend_y + 30), radius=5, fill=v2_color)
    draw.text((435, legend_y - 2), "Final v2", font=note_font, fill="#334155")
    draw.text((2300, legend_y - 2), "Delta", font=note_font, fill="#334155")
    draw.text(
        (130, 1405),
        "Cleanliness has zero positive rows and is not estimable. This cross-generation comparison is diagnostic, not a causal encoder estimate.",
        font=note_font,
        fill="#475569",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, dpi=(300, 300), optimize=True)


def find_historical_table(document: Document):
    for table in document.tables:
        headers = tuple(cell.text.strip() for cell in table.rows[0].cells)
        if headers == ("Experiment", "Scope and purpose", "Observed result", "Final interpretation"):
            return table
    raise ValueError("Table 4.12 was not found")


def update_historical_table(document: Document) -> None:
    table = find_historical_table(document)
    rows = {row.cells[0].text.strip(): row for row in table.rows[1:]}
    lams = rows["Historical LAMS sentiment variants"]
    set_cell_text(
        lams.cells[1],
        "Five-seed follow-up of LAMS and LangGate on the superseded, leakage-affected row-level sentiment split.",
    )
    set_cell_text(
        lams.cells[2],
        "Five-seed LAMS-mBERT 0.7593 +/- 0.0094 versus plain mBERT 0.7668; paired bootstrap delta -0.0072, 95% CI [-0.0512, 0.0210], and 0 of 5 seeds favour LAMS. Five-seed XLM-R + LangGate 0.7260 +/- 0.0032 versus plain XLM-R 0.7248. Earlier single-run development had favoured LAMS-mBERT at 0.7744.",
    )
    set_cell_text(
        lams.cells[3],
        "The single-run advantage did not reproduce under five seeds. Negative finding; not carried into the grouped RQ1 benchmark. Both results use the superseded, leakage-affected row-level split.",
    )

    hard_vote = rows["Historical six-variant hard vote"]
    set_cell_text(
        hard_vote.cells[2],
        "0.6549 -> 0.6715; delta +0.0165 computed on unrounded predictions; 95% CI [-0.0009, 0.0361].",
    )
    domain = rows["Historical domain, DAG, and focal variants"]
    set_cell_text(
        domain.cells[2],
        "Domain-Gated 0.6328; DAG 0.6513 vs 0.6549, CI [-0.0317, 0.0256]; focal 0.6362 vs 0.6430, delta -0.0069.",
    )


def add_static_figure_entries(document: Document) -> None:
    chapter_one = next(
        index
        for index, paragraph in enumerate(document.paragraphs)
        if paragraph.text.strip().startswith("CHAPTER 1:")
    )
    list_texts = [paragraph.text.strip() for paragraph in document.paragraphs[:chapter_one]]
    if any(text.startswith(FIGURE_43) for text in list_texts) and any(
        text.startswith(FIGURE_44) for text in list_texts
    ):
        return
    candidates = [
        paragraph
        for paragraph in document.paragraphs[:chapter_one]
        if paragraph.text.strip().startswith("Figure 4.2:")
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected one Figure 4.2 static-list entry; found {len(candidates)}")
    anchor = candidates[0]
    for title in (FIGURE_43, FIGURE_44):
        new_paragraph = insert_paragraph_after(anchor)
        if anchor._p.pPr is not None:
            new_paragraph._p.insert(0, deepcopy(anchor._p.pPr))
        run = new_paragraph.add_run(f"{title} 0")
        if anchor.runs and anchor.runs[0]._r.rPr is not None:
            run._r.insert(0, deepcopy(anchor.runs[0]._r.rPr))
        else:
            set_run_font(run, 12)
        anchor = new_paragraph


def add_explanatory_figures(document: Document, figure_43: Path, figure_44: Path) -> None:
    if any(paragraph.text.strip() == FIGURE_43 for paragraph in document.paragraphs):
        return
    target = next(
        paragraph
        for paragraph in document.paragraphs
        if paragraph.text.strip().startswith("On the final v2 controlled test, five-seed mean per-label F1")
    )
    target.text = (
        "On the final v2 controlled test, five-seed mean per-label F1 and support are: food "
        "0.7730 (152), service 0.6959 (78), facility_condition 0.7898 (122), cleanliness "
        "0.7689 (112), value 0.8287 (118), location_access 0.6995 (47), and other 0.4297 "
        "(34). The residual weakness is concentrated most clearly in other, while service and "
        "location_access also remain below the stronger operational labels. Figure 4.3 compares "
        "the same five-seed means with the direct XLM-R-ML baseline. Final v2 is higher on six "
        "labels and slightly lower on value. These label-level differences are descriptive; no "
        "separate per-label significance claim is made."
    )
    for run in target.runs:
        set_run_font(run, 12)

    picture_43 = add_picture_after(
        target,
        figure_43,
        alt_text=(
            "Grouped horizontal bar chart comparing five-seed per-label F1 for direct XLM-R-ML "
            "and MY-TourXLM-R-ML v2 on seven complaint labels, with support counts and standard-deviation whiskers."
        ),
    )
    caption_43 = add_caption_after(picture_43, FIGURE_43, document)
    round10_paragraph = clone_body_paragraph_after(
        caption_43,
        target,
        "Round 10 adds a different failure pattern: recall falls for food, facility_condition, "
        "location_access, and value, including value with support 111. Figure 4.4 shows the "
        "frozen seed-42 cross-generation attribution. Service and other improve, cleanliness is "
        "not estimable because support is zero, and no threshold was selected on Round 10. This "
        "diagnostic comparison changes model generation and data history, so it is not a "
        "controlled causal estimate. Final v2 error interpretation is therefore label- and "
        "distribution-specific.",
    )
    picture_44 = add_picture_after(
        round10_paragraph,
        figure_44,
        alt_text=(
            "Grouped horizontal bar chart comparing Round 9 and final v2 recall on the frozen Round 10 set, "
            "with per-label support and recall differences; cleanliness is marked not estimable because support is zero."
        ),
    )
    add_caption_after(picture_44, FIGURE_44, document)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply source-verified fifth-review fixes to P2.")
    parser.add_argument("document", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--figures-dir", type=Path, default=Path("P2/figures"))
    args = parser.parse_args()

    project_root = Path.cwd().resolve()
    input_path = args.document.resolve()
    output_path = args.out.resolve()
    figures_dir = args.figures_dir.resolve()
    figure_43 = figures_dir / "figure_4_3_controlled_per_label_f1.png"
    figure_44 = figures_dir / "figure_4_4_round10_recall_attribution.png"

    controlled = controlled_per_label_metrics(project_root)
    round10 = load_round10_metrics(project_root)
    draw_controlled_figure(controlled, figure_43)
    draw_round10_figure(round10, figure_44)

    if input_path == output_path:
        temporary = output_path.with_suffix(".fifth_review_tmp.docx")
        shutil.copy2(input_path, temporary)
        document = Document(temporary)
    else:
        temporary = output_path
        document = Document(input_path)

    update_historical_table(document)
    add_explanatory_figures(document, figure_43, figure_44)
    add_static_figure_entries(document)
    document.core_properties.subject = "Master of Artificial Intelligence Research Project P2"
    document.core_properties.keywords = (
        "multilingual text mining; multi-label complaint classification; Malaysian tourism reviews; "
        "domain-adapted XLM-R; paired bootstrap confidence intervals"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(temporary)
    if temporary != output_path:
        temporary.replace(output_path)

    print(f"Updated document: {output_path}")
    print(f"Figure 4.3: {figure_43}")
    print(f"Figure 4.4: {figure_44}")


if __name__ == "__main__":
    main()
