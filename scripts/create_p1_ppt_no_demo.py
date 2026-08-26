from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "thesis_drafts" / "YANG_JIONG_P1_FINAL_PRESENTATION_PPTMASTER_QA_2026-06-12.pptx"
OUTPUT = ROOT / "thesis_drafts" / "YANG_JIONG_P1_FINAL_PRESENTATION_P1_OPENING_NO_DEMO_2026-07-02.pptx"


def rgb(hex_value: str) -> RGBColor:
    hex_value = hex_value.lstrip("#")
    return RGBColor(int(hex_value[:2], 16), int(hex_value[2:4], 16), int(hex_value[4:], 16))


def add_textbox(slide, left, top, width, height, text, font_size=18, color="#0B2239", bold=False):
    shape = slide.shapes.add_textbox(left, top, width, height)
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.name = "Aptos"
    p.font.bold = bold
    p.font.color.rgb = rgb(color)
    return shape


def add_card(slide, left, top, width, height, title, body, accent="#008C82"):
    card = slide.shapes.add_shape(1, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = rgb("#FFFFFF")
    card.line.color.rgb = rgb("#D5E2EA")
    card.line.width = Pt(1)

    bar = slide.shapes.add_shape(1, left, top, Inches(0.08), height)
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(accent)
    bar.line.fill.background()

    add_textbox(slide, left + Inches(0.18), top + Inches(0.13), width - Inches(0.3), Inches(0.28), title, 17, accent, True)
    add_textbox(slide, left + Inches(0.18), top + Inches(0.55), width - Inches(0.3), height - Inches(0.65), body, 15, "#0B2239", False)


def move_last_slide_before(prs: Presentation, target_index: int):
    sld_id_lst = prs.slides._sldIdLst
    last = list(sld_id_lst)[-1]
    sld_id_lst.remove(last)
    sld_id_lst.insert(target_index, last)


def update_references_number(prs: Presentation):
    refs = prs.slides[-1]
    for shape in refs.shapes:
        if hasattr(shape, "text") and shape.text.strip() == "16":
            shape.text = "17"


def build_model_explanation_slide(prs: Presentation):
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb("#F4F8FB")

    marker = slide.shapes.add_shape(5, Inches(0.55), Inches(0.34), Inches(0.5), Inches(0.34))
    marker.fill.solid()
    marker.fill.fore_color.rgb = rgb("#071D2B")
    marker.line.fill.background()
    marker.text = "16"
    marker.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    marker.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    marker.text_frame.paragraphs[0].font.size = Pt(15)
    marker.text_frame.paragraphs[0].font.bold = True
    marker.text_frame.paragraphs[0].font.color.rgb = rgb("#FFFFFF")

    add_textbox(slide, Inches(1.15), Inches(0.28), Inches(11.6), Inches(0.5),
                "Model Name Clarification", 27, "#071D2B", True)
    add_textbox(slide, Inches(1.16), Inches(0.82), Inches(11.4), Inches(0.35),
                "This slide explains the proposed model name once, so the terminology is clear before Q&A.", 14, "#38506A")

    add_textbox(slide, Inches(0.9), Inches(1.45), Inches(11.2), Inches(0.65),
                "MY-TourXLM-R-ML", 38, "#071D2B", True)
    add_textbox(slide, Inches(0.92), Inches(2.05), Inches(11.0), Inches(0.5),
                "(Malaysian tourism-adapted XLM-R for multi-label complaint topic identification)", 19, "#008C82", True)

    add_card(slide, Inches(0.95), Inches(3.0), Inches(2.75), Inches(1.25), "MY", "Malaysian context.", "#1E6FAE")
    add_card(slide, Inches(3.95), Inches(3.0), Inches(2.75), Inches(1.25), "Tour", "Tourism review domain.", "#008C82")
    add_card(slide, Inches(6.95), Inches(3.0), Inches(2.75), Inches(1.25), "XLM-R", "XLM-RoBERTa multilingual encoder.", "#071D2B")
    add_card(slide, Inches(9.95), Inches(3.0), Inches(2.75), Inches(1.25), "ML", "Multi-label complaint output.", "#D89A00")

    add_textbox(slide, Inches(1.05), Inches(4.95), Inches(11.1), Inches(0.9),
                "In simple terms, the model keeps the XLM-R architecture, adapts the encoder to Malaysian tourism text, "
                "and predicts more than one complaint topic when a review contains several issues.", 18, "#0B2239")

    add_textbox(slide, Inches(1.05), Inches(6.03), Inches(11.1), Inches(0.5),
                "P1 focus: research problem, objectives, literature gap, methodology, dataset design, and preliminary feasibility result. "
                "The live system demonstration is reserved for later stages.", 14, "#38506A")

    move_last_slide_before(prs, 15)
    update_references_number(prs)


def tune_existing_readability(prs):
    # Reuse the readable sizing from the previous PPT without adding any demo screenshot.
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from tune_p1_ppt_readability import (
        tune_literature_slides,
        tune_gap_slide,
        tune_method_overview,
        tune_method_justification,
        tune_dataset_slide,
        tune_results_slide,
        tune_conclusion_and_model_slide,
    )

    tune_literature_slides(prs)
    tune_gap_slide(prs)
    tune_method_overview(prs)
    tune_method_justification(prs)
    tune_dataset_slide(prs)
    tune_results_slide(prs)
    # Only conclusion exists before adding the model slide; tune its cards.
    slide = prs.slides[14]
    for idx, shape in enumerate(slide.shapes):
        if not hasattr(shape, "text") or not shape.text.strip():
            continue
        if idx in [4, 5, 6]:
            from tune_p1_ppt_readability import set_text_size, set_margins
            set_text_size(shape, 12.3)
            set_margins(shape)
        elif idx == 7:
            from tune_p1_ppt_readability import set_text_size, set_margins
            set_text_size(shape, 12.2)
            set_margins(shape)


def main():
    prs = Presentation(INPUT)
    tune_existing_readability(prs)
    build_model_explanation_slide(prs)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
