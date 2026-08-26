from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "thesis_drafts" / "YANG_JIONG_P1_FINAL_PRESENTATION_PPTMASTER_QA_2026-06-12.pptx"
OUTPUT = ROOT / "thesis_drafts" / "YANG_JIONG_P1_FINAL_PRESENTATION_WITH_MODEL_DEMO_2026-06-27.pptx"
SRC_SCREENSHOT = ROOT / "docs" / "software_engineering_materials" / "screenshots" / "review_lab_round11_output.png"
CROPPED = ROOT / "thesis_drafts" / "p1_model_demo_snapshot_cropped_2026-06-27.png"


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

    add_textbox(slide, left + Inches(0.18), top + Inches(0.12), width - Inches(0.3), Inches(0.28), title, 14, accent, True)
    add_textbox(slide, left + Inches(0.18), top + Inches(0.50), width - Inches(0.3), height - Inches(0.62), body, 12, "#0B2239", False)


def crop_demo_screenshot():
    img = Image.open(SRC_SCREENSHOT)
    # Remove Streamlit navigation and keep the working demo area from input to model output.
    cropped = img.crop((300, 70, 1410, 1390))
    CROPPED.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(CROPPED)


def fit_picture(slide, image_path, left, top, max_width, max_height):
    with Image.open(image_path) as img:
        width_px, height_px = img.size
    ratio = width_px / height_px
    frame_ratio = max_width / max_height
    if ratio >= frame_ratio:
        width = max_width
        height = int(max_width / ratio)
    else:
        height = max_height
        width = int(max_height * ratio)
    pic = slide.shapes.add_picture(str(image_path), left, top, width=width, height=height)
    return pic


def move_last_slide_before(prs: Presentation, target_index: int):
    sld_id_lst = prs.slides._sldIdLst
    last = list(sld_id_lst)[-1]
    sld_id_lst.remove(last)
    sld_id_lst.insert(target_index, last)


def update_references_number(prs: Presentation):
    # After inserting a new slide before References, update the visible page number only.
    refs = prs.slides[-1]
    for shape in refs.shapes:
        if hasattr(shape, "text") and shape.text.strip() == "16":
            shape.text = "17"


def build():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)
    if not SRC_SCREENSHOT.exists():
        raise FileNotFoundError(SRC_SCREENSHOT)

    crop_demo_screenshot()

    prs = Presentation(INPUT)
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    sw, sh = prs.slide_width, prs.slide_height

    # Background
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = rgb("#F4F8FB")

    # Page marker and title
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
                "Model Name and Prototype Snapshot", 24, "#071D2B", True)
    add_textbox(slide, Inches(1.16), Inches(0.82), Inches(11.4), Inches(0.35),
                "The model name is explained once here; the prototype screenshot shows the working demo interface.", 13, "#38506A")

    # Left model explanation block
    add_textbox(slide, Inches(0.7), Inches(1.42), Inches(5.5), Inches(0.52),
                "MY-TourXLM-R-ML", 31, "#071D2B", True)
    add_textbox(slide, Inches(0.72), Inches(1.94), Inches(5.8), Inches(0.45),
                "(Malaysian tourism-adapted XLM-R for multi-label complaint topic identification)", 14, "#008C82", True)

    add_card(
        slide,
        Inches(0.72),
        Inches(2.62),
        Inches(2.6),
        Inches(1.05),
        "MY",
        "Malaysian context.",
        "#1E6FAE",
    )
    add_card(
        slide,
        Inches(3.55),
        Inches(2.62),
        Inches(2.6),
        Inches(1.05),
        "Tour",
        "Tourism review domain.",
        "#008C82",
    )
    add_card(
        slide,
        Inches(0.72),
        Inches(3.95),
        Inches(2.6),
        Inches(1.1),
        "XLM-R",
        "XLM-RoBERTa multilingual encoder.",
        "#071D2B",
    )
    add_card(
        slide,
        Inches(3.55),
        Inches(3.95),
        Inches(2.6),
        Inches(1.1),
        "ML",
        "Multi-label complaint output.",
        "#D89A00",
    )

    add_textbox(slide, Inches(0.72), Inches(5.55), Inches(5.55), Inches(0.55),
                "Purpose: adapt XLM-R to Malaysian tourism text, then predict more than one complaint topic when needed.", 12.5, "#0B2239")

    # Right screenshot block
    frame = slide.shapes.add_shape(1, Inches(6.65), Inches(1.42), Inches(6.05), Inches(4.65))
    frame.fill.solid()
    frame.fill.fore_color.rgb = rgb("#FFFFFF")
    frame.line.color.rgb = rgb("#D5E2EA")
    frame.line.width = Pt(1)
    add_textbox(slide, Inches(6.9), Inches(1.56), Inches(5.55), Inches(0.3),
                "Prototype demo view", 16, "#071D2B", True)
    fit_picture(slide, CROPPED, Inches(6.9), Inches(1.96), Inches(5.55), Inches(3.75))

    add_textbox(slide, Inches(6.9), Inches(6.27), Inches(5.55), Inches(0.45),
                "Note: this screenshot shows the prototype. The P1 statistical claim remains the Round 5 controlled-test result.", 10.5, "#38506A")

    # Put the new slide before References.
    move_last_slide_before(prs, 15)
    update_references_number(prs)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
