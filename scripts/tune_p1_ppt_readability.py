from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "thesis_drafts" / "YANG_JIONG_P1_FINAL_PRESENTATION_WITH_MODEL_DEMO_2026-06-27.pptx"
OUTPUT = ROOT / "thesis_drafts" / "YANG_JIONG_P1_FINAL_PRESENTATION_WITH_MODEL_DEMO_READABILITY_2026-06-27.pptx"


def set_text_size(shape, size, bold=None):
    if not hasattr(shape, "text_frame"):
        return
    tf = shape.text_frame
    tf.word_wrap = True
    for paragraph in tf.paragraphs:
        paragraph.font.size = Pt(size)
        if bold is not None:
            paragraph.font.bold = bold
        for run in paragraph.runs:
            run.font.size = Pt(size)
            if bold is not None:
                run.font.bold = bold


def set_margins(shape, left=0.05, right=0.05, top=0.03, bottom=0.03):
    if not hasattr(shape, "text_frame"):
        return
    tf = shape.text_frame
    tf.margin_left = Inches(left)
    tf.margin_right = Inches(right)
    tf.margin_top = Inches(top)
    tf.margin_bottom = Inches(bottom)


def tune_literature_slides(prs):
    # Slides 6-8: four large cards. Their original body text was readable but too small.
    for slide_no in [6, 7, 8]:
        slide = prs.slides[slide_no - 1]
        for idx, shape in enumerate(slide.shapes):
            if not hasattr(shape, "text") or not shape.text.strip():
                continue
            if idx in [7, 11, 15, 19]:
                set_text_size(shape, 14.5, bold=True)
                set_margins(shape)
            elif idx in [8, 12, 16, 20]:
                set_text_size(shape, 13.4)
                set_margins(shape, top=0.02, bottom=0.02)


def tune_gap_slide(prs):
    slide = prs.slides[8]  # Slide 9
    for idx, shape in enumerate(slide.shapes):
        if not hasattr(shape, "text") or not shape.text.strip():
            continue
        if idx in [7, 11, 15, 19]:
            set_text_size(shape, 14.5, bold=True)
            set_margins(shape)
        elif idx in [8, 12, 16]:
            set_text_size(shape, 12.8)
            set_margins(shape)
        elif idx == 20:
            set_text_size(shape, 13.2)
            set_margins(shape)


def tune_method_overview(prs):
    slide = prs.slides[9]  # Slide 10
    for idx, shape in enumerate(slide.shapes):
        if not hasattr(shape, "text") or not shape.text.strip():
            continue
        if idx in [7, 11, 15, 19, 23]:
            set_text_size(shape, 13.2, bold=True)
            set_margins(shape)
        elif idx in [8, 12, 16, 20, 24]:
            set_text_size(shape, 12.1)
            set_margins(shape)
        elif idx in [29, 33, 37, 41]:
            set_text_size(shape, 12.4, bold=True)
            set_margins(shape)
        elif idx in [30, 34, 38, 42]:
            set_text_size(shape, 11.8)
            set_margins(shape)


def tune_method_justification(prs):
    slide = prs.slides[11]  # Slide 12
    for idx, shape in enumerate(slide.shapes):
        if not hasattr(shape, "text") or not shape.text.strip():
            continue
        if idx in [7, 13, 19, 25, 31]:
            set_text_size(shape, 12.7, bold=True)
        elif idx in [8, 14, 20, 26, 32]:
            set_text_size(shape, 12.4)
        elif idx in [9, 15, 21, 27, 33]:
            set_text_size(shape, 12.4)
        elif idx in [10, 16, 22, 28, 34]:
            set_text_size(shape, 12.1)
        set_margins(shape)


def tune_dataset_slide(prs):
    slide = prs.slides[12]  # Slide 13
    for idx, shape in enumerate(slide.shapes):
        if not hasattr(shape, "text") or not shape.text.strip():
            continue
        if idx in [5, 7, 9, 11]:
            set_text_size(shape, 23, bold=True)
        elif idx in [6, 8, 10, 12]:
            set_text_size(shape, 12.0)
        elif idx in [15, 19, 23, 27, 31, 35, 39]:
            set_text_size(shape, 12.8, bold=True)
        elif idx in [16, 20, 24, 28, 32, 36]:
            set_text_size(shape, 11.8)
        elif idx == 40:
            set_text_size(shape, 11.7)
        set_margins(shape)


def tune_results_slide(prs):
    slide = prs.slides[13]  # Slide 14
    for idx, shape in enumerate(slide.shapes):
        if not hasattr(shape, "text") or not shape.text.strip():
            continue
        if idx in [8, 11, 14]:
            set_text_size(shape, 11.8)
        elif idx in [7, 10, 13]:
            set_text_size(shape, 12.2)
        elif idx == 15:
            set_text_size(shape, 11.8)
            # Give the explanatory note a little more height.
            shape.height = Inches(0.72)
        set_margins(shape)


def tune_conclusion_and_model_slide(prs):
    # Slide 15 conclusion cards.
    slide = prs.slides[14]
    for idx, shape in enumerate(slide.shapes):
        if not hasattr(shape, "text") or not shape.text.strip():
            continue
        if idx in [4, 5, 6]:
            set_text_size(shape, 12.3)
        elif idx == 7:
            set_text_size(shape, 12.2)
        set_margins(shape)

    # Slide 16 model explanation cards: there is unused white space, so enlarge the text.
    slide = prs.slides[15]
    for idx, shape in enumerate(slide.shapes):
        if not hasattr(shape, "text") or not shape.text.strip():
            continue
        if shape.text.strip() in {"MY", "Tour", "XLM-R", "ML"}:
            set_text_size(shape, 16.5, bold=True)
        elif shape.text.strip() in {
            "Malaysian context.",
            "Tourism review domain.",
            "XLM-RoBERTa multilingual encoder.",
            "Multi-label complaint output.",
        }:
            set_text_size(shape, 14.3)
        elif shape.text.strip().startswith("Purpose:"):
            set_text_size(shape, 13.8)
        set_margins(shape)


def main():
    prs = Presentation(INPUT)
    tune_literature_slides(prs)
    tune_gap_slide(prs)
    tune_method_overview(prs)
    tune_method_justification(prs)
    tune_dataset_slide(prs)
    tune_results_slide(prs)
    tune_conclusion_and_model_slide(prs)
    prs.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
