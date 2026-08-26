from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches


ROOT = Path(__file__).resolve().parents[1]
INPUT_DOC = ROOT / "results" / "YANG_JIONG_P1_v4_Final_completed.docx"
OUTPUT_DOC = ROOT / "results" / "YANG_JIONG_P1_Final_master_2026-04-18.docx"
COPY_TO_DESKTOP = ROOT.parent / "YANG_JIONG_P1_Final_master_2026-04-18.docx"

ARCH = ROOT / "results" / "figures" / "final" / "system_architecture_thesis_final.png"
FIG_NEUTRAL = ROOT / "results" / "figures" / "neutral_class_performance.png"
FIG_COMPLAINT = ROOT / "results" / "figures" / "complaint_state_confusion_matrix.png"
FIG_THEME_SHIFT = ROOT / "results" / "figures" / "theme_shift_early_vs_recent.png"
FIG_DASH = ROOT / "results" / "screenshots" / "review_intelligence_lab.png"


TITLE = (
    "Malaysian Tourism Review Intelligence System: Multilingual Sentiment Analysis, "
    "Complaint-State Detection, Theme Routing, and Governance Support"
)

ABSTRACT = (
    "Tourism platforms in Malaysia receive a large volume of public reviews every day, "
    "and these reviews are written in English, Chinese, Malay, and mixed combinations of "
    "these languages. Manual reading is not practical at this scale. This proposal presents "
    "a multilingual tourism review intelligence system and reports the current results of a "
    "strong working prototype. The system integrates 21,532 reviews from Google Play, "
    "Tripadvisor, and Google Reviews and converts raw text into structured signals for "
    "service monitoring and governance support. The study compares four sentiment models "
    "under the same train, validation, and test split: TF-IDF with LinearSVC, TF-IDF with "
    "MultinomialNB, multilingual BERT (mBERT), and XLM-RoBERTa (XLM-R). The final model is "
    "selected only from held-out test performance, and mBERT performs best with a test "
    "accuracy of 0.9291 and a test macro-F1 of 0.7668. The system then extends beyond "
    "sentiment labels through three additional layers. A complaint-state layer identifies "
    "general opinions, direct complaints, and unresolved or escalated cases, reaching an "
    "accuracy of 0.9222 and a macro-F1 of 0.9211 on a manually reviewed sample of 90 cases. "
    "A theme-routing layer organizes complaints into eight operational categories, with "
    "Booking, Refund, and Reservation problems accounting for 37.78% of assigned complaints. "
    "A time-intelligence and governance layer tracks recent 90-day patterns, maps themes to "
    "responsible teams, and generates action-oriented recommendations. The prototype is "
    "supported by a SQLite database, interactive dashboard pages, and a software testing "
    "package in which 40 tests run and 40 pass. These current results show that a useful "
    "tourism review system needs more than sentiment labels and that multilingual transformer "
    "models provide the strongest base for this task."
)

KEYWORDS = (
    "Keywords: multilingual sentiment analysis, Malaysian tourism reviews, mBERT, "
    "complaint-state analysis, governance support"
)


def remove_paragraph(paragraph):
    p = paragraph._element
    p.getparent().remove(p)
    p._p = p._element = None


def insert_paragraph_after(paragraph, text="", style=None):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = paragraph._parent.add_paragraph()
    new_para._p = new_p
    if text:
        new_para.add_run(text)
    if style:
        new_para.style = style
    return new_para


def insert_picture_after(paragraph, image_path: Path, width_inches=6.2):
    pic_para = insert_paragraph_after(paragraph)
    run = pic_para.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    pic_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return pic_para


def replace_exact_paragraph(doc: Document, old_text: str, new_text: str):
    for p in doc.paragraphs:
        if p.text.strip() == old_text:
            p.text = new_text
            return p
    raise ValueError(f"Paragraph not found: {old_text}")


def main():
    doc = Document(str(INPUT_DOC))

    # Cover title
    for p in doc.paragraphs:
        if p.text.strip() == "Multilingual Sentiment Analysis and Negative Theme Mining of Malaysian Tourism Reviews Using Transformer-Based Models":
            p.text = TITLE
            break

    # Abstract as one paragraph
    abstract_indices = [24, 25, 26, 27]
    doc.paragraphs[24].text = ABSTRACT
    for idx in reversed(abstract_indices[1:]):
        remove_paragraph(doc.paragraphs[idx])
    # After removals, keywords line moves up by 3 positions
    # Find and rewrite keywords
    replace_exact_paragraph(
        doc,
        "Keywords: sentiment analysis, multilingual natural language processing, mBERT, XLM-RoBERTa, Malaysian tourism reviews, BERTopic, complaint analysis, theme routing, governance recommendation",
        KEYWORDS,
    )

    # Remove manual TOC content between Table of Contents and Chapter 1
    paragraphs = doc.paragraphs
    toc_idx = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "Table of Contents")
    ch1_idx = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "Chapter 1: Introduction")
    for idx in range(ch1_idx - 1, toc_idx, -1):
        remove_paragraph(doc.paragraphs[idx])

    # Update dashboard figure numbering
    for p in doc.paragraphs:
        if p.text.startswith("Figure 4.1 illustrates the prototype interface used to inspect review intelligence outputs."):
            p.text = (
                "Figure 4.4 illustrates the prototype interface used to inspect review intelligence outputs. "
                "The interface supports review-level inspection, complaint-state interpretation, theme identification, "
                "and governance-oriented follow-up. This figure shows that the project is not limited to model scores "
                "and that the analytical pipeline has been implemented as a working research prototype."
            )
        elif p.text.strip() == "Figure 4.1. Prototype interface for review intelligence inspection and governance-oriented analysis.":
            p.text = "Figure 4.4. Prototype interface for review intelligence inspection and governance-oriented analysis."

    # Insert additional result figures
    p_4_1 = next(
        p for p in doc.paragraphs
        if p.text.startswith("The sentiment comparison across all four models shows a consistent pattern.")
    )
    para_a = insert_paragraph_after(
        p_4_1,
        "Figure 4.1 shows neutral-class performance by language for the four compared sentiment models. "
        "The figure makes the main pattern easier to see. The transformer models keep a clear advantage "
        "across English, mixed-language, Malay, and Chinese subsets, while the weaker baseline models "
        "collapse to zero in several language-specific cases.",
    )
    pic_a = insert_picture_after(para_a, FIG_NEUTRAL, width_inches=6.1)
    cap_a = insert_paragraph_after(
        pic_a,
        "Figure 4.1. Neutral-class performance by language across the four compared sentiment models.",
    )
    cap_a.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p_4_2 = next(
        p for p in doc.paragraphs
        if p.text.startswith("The complaint-state layer is the strongest validated component of the system.")
    )
    para_b = insert_paragraph_after(
        p_4_2,
        "Figure 4.2 presents the complaint-state confusion matrix from the manual evaluation sample. "
        "The figure shows that the main source of error is the boundary between direct complaints and "
        "unresolved or escalated cases, while the general-opinion class is separated cleanly.",
    )
    pic_b = insert_picture_after(para_b, FIG_COMPLAINT, width_inches=5.8)
    cap_b = insert_paragraph_after(
        pic_b,
        "Figure 4.2. Complaint-state confusion matrix for the manually reviewed evaluation sample.",
    )
    cap_b.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p_4_4 = next(
        p for p in doc.paragraphs
        if p.text.startswith("The time-intelligence layer shows that Booking, Refund, and Reservation problems are the most active theme")
    )
    para_c = insert_paragraph_after(
        p_4_4,
        "Figure 4.3 gives one example of how the monitoring layer summarizes theme movement across time. "
        "It does not make a causal claim. Instead, it shows how the system turns recent complaint activity "
        "into a structured watch signal that managers can inspect and prioritize.",
    )
    pic_c = insert_picture_after(para_c, FIG_THEME_SHIFT, width_inches=6.1)
    cap_c = insert_paragraph_after(
        pic_c,
        "Figure 4.3. Example of theme shift from an earlier period to a recent period, used to support the monitoring layer.",
    )
    cap_c.alignment = WD_ALIGN_PARAGRAPH.CENTER

    OUTPUT_DOC.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT_DOC))
    doc.save(str(COPY_TO_DESKTOP))
    print(f"Saved: {OUTPUT_DOC}")
    print(f"Saved copy: {COPY_TO_DESKTOP}")


if __name__ == "__main__":
    main()
