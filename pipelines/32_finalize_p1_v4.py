from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches


ROOT = Path(__file__).resolve().parents[1]
INPUT_DOC = ROOT / "tmpdocs" / "p1_v4_final.docx"
OUTPUT_DOC = ROOT / "results" / "YANG_JIONG_P1_v4_Final_completed.docx"
ARCH_FIG = ROOT / "results" / "figures" / "final" / "system_architecture_thesis_final.png"
UI_FIG = ROOT / "results" / "screenshots" / "review_intelligence_lab.png"


def clear_paragraph(paragraph):
    element = paragraph._element
    for child in list(element):
        element.remove(child)


def add_centered_picture(paragraph, image_path: Path, width_inches: float = 6.4):
    clear_paragraph(paragraph)
    run = paragraph.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def replace_text(doc: Document, old: str, new: str):
    for paragraph in doc.paragraphs:
        if old in paragraph.text:
            paragraph.text = paragraph.text.replace(old, new)


def main():
    if not INPUT_DOC.exists():
        raise FileNotFoundError(f"Input document not found: {INPUT_DOC}")
    if not ARCH_FIG.exists():
        raise FileNotFoundError(f"Architecture figure not found: {ARCH_FIG}")
    if not UI_FIG.exists():
        raise FileNotFoundError(f"UI figure not found: {UI_FIG}")

    doc = Document(str(INPUT_DOC))

    replace_text(
        doc,
        "Text cleaning removes HTML tags, broken URLs, and non-ASCII characters that carry no meaning.",
        "Text cleaning removes malformed symbols, broken URLs, HTML noise, and other non-linguistic characters, while preserving meaningful English, Chinese, Malay, and code-mixed review text.",
    )

    replace_text(
        doc,
        "4.10 Research Contributions",
        "4.10 Current and Expected Contributions",
    )

    replace_text(
        doc,
        "The main result is that mBERT is the strongest sentiment model for this dataset, with a test macro-F1 of 0.7668 and a neutral-class F1 of 0.4271. The complaint-state layer is the most precisely evaluated component, with a manual evaluation accuracy of 0.9222 and a macro-F1 of 0.9211. The theme distribution shows that Booking, Refund, and Reservation problems are the most common complaint type at 37.78%, which means digital service friction is a larger source of dissatisfaction than on-site service quality in this dataset. All 40 software tests pass. The system is a working prototype, not just a model experiment.",
        "The current study has already produced a strong working prototype of a multilingual review intelligence system for Malaysian tourism. The main result is that mBERT is the strongest sentiment model for this dataset, with a test macro-F1 of 0.7668 and a neutral-class F1 of 0.4271. The complaint-state layer is the most precisely evaluated component, with a manual evaluation accuracy of 0.9222 and a macro-F1 of 0.9211. The theme distribution shows that Booking, Refund, and Reservation problems are the most common complaint type at 37.78%, which means digital service friction is a larger source of dissatisfaction than on-site service quality in this dataset. All 40 software tests pass. These results show that the project already functions as a stable research prototype rather than as a model experiment only.",
    )

    replace_text(
        doc,
        "A substantial part of the technical work has already been completed through the development of a working prototype. The dataset has been collected and cleaned, the main model comparison has been completed, and the downstream analytical layers are operational. However, the remaining work is still important. It focuses on document refinement, result presentation, figure integration, final validation, and thesis submission preparation. The work plan below therefore reflects the transition from prototype completion to final academic delivery.",
        "A substantial part of the technical work has already been completed through the development of a working prototype. The dataset has been collected and cleaned, the main model comparison has been completed, and the downstream analytical layers are operational. However, the remaining work is still important. It does not focus on rebuilding the system from scratch. Instead, it focuses on figure integration, proposal refinement, final thesis writing, presentation preparation, final validation, and final documentation consistency. The work plan below therefore reflects the transition from prototype completion to final academic delivery.",
    )

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text == "[Insert Figure 3.1 here: system architecture diagram]":
            add_centered_picture(paragraph, ARCH_FIG, width_inches=6.5)
        elif text == "[Insert Figure 4.1 here: prototype/dashboard screenshot]":
            add_centered_picture(paragraph, UI_FIG, width_inches=6.5)

    OUTPUT_DOC.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT_DOC))
    print(f"Saved completed document to: {OUTPUT_DOC}")


if __name__ == "__main__":
    main()
