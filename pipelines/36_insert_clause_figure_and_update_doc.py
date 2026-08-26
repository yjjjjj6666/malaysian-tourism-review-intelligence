from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.shared import Inches


DOC_PATHS = [
    Path(r"D:\下载软件\谷歌\malaysia_tourism_demo\results\YANG_JIONG_P1_sentiment_first_2026-04-18.docx"),
    Path(r"C:\Users\huahu\Desktop\YANG_JIONG_P1_sentiment_first_2026-04-18.docx"),
]
FIG_PATH = Path(r"D:\下载软件\谷歌\malaysia_tourism_demo\results\figures\mbert_review_vs_clause_comparison.png")


def first_para_starting(doc: Document, prefix: str):
    for para in doc.paragraphs:
        if para.text.startswith(prefix):
            return para
    raise ValueError(f"Paragraph not found for prefix: {prefix}")


def main() -> None:
    for path in DOC_PATHS:
        doc = Document(str(path))

        robust_para = first_para_starting(doc, "The second robustness check compares plain review-level mBERT")
        if "Figure 4.4 summarizes this contrast on the held-out test set." not in robust_para.text:
            robust_para.text = robust_para.text + " Figure 4.4 summarizes this contrast on the held-out test set."

        anchor_para = first_para_starting(doc, "The remaining errors still follow three patterns.")
        existing_caption = None
        for para in doc.paragraphs:
            if para.text.startswith("Figure 4.4. Plain review-level mBERT versus clause-level aggregation mBERT"):
                existing_caption = para
                break
        if existing_caption is None:
            caption_para = anchor_para.insert_paragraph_before(
                "Figure 4.4. Plain review-level mBERT versus clause-level aggregation mBERT on the held-out test set."
            )
            image_para = anchor_para.insert_paragraph_before("")
            image_para.add_run().add_picture(str(FIG_PATH), width=Inches(6.2))

        proto_para = first_para_starting(doc, "Figure 4.4 shows the prototype interface")
        proto_para.text = proto_para.text.replace("Figure 4.4", "Figure 4.5", 1)

        proto_caption = first_para_starting(doc, "Figure 4.4. Prototype interface for review intelligence inspection and governance-oriented analysis.")
        proto_caption.text = proto_caption.text.replace("Figure 4.4", "Figure 4.5", 1)

        doc.save(str(path))
        print(f"Updated {path}")


if __name__ == "__main__":
    main()
