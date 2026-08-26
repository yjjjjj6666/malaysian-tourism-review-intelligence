from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from lxml import etree


ROOT = Path(__file__).resolve().parents[1]
DOCUMENT = ROOT / "P2" / "reports" / "YANG_JIONG_COMPLETE_P2_FOR_SUPERVISOR_REVIEW_2026-08-09.docx"
BACKUP = (
    ROOT
    / "P2"
    / "archive"
    / "YANG_JIONG_COMPLETE_P2_FOR_SUPERVISOR_REVIEW_2026-08-09_before_abstract_format_fix_20260814.docx"
)

ENGLISH_ABSTRACT = (
    "Online tourism reviews provide timely service feedback, but Malaysian data are multilingual, "
    "code-mixed, and may express several complaints in one text. This study develops an applied AI "
    "workflow for sentiment analysis and seven-label complaint-topic identification using 21,532 "
    "public reviews from Google Play, Tripadvisor, and Google Reviews. On a leakage-safe grouped "
    "sentiment benchmark, XLM-R reaches five-seed macro-F1 0.7019 versus 0.6841 for mBERT; the "
    "paired-bootstrap interval crosses zero. The complaint benchmark adds 2,086 adjudicated Path A "
    "records, a locked 789-record public-source Path B stream, and 697 native Malay records. A "
    "400-item blind pilot reaches MASI Krippendorff alpha 0.7553; lower raw scale-up values "
    "(0.2397 to 0.5965) are disclosed, so final gold quality rests on documented validation and "
    "adjudication. In a matched five-seed controlled comparison, MY-TourXLM-R-ML v2 reaches macro-F1 "
    "0.7122 versus 0.6924 for XLM-R-ML, a +0.0198 difference with 95% CI [0.0074, 0.0322] and five "
    "of five seed wins. The gain remains +0.0167 on 413 rows without historical continued-pretraining "
    "text matches, although this post-hoc check does not replace exposure-free retraining. The "
    "advantage does not reproduce on zero-match Path B or native Malay topic sets, and Round 10 "
    "shows uneven external transfer. The deployed v2 Streamlit pipeline therefore does not claim "
    "universal superiority. It passes 44 integration checks and is supported by 34 questionnaires "
    "and 160 task judgements. The study contributes an auditable benchmark workflow, controlled "
    "encoder evidence, robustness analysis, and a tested decision-support prototype."
)

MALAY_ABSTRACT = (
    "Ulasan pelancongan Malaysia bersifat pelbagai bahasa, bercampur kod, dan boleh mengandungi "
    "beberapa aduan. Kajian ini membangunkan aliran kerja AI gunaan untuk analisis sentimen dan "
    "topik aduan tujuh label menggunakan 21,532 ulasan awam daripada Google Play, Tripadvisor, dan "
    "Google Reviews. Pada penanda aras sentimen tanpa kebocoran, XLM-R mencapai macro-F1 lima benih "
    "0.7019 berbanding 0.6841 bagi mBERT, tetapi selang keyakinan bootstrap berpasangan merentasi "
    "sifar. Data aduan "
    "merangkumi 2,086 rekod Path A yang diadili, 789 rekod Path B terkunci, dan 697 rekod bahasa "
    "Melayu asli. Kajian rintis buta mencapai alfa Krippendorff MASI 0.7553; nilai mentah skala "
    "besar dari 0.2397 hingga 0.5965 turut dilaporkan, maka label gold akhir bergantung pada "
    "pengesahan dan "
    "pengadilan. Dalam perbandingan terkawal lima benih, MY-TourXLM-R-ML v2 mencapai macro-F1 "
    "0.7122 berbanding 0.6924 bagi XLM-R-ML, dengan beza +0.0198, 95% CI [0.0074, 0.0322], dan "
    "kemenangan lima daripada lima benih. Peningkatan kekal +0.0167 pada 413 baris tanpa padanan "
    "teks pralatihan lanjutan, tetapi semakan pascahoc ini tidak menggantikan latihan semula bebas "
    "pendedahan. Kelebihan tersebut tidak berulang pada Path B atau set topik bahasa Melayu asli, "
    "dan Round 10 menunjukkan pemindahan luaran tidak sekata. Pipeline Streamlit v2 tidak mendakwa "
    "keunggulan sejagat. Sistem ini lulus 44 semakan integrasi serta disokong oleh 34 soal selidik "
    "dan 160 penilaian tugasan. Kajian ini menyumbang penanda aras yang boleh diaudit, analisis "
    "keteguhan, dan prototaip sokongan keputusan yang telah diuji."
)


def _clear_paragraph(paragraph) -> None:
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)


def _set_run_font(run, *, bold: bool = False) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)
    run.font.bold = bold
    rpr = run._r.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for attribute in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{attribute}"), "Times New Roman")


def _replace_text(paragraph, text: str, *, bold: bool = False) -> None:
    _clear_paragraph(paragraph)
    run = paragraph.add_run(text)
    _set_run_font(run, bold=bold)


def _format_title(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fmt = paragraph.paragraph_format
    fmt.left_indent = Cm(0)
    fmt.right_indent = Cm(0)
    fmt.first_line_indent = Cm(0)
    fmt.line_spacing = 1.0
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(0)
    fmt.keep_with_next = True
    fmt.widow_control = True


def _format_heading(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fmt = paragraph.paragraph_format
    fmt.left_indent = Cm(0)
    fmt.right_indent = Cm(0)
    fmt.first_line_indent = Cm(0)
    fmt.line_spacing = 1.0
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(6)
    fmt.keep_with_next = True
    fmt.widow_control = True


def _format_body(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    fmt = paragraph.paragraph_format
    fmt.left_indent = Cm(0)
    fmt.right_indent = Cm(0)
    fmt.first_line_indent = Cm(0.5)
    fmt.line_spacing = 2.0
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(0)
    fmt.keep_together = True
    fmt.widow_control = True


def _format_keywords(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    fmt = paragraph.paragraph_format
    fmt.left_indent = Cm(0)
    fmt.right_indent = Cm(0)
    fmt.first_line_indent = Cm(0)
    fmt.line_spacing = 1.0
    fmt.space_before = Pt(0)
    fmt.space_after = Pt(6)
    fmt.keep_together = True
    fmt.widow_control = True


def _set_update_fields(document) -> None:
    settings = document.settings._element
    update = settings.find(qn("w:updateFields"))
    if update is None:
        update = OxmlElement("w:updateFields")
        settings.append(update)
    update.set(qn("w:val"), "true")


def _update_cached_front_matter_pages(path: Path) -> None:
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    replacements = {
        "Abstract": "ii",
        "Abstrak": "iii",
        "Acknowledgements": "iv",
    }

    with zipfile.ZipFile(path, "r") as source:
        root = etree.fromstring(source.read("word/document.xml"))
        updated: set[str] = set()
        for paragraph in root.xpath(".//w:sdtContent//w:p", namespaces=namespace):
            text_nodes = paragraph.xpath(".//w:t", namespaces=namespace)
            combined = "".join(node.text or "" for node in text_nodes).strip()
            for label, page in replacements.items():
                if not combined.startswith(label) or not text_nodes:
                    continue
                last = text_nodes[-1]
                if not (last.text or "").strip().lower().lstrip("-").isalnum():
                    continue
                last.text = page
                updated.add(label)
                break

        if updated != set(replacements):
            missing = sorted(set(replacements) - updated)
            raise RuntimeError(f"Could not update cached TOC entries: {missing}")

        xml = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone="yes")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".docx", dir=path.parent) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as target:
            for item in source.infolist():
                data = xml if item.filename == "word/document.xml" else source.read(item.filename)
                target.writestr(item, data)
    temporary.replace(path)


def main() -> None:
    if not DOCUMENT.exists():
        raise FileNotFoundError(DOCUMENT)
    BACKUP.parent.mkdir(parents=True, exist_ok=True)
    if not BACKUP.exists():
        shutil.copy2(DOCUMENT, BACKUP)

    document = Document(DOCUMENT)
    paragraphs = document.paragraphs
    abstract_index = next(i for i, paragraph in enumerate(paragraphs) if paragraph.text.strip() == "Abstract")
    abstrak_index = next(i for i, paragraph in enumerate(paragraphs) if paragraph.text.strip() == "Abstrak")

    english_title = paragraphs[abstract_index - 1]
    english_heading = paragraphs[abstract_index]
    english_body = paragraphs[abstract_index + 1]
    english_keywords = paragraphs[abstract_index + 2]
    malay_title = paragraphs[abstrak_index - 1]
    malay_heading = paragraphs[abstrak_index]
    malay_body = paragraphs[abstrak_index + 1]
    malay_keywords = paragraphs[abstrak_index + 2]

    _replace_text(english_title, english_title.text.strip(), bold=True)
    _replace_text(english_heading, "Abstract", bold=True)
    _replace_text(english_body, ENGLISH_ABSTRACT)
    _replace_text(english_keywords, english_keywords.text.strip())
    _replace_text(malay_title, malay_title.text.strip(), bold=True)
    _replace_text(malay_heading, "Abstrak", bold=True)
    _replace_text(malay_body, MALAY_ABSTRACT)
    _replace_text(malay_keywords, malay_keywords.text.strip())

    _format_title(english_title)
    _format_heading(english_heading)
    _format_body(english_body)
    _format_keywords(english_keywords)
    _format_title(malay_title)
    _format_heading(malay_heading)
    _format_body(malay_body)
    _format_keywords(malay_keywords)
    _set_update_fields(document)

    document.save(DOCUMENT)
    _update_cached_front_matter_pages(DOCUMENT)
    print(f"Updated: {DOCUMENT}")
    print(f"Backup:  {BACKUP}")
    print(f"English abstract words: {len(ENGLISH_ABSTRACT.split())}")
    print(f"Malay abstract words:   {len(MALAY_ABSTRACT.split())}")


if __name__ == "__main__":
    main()
