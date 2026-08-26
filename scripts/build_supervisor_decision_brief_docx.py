from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "P2" / "status_and_notes" / "SUPERVISOR_DECISION_BRIEF_2026-08.docx"

NAVY = "17365D"
BLUE = "2F5597"
MID_BLUE = "5B9BD5"
PALE_BLUE = "EAF2F8"
PALE_GREEN = "EAF4EA"
PALE_AMBER = "FFF4D6"
LIGHT_GREY = "F2F2F2"
DARK_GREY = "404040"
WHITE = "FFFFFF"


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=100, bottom=80, end=100) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_width(cell, width_twips: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_twips))
    tc_w.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def add_hyperlink(paragraph, text: str, url: str, color=BLUE, underline=True):
    part = paragraph.part
    relationship_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship_id)
    run = OxmlElement("w:r")
    run_properties = OxmlElement("w:rPr")
    color_node = OxmlElement("w:color")
    color_node.set(qn("w:val"), color)
    run_properties.append(color_node)
    if underline:
        underline_node = OxmlElement("w:u")
        underline_node.set(qn("w:val"), "single")
        run_properties.append(underline_node)
    text_node = OxmlElement("w:t")
    text_node.text = text
    run.append(run_properties)
    run.append(text_node)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)
    return hyperlink


def set_paragraph_border(paragraph, color=NAVY, size="8", space="1") -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), space)
    bottom.set(qn("w:color"), color)
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    run.font.name = "Arial"
    run.font.size = Pt(8.5)
    fld_char_1 = OxmlElement("w:fldChar")
    fld_char_1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char_2 = OxmlElement("w:fldChar")
    fld_char_2.set(qn("w:fldCharType"), "end")
    run._r.extend([fld_char_1, instr_text, fld_char_2])


def add_body_paragraph(document, text: str, bold_prefix: str | None = None):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if bold_prefix and text.startswith(bold_prefix):
        paragraph.add_run(bold_prefix).bold = True
        paragraph.add_run(text[len(bold_prefix) :])
    else:
        paragraph.add_run(text)
    return paragraph


def add_bullet(document, text: str):
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.left_indent = Inches(0.25)
    paragraph.paragraph_format.first_line_indent = Inches(-0.16)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.add_run(text)
    return paragraph


def add_numbered(document, text: str):
    paragraph = document.add_paragraph(style="List Number")
    paragraph.paragraph_format.left_indent = Inches(0.28)
    paragraph.paragraph_format.first_line_indent = Inches(-0.18)
    paragraph.paragraph_format.space_after = Pt(3)
    paragraph.add_run(text)
    return paragraph


def add_callout(document, heading: str, text: str, fill=PALE_BLUE):
    table = document.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    cell = table.cell(0, 0)
    set_cell_width(cell, 9360)
    set_cell_shading(cell, fill)
    set_cell_margins(cell, top=120, start=160, bottom=120, end=160)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(heading)
    run.bold = True
    run.font.color.rgb = RGBColor.from_string(NAVY)
    paragraph = cell.add_paragraph(text)
    paragraph.paragraph_format.space_after = Pt(0)
    prevent_row_split(table.rows[0])
    return table


def add_table(document, headers, rows, widths, font_size=9.0, header_fill=NAVY):
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    header_row = table.rows[0]
    set_repeat_table_header(header_row)
    prevent_row_split(header_row)

    for index, header in enumerate(headers):
        cell = header_row.cells[index]
        set_cell_width(cell, widths[index])
        set_cell_shading(cell, header_fill)
        set_cell_margins(cell)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.keep_with_next = True
        run = paragraph.add_run(header)
        run.bold = True
        run.font.name = "Arial"
        run.font.size = Pt(font_size)
        run.font.color.rgb = RGBColor.from_string(WHITE)

    for row_index, values in enumerate(rows):
        row = table.add_row()
        prevent_row_split(row)
        for index, value in enumerate(values):
            cell = row.cells[index]
            set_cell_width(cell, widths[index])
            set_cell_margins(cell)
            if row_index % 2 == 1:
                set_cell_shading(cell, "F8FAFC")
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            if isinstance(value, tuple):
                label, url = value
                add_hyperlink(paragraph, label, url)
            else:
                run = paragraph.add_run(str(value))
                run.font.name = "Arial"
                run.font.size = Pt(font_size)
    document.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def configure_document(document: Document) -> None:
    # Use one header/footer definition on every page. Separate odd/even headers
    # rendered inconsistently in some Word versions used for final export.
    document.settings.odd_and_even_pages_header_footer = False
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.72)
    section.bottom_margin = Inches(0.68)
    section.left_margin = Inches(0.78)
    section.right_margin = Inches(0.78)
    section.header_distance = Inches(0.28)
    section.footer_distance = Inches(0.28)
    section.different_first_page_header_footer = False

    normal = document.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10.3)
    normal.font.color.rgb = RGBColor.from_string(DARK_GREY)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.08

    for style_name in ("List Bullet", "List Number"):
        style = document.styles[style_name]
        style.font.name = "Arial"
        style.font.size = Pt(10.1)
        style.font.color.rgb = RGBColor.from_string(DARK_GREY)

    heading_1 = document.styles["Heading 1"]
    heading_1.font.name = "Arial"
    heading_1.font.size = Pt(15)
    heading_1.font.bold = True
    heading_1.font.color.rgb = RGBColor.from_string(NAVY)
    heading_1.paragraph_format.space_before = Pt(10)
    heading_1.paragraph_format.space_after = Pt(5)
    heading_1.paragraph_format.keep_with_next = True

    heading_2 = document.styles["Heading 2"]
    heading_2.font.name = "Arial"
    heading_2.font.size = Pt(11.5)
    heading_2.font.bold = True
    heading_2.font.color.rgb = RGBColor.from_string(BLUE)
    heading_2.paragraph_format.space_before = Pt(7)
    heading_2.paragraph_format.space_after = Pt(3)
    heading_2.paragraph_format.keep_with_next = True

    # Do not instantiate separate first/even header parts. Their mere presence
    # can make older Word exporters suppress the default header on even pages.
    header = section.header
    header.is_linked_to_previous = False
    paragraph = header.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run("P2 SUPERVISOR DECISION BRIEF")
    run.bold = True
    run.font.name = "Arial"
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor.from_string(NAVY)
    paragraph.add_run("                                      YANG JIONG")
    set_paragraph_border(paragraph, color=MID_BLUE, size="5", space="2")

    footer = section.footer
    footer.is_linked_to_previous = False
    add_page_number(footer.paragraphs[0])


def build_document() -> Document:
    document = Document()
    configure_document(document)

    title = document.add_paragraph()
    title.paragraph_format.space_before = Pt(10)
    title.paragraph_format.space_after = Pt(4)
    run = title.add_run("P2 Progress and Decisions\nfor Supervisor Review")
    run.bold = True
    run.font.name = "Arial"
    run.font.size = Pt(24)
    run.font.color.rgb = RGBColor.from_string(NAVY)

    subtitle = document.add_paragraph()
    subtitle.paragraph_format.space_after = Pt(8)
    run = subtitle.add_run(
        "Multilingual and Multi-label Complaint Analysis for Malaysian Tourism Reviews"
    )
    run.font.name = "Arial"
    run.font.size = Pt(12.5)
    run.font.color.rgb = RGBColor.from_string(BLUE)

    metadata = document.add_table(rows=3, cols=2)
    metadata.alignment = WD_TABLE_ALIGNMENT.LEFT
    metadata.autofit = False
    metadata.style = "Table Grid"
    meta_rows = [
        ("Prepared by", "Yang Jiong"),
        ("Date", "7 August 2026"),
        ("Current status", "Awaiting supervisor approval before changing the thesis claim or live deployment"),
    ]
    for row, values in zip(metadata.rows, meta_rows):
        prevent_row_split(row)
        for index, value in enumerate(values):
            cell = row.cells[index]
            set_cell_width(cell, 1800 if index == 0 else 7560)
            set_cell_margins(cell, top=70, start=110, bottom=70, end=110)
            if index == 0:
                set_cell_shading(cell, LIGHT_GREY)
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            run = paragraph.add_run(value)
            run.font.name = "Arial"
            run.font.size = Pt(9.5)
            run.bold = index == 0
    document.add_paragraph().paragraph_format.space_after = Pt(0)

    add_callout(
        document,
        "Purpose of this note",
        "I am asking for four decisions before I update the final P2 report, the Streamlit prototype, and the database deployment record. I have not changed P1, the live model paths, or the formal P2 claim while waiting for approval.",
        fill=PALE_BLUE,
    )

    document.add_heading("1. Short Summary", level=1)
    add_body_paragraph(
        document,
        "After P1, I focused on the main weakness in the earlier study: an improvement on a controlled test did not always transfer to natural review data. I did not respond by adding model layers without a clear reason. Instead, I improved the labels, data splits, Malay coverage, public-source evaluation, statistical testing, and deployment checks.",
    )
    add_body_paragraph(
        document,
        "The new v2 benchmark gives the strongest controlled result so far. MY-TourXLM-R-ML reaches 0.7122 macro-F1, compared with 0.6924 for direct XLM-R-ML. The mean gain is 0.0198. The paired bootstrap 95% confidence interval is [0.0074, 0.0322], and all five seeds favour MY-TourXLM-R-ML.",
    )
    add_body_paragraph(
        document,
        "The external result is more mixed. The complete v2 pipeline is stronger on the public-source Path B stream and on the native Malay held-out set. On Round 10, it improves micro-F1, exact label-set accuracy, and hamming loss, but macro-F1 is lower. I therefore do not claim that v2 is better under every external distribution.",
    )
    add_callout(
        document,
        "Main recommendation",
        "Use v2 for the final controlled research claim and as the preferred deployment candidate, but keep the Round 10 limitation visible. Switch the live demo only after one final integration and regression test cycle.",
        fill=PALE_GREEN,
    )

    document.add_heading("2. Response to the P1 Examiner's Public Dataset Comment", level=1)
    add_callout(
        document,
        "Examiner's instruction after the P1 presentation",
        "The examiner asked me to explore different public datasets, compare this research with earlier work at the dataset attribute or feature level, and discuss with my supervisor which suggestions are feasible for P2.",
        fill=PALE_AMBER,
    )
    add_body_paragraph(
        document,
        "This request is the reason I am raising the public-dataset question in this brief. I do not want to decide the scope alone. I prepared a feature-wise comparison of public datasets and previous studies so that my supervisor can decide what should enter the final P2 report and what should remain a later journal extension. The comparison covers source, country, platform, domain, language, task, labels, annotation checks, statistical testing, availability, and limitations.",
    )
    add_body_paragraph(
        document,
        "I also used a Malaysian public review source in the final evaluation. Path B contains 789 independently annotated and adjudicated reviews sampled from the Kaggle Malaysia Restaurant Review Datasets. It includes 504 Google Review records and 285 TripAdvisor records. Path B is kept as a same-domain public-source held-out set. It was not used for training, validation, task-adaptive pretraining, threshold selection, or error-driven repair.",
    )

    public_rows = [
        [
            ("Kaggle Malaysia Restaurant Review Datasets", "https://www.kaggle.com/datasets/choonkhonng/malaysia-restaurant-review-datasets"),
            "Malaysia; Google Reviews and TripAdvisor; 222,020 and 139,764 local source rows",
            "Used to build the locked 789-row Path B public-source held-out set",
            "Large and relevant, but originally has ratings and raw text rather than the thesis seven-topic gold labels",
        ],
        [
            ("ASAP", "https://aclanthology.org/2021.naacl-main.167/"),
            "Chinese restaurant reviews; 36,850 train, 4,940 dev, and 4,940 test rows",
            "Feature-level comparison only",
            "Useful Chinese ABSA benchmark, but the task and label space differ from tourism complaint topics",
        ],
        [
            ("M-ABSA", "https://aclanthology.org/2025.emnlp-main.128/"),
            "21 languages and seven domains; includes Indonesian but not Malay",
            "Feature-level comparison only",
            "Strong multilingual ABSA resource, but not Malaysia-specific and not a complaint benchmark",
        ],
        [
            ("GERestaurant", "https://aclanthology.org/2024.konvens-main.14/"),
            "3,078 annotated German restaurant reviews",
            "Feature-level comparison only",
            "Useful annotation example, but it is German-only and uses ABSA labels",
        ],
        [
            ("HRAST", "https://doi.org/10.1109/SMAP59435.2023.10255219"),
            "23,113 hotel review sentences with aspect, sentiment, and topic annotations",
            "Feature-level comparison only",
            "Useful hotel benchmark, but its countries and label design differ from this study",
        ],
    ]
    add_table(
        document,
        ["Public resource", "Main features", "Role in this P2", "Why it is not directly merged"],
        public_rows,
        [2050, 2600, 2000, 2710],
        font_size=8.2,
    )
    add_body_paragraph(
        document,
        "I do not report a cross-dataset F1 leaderboard because these datasets use different tasks, label spaces, languages, domains, and split rules. A score comparison would be misleading. The safer response to the examiner is to include the feature-wise comparison in Chapter 2 and report Path B as the public-source held-out evaluation in the methods and results chapters.",
    )

    document.add_heading("3. Dataset Provenance by Language and Role", level=1)
    add_body_paragraph(
        document,
        "The dataset was not created from one download. It was built in stages from public review sources, verified Malaysia platform pages, and human annotation. The table below shows where each language came from and how it is used in the current v2 benchmark.",
    )

    provenance_rows = [
        [
            "English",
            ("Kaggle Malaysia Restaurant Review Datasets", "https://www.kaggle.com/datasets/choonkhonng/malaysia-restaurant-review-datasets"),
            "Google and TripAdvisor restaurant reviews from Malaysia",
            "A main source for the earlier verified complaint pool. Path A contains 1,658 English rows. Path B contains 682 English rows and stays evaluation-only.",
        ],
        [
            "English",
            ("Booking.com Accommodation Review Dataset", "https://huggingface.co/datasets/Booking-com/accommodation-reviews"),
            "English accommodation reviews published in 2023; the project filtered rows where the accommodation country is Malaysia",
            "The Round 4 source pool contains 989 Malaysia hotel rows from this source. Relevant complaint rows later entered the verified and re-labelled data path.",
        ],
        [
            "Chinese",
            ("Verified Ctrip Malaysia attraction pages", "https://you.ctrip.com/sight/Malaysia100022.html"),
            "4,530 reviews from verified Malaysia POIs, including 4,498 Chinese-confirmed rows; each row keeps its page URL or resolved URL",
            "The Round 4 source pool includes 1,316 ctrip_verified_attractions rows and 202 other Ctrip rows. Path A contains 366 Chinese rows.",
        ],
        [
            "Chinese public comparator",
            ("ASAP", "https://aclanthology.org/2021.naacl-main.167/"),
            "Public Chinese restaurant ABSA dataset; original splits are 36,850 train, 4,940 dev, and 4,940 test",
            "Prepared as a feature comparison and optional separate auxiliary/cross-dataset pack. It has not been merged into the v2 benchmark or used for the reported v2 result.",
        ],
        [
            "Malay",
            ("Google Play public app pages", "https://play.google.com/store/apps/details?id=com.airasia.mobile&hl=ms&gl=MY"),
            "692 reviews collected from Malaysia travel and transport apps with the Malay locale, followed by human language verification",
            "The main native Malay source. It contributes to the adjudicated Malay training extension and permanent held-out set.",
        ],
        [
            "Malay and mixed",
            ("Kaggle Malaysia Restaurant Review Datasets", "https://www.kaggle.com/datasets/choonkhonng/malaysia-restaurant-review-datasets"),
            "Five additional public restaurant reviews that passed human review",
            "Kept with explicit language and source records. Mixed rows are reported separately from strict native Malay rows.",
        ],
        [
            "Public mixed-stream test",
            ("Kaggle Malaysia Restaurant Review Datasets", "https://www.kaggle.com/datasets/choonkhonng/malaysia-restaurant-review-datasets"),
            "Final Path B: 504 Google Review and 285 TripAdvisor records",
            "789-row permanent held-out evaluation set. It is never used for training, validation, TAPT, threshold selection, or error repair.",
        ],
    ]
    add_table(
        document,
        ["Language or role", "Source", "Verified source description", "How it enters this P2"],
        provenance_rows,
        [1350, 2150, 2800, 3060],
        font_size=8.0,
    )

    add_body_paragraph(
        document,
        "The 692 Google Play rows used for the native Malay collection came from these public app pages: AirAsia MOVE (180), redBus (116), Agoda (90), Easybook (71), KTMB Mobile (65), Traveloka (44), Trip.com (32), Malaysia Airlines (24), Airpaz (20), KITS Style (19), Rapid On-Demand (17), Cuti Cuti Langkawi (8), Firefly Airlines (4), Genting Skyworlds (1), and Resorts World Genting (1). The page locale was only a collection filter. Human annotators made the final language and complaint decisions.",
    )
    add_body_paragraph(
        document,
        "Path A was re-labelled from the 4,787-row Round 4 verified pool. That pool contains 1,511 Kaggle Google restaurant rows, 641 Kaggle TripAdvisor restaurant rows, 989 Booking.com Malaysia accommodation rows, 1,316 verified Ctrip Malaysia attraction rows, and 330 rows from smaller Ctrip, TripAdvisor, Trip.com, hotel, and local review sources. After non-complaint removal and de-duplication against Round 5, 2,086 Path A rows remained for multi-label adjudication.",
    )
    add_callout(
        document,
        "Public source does not yet mean public benchmark release",
        "Several raw sources are publicly accessible, but the derived adjudicated benchmark has not yet been released as a public dataset. Before release, I need a final privacy, platform-terms, licence, and redistribution review. I would like the supervisor's advice on whether release should be part of P2 or a later journal package.",
        fill=PALE_AMBER,
    )

    document.add_heading("4. What Has Been Done with the Dataset", level=1)
    add_body_paragraph(
        document,
        "The earlier project repository contained a 21,532-row review warehouse and 1,499 unique Round 5 multi-label gold rows. The new work does more than increase the row count. It separates development data from public-source and native Malay evaluation data, records annotation provenance, and prevents the same normalized text from appearing across model splits.",
    )

    dataset_rows = [
        [
            "Path A adjudicated gold",
            "2,086 rows",
            "1,825 complaint and 261 no-complaint rows; 1,658 English, 366 Chinese, 60 Malay, and 2 other or Malay-related records",
            "Internal development pool. Historical overlap was audited before rebuilding the split.",
        ],
        [
            "Path B public held-out",
            "789 rows",
            "353 complaint and 436 no-complaint rows; 682 English, 102 Malay, 4 mixed, and 1 Chinese",
            "Permanent same-domain public-source evaluation only; zero overlap with 20 checked development sources.",
        ],
        [
            "Native Malay adjudicated set",
            "697 rows",
            "692 strict Malay and 5 mixed; 551 complaint and 146 no complaint",
            "482 strict Malay rows extend gate training; 363 complaint rows extend topic training; 150 strict Malay rows are permanent held-out evaluation.",
        ],
    ]
    add_table(
        document,
        ["Component", "Final size", "Content", "Use and protection"],
        dataset_rows,
        [1900, 1100, 3150, 3210],
        font_size=8.7,
    )

    split_rows = [
        ["Complaint topic model", "2,583", "476", "475", "789 Path B + 131 Malay complaint rows"],
        ["No-complaint gate", "2,987", "537", "536", "789 Path B + 150 Malay rows"],
    ]
    add_table(
        document,
        ["Model task", "Train", "Validation", "Controlled test", "Additional held-out evaluation"],
        split_rows,
        [2100, 1050, 1150, 1350, 3710],
        font_size=9.0,
        header_fill=BLUE,
    )
    add_body_paragraph(
        document,
        "All exact and punctuation-insensitive overlap checks between combined training, validation, controlled test, Path B, and the native Malay held-out set passed with zero overlap. Thresholds were selected only from the v2 validation split.",
    )

    document.add_heading("5. Annotation Evidence and Its Limits", level=1)
    add_body_paragraph(
        document,
        "A 400-item blind pilot used four annotators and codebook v2. It achieved Krippendorff alpha with MASI distance of 0.7553, with a 95% confidence interval of [0.7246, 0.7856]. This shows that the revised instructions can support good agreement under a controlled pilot.",
    )
    add_body_paragraph(
        document,
        "The pilot score is not the agreement score for the full benchmark. Raw agreement during scale-up was lower: Path A was 0.2397, Path B was 0.5965, and the native Malay set was 0.2808 before voting and adjudication. Majority voting and final adjudication were used to create item-level gold labels, but adjudication does not raise the original agreement score. The report should keep these stages separate.",
    )
    add_callout(
        document,
        "Safe wording for the thesis",
        "Codebook v2 passed a four-annotator blind pilot with MASI alpha 0.7553. The larger annotation rounds had lower raw agreement and required majority resolution and documented adjudication. The pilot result must not be described as a corpus-wide agreement score.",
        fill=PALE_AMBER,
    )

    document.add_heading("6. Current Model Evidence", level=1)
    document.add_heading("6.1 Main controlled result", level=2)
    controlled_rows = [
        ["XLM-R-ML", "0.6924", "Direct multilingual baseline"],
        ["MY-TourXLM-R-ML v2", "0.7122", "Domain-adapted encoder with the same v2 data and evaluation design"],
        ["Difference", "+0.0198", "95% CI [0.0074, 0.0322]; 5/5 seeds favour v2"],
    ]
    add_table(
        document,
        ["Model or comparison", "Test macro-F1", "Interpretation"],
        controlled_rows,
        [2450, 1500, 5410],
        font_size=9.2,
    )
    add_body_paragraph(
        document,
        "This is a clean within-v2 architecture comparison. Both models used the same training data, validation data, controlled test, thresholds, and five seeds. It supports a statistically secure controlled claim. It does not prove universal external superiority.",
    )

    document.add_heading("6.2 Seed-42 operational comparison", level=2)
    operational_rows = [
        ["Controlled rows unseen by Round 11 (n=138)", "0.5423", "0.6160", "0.3841", "0.4638"],
        ["Path B mixed stream (n=789)", "0.4575", "0.5605", "0.5526", "0.6781"],
        ["Native Malay held-out (n=150)", "0.3516", "0.4821", "0.1933", "0.7667"],
        ["Round 10 external complaints (n=300)", "0.4221", "0.3403", "0.1400", "0.3533"],
    ]
    add_table(
        document,
        ["Evaluation set", "Round 11 macro-F1", "v2 macro-F1", "Round 11 subset", "v2 subset"],
        operational_rows,
        [3000, 1520, 1370, 1700, 1770],
        font_size=8.6,
    )
    add_body_paragraph(
        document,
        "The v2 complaint gate also improves Path B gate F1 from 0.7651 to 0.8733 and native Malay gate F1 from 0.6429 to 0.9556. On Round 10, complaint recall rises from 0.5567 to 0.8767. Round 10 contains only verified complaint rows, so it cannot measure gate precision or specificity.",
    )
    add_body_paragraph(
        document,
        "The hybrid candidate, v2 gate plus Round 11 topic model, was tested and rejected. It removes much of the v2 Malay benefit. The complete v2 gate plus v2 topic pipeline remains the stronger deployment candidate for the trilingual mixed-stream use case.",
    )
    add_callout(
        document,
        "Important overlap boundary",
        "The rebuilt controlled test has 536 gate rows. Of these, 398 appear in historical Round 11 training or validation data. Cross-generation operational comparison therefore uses only 138 unseen rows. This does not invalidate the five-seed within-v2 comparison because the v2 test has zero overlap with v2 training and validation.",
        fill=PALE_AMBER,
    )

    document.add_heading("7. Decisions Requested", level=1)
    document.add_heading("Q1. Should v2 become the main final controlled model claim?", level=2)
    add_body_paragraph(
        document,
        "Recommendation: Yes. The within-v2 five-seed result is the strongest and cleanest controlled result. Round 9 can remain in the development history. I will not claim that v2 statistically beats Round 9 or Round 11 across generations because their data and split designs are different.",
    )

    document.add_heading("Q2. Should the demo move from Round 11 to the complete v2 pipeline?", level=2)
    add_body_paragraph(
        document,
        "Recommendation: Yes, after one final regression cycle. The complete v2 pipeline is stronger on Path B, the native Malay held-out set, and the controlled rows unseen by Round 11. The Round 10 macro-F1 loss must remain in the report. The rejected hybrid should not be deployed.",
    )

    document.add_heading("Q3. Should the new benchmark and annotation evidence enter the P2 main text?", level=2)
    add_body_paragraph(
        document,
        "Recommendation: Yes, with clear limits. I propose reporting codebook v2, Path A, Path B, the native Malay extension, grouped split controls, and the adjudication workflow. The 0.7553 agreement result will be labelled as a 400-item blind pilot. Lower raw scale-up agreement will also be reported.",
    )

    document.add_heading("Q4. Is the response to the P1 public dataset comment sufficient?", level=2)
    add_body_paragraph(
        document,
        "Recommendation: Include both the feature-wise comparison table and Path B in P2. This gives a direct and practical response to the examiner. I do not recommend forcing ASAP, M-ABSA, GERestaurant, or HRAST into the same model training or F1 table because their tasks and labels are different. If the supervisor wants another public-dataset experiment, I will first define a compatible label mapping and keep it separate from the main benchmark. I also request guidance on whether the derived benchmark should be prepared for public release after a licence and privacy review.",
    )

    document.add_heading("8. Proposed Final Reporting Position", level=1)
    add_numbered(document, "Main research claim: MY-TourXLM-R-ML v2 has a statistically secure advantage over direct XLM-R-ML on the controlled v2 benchmark.")
    add_numbered(document, "Deployment candidate: the complete v2 gate plus v2 topic pipeline, subject to final Streamlit, database, and regression tests.")
    add_numbered(document, "Robustness conclusion: v2 improves several mixed-stream, Malay, micro-level, and exact multi-label measures, but macro-level transfer on Round 10 remains unresolved.")
    add_numbered(document, "Resource contribution: a larger multilingual multi-label benchmark with public-source evaluation, annotation provenance, adjudication records, and leakage controls.")
    add_numbered(document, "Public dataset response: compare dataset features in Chapter 2 and use Path B as the public-source held-out evaluation. Do not publish misleading cross-dataset F1 comparisons.")

    document.add_heading("9. Work After Supervisor Approval", level=1)
    add_bullet(document, "Update only the P2 report. The submitted P1 document will remain unchanged.")
    add_bullet(document, "Update the Abstract, Methods, Results, Discussion, Conclusion, model status table, and presentation using the approved reporting position.")
    add_bullet(document, "Run the complete v2 checkpoint, multilingual and code-mixed, Streamlit, database, and 19-check regression suite before changing the live demo.")
    add_bullet(document, "If deployment is approved, switch the gate and topic checkpoints together and update the database deployment record at the same time.")
    add_bullet(document, "Freeze the final model, benchmark, held-out sets, software test report, and evidence archive after the last approved change.")

    document.add_heading("10. Evidence Available for Review", level=1)
    evidence_rows = [
        ["Controlled v2 result", "PATH_AB_NATIVE_MALAY_V2_RESULT_AUDIT.md"],
        ["Round 10 external test", "ROUND10_V2_EXTERNAL_EVALUATION.md"],
        ["Hybrid decision", "HYBRID_DEPLOYMENT_DECISION.md"],
        ["Deployment checks", "V2_DEPLOYMENT_READINESS.md"],
        ["Blind IAA pilot", "IAA_PILOT_FINAL_RESULT_20260625.md"],
        ["Path A freeze", "PATH_A_FINALIZATION_STATUS_2026-08-06.md"],
        ["Path B freeze", "PATH_B_FINAL_FREEZE_AND_NEXT_GATE_2026-08-06.md"],
        ["Public dataset comparison", "PUBLIC_DATASET_FEATURE_COMPARISON_2026-07.md"],
    ]
    add_table(
        document,
        ["Evidence area", "Project file"],
        evidence_rows,
        [3100, 6260],
        font_size=9.0,
        header_fill=BLUE,
    )

    closing = document.add_paragraph()
    closing.paragraph_format.space_before = Pt(8)
    closing.paragraph_format.space_after = Pt(0)
    closing.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = closing.add_run("Requested response: ")
    run.bold = True
    closing.add_run(
        "Please advise whether you approve Q1 to Q4, or whether any part should remain as supplementary analysis rather than the main P2 claim."
    )
    set_paragraph_border(closing, color=MID_BLUE, size="6", space="3")

    return document


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = build_document()
    document.save(OUTPUT)
    print(f"Created: {OUTPUT}")


if __name__ == "__main__":
    main()
