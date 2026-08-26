from __future__ import annotations

import shutil
import tempfile
import zipfile
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK, WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt
from lxml import etree


ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "YANG_JIONG_P1_final.docx"
OUT_DIR = ROOT / "P2" / "reports"
ARCHIVE_DIR = ROOT / "P2" / "archives"
OUT = OUT_DIR / "YANG_JIONG_P2_FINAL_FULL_NO_HCI_2026-05-20.docx"
ARCHIVE_COPY = ARCHIVE_DIR / OUT.name
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

FIG_ARCH = (
    ROOT
    / "P2"
    / "software_engineering_materials"
    / "software_engineering_materials"
    / "figures"
    / "round11_deployment_architecture.png"
)
FIG_REVIEW = (
    ROOT
    / "P2"
    / "software_engineering_materials"
    / "software_engineering_materials"
    / "screenshots"
    / "review_lab_round11_output.png"
)


P2_ABSTRACT = (
    "Online tourism reviews are an important source of service feedback for Malaysia. "
    "P1 built the foundation of this project by collecting multilingual tourism reviews, "
    "building sentiment and complaint topic benchmarks, adapting XLM-R to Malaysian tourism text, "
    "and producing a Streamlit research prototype. P2 extends that work without changing the P1 archive. "
    "The main P2 upgrade is multi-label complaint topic identification. This is needed because one review can complain "
    "about several service issues at the same time. The main research claim uses the Round 9 MY-TourXLM-R-ML model. "
    "On the controlled test split, MY-TourXLM-R-ML reaches a macro-F1 of 0.6877, compared with 0.6728 for XLM-R-ML. "
    "The paired bootstrap 95% confidence interval is [0.0030, 0.0263], and MY-TourXLM-R-ML wins in all five random seeds. "
    "This supports a statistically secure improvement in the controlled test setting. On the natural audit set, macro-F1 "
    "is almost unchanged, but subset accuracy improves by 0.0426 and hamming loss decreases by 0.0080. This means that "
    "the model is better at matching the full set of complaint labels, even when macro-F1 is affected by difficult labels "
    "such as other and location_access. P2 also adds a Round 10 external audit-like stress test. The lower score on this "
    "new set shows domain shift and gives a clear future work direction. For deployment, the Streamlit prototype uses "
    "a Round 11 two-stage pipeline. It first checks whether a review contains a complaint and then applies the multi-label "
    "topic model. A user study with 34 questionnaire records and 160 task judgements shows that users find multi-label "
    "output useful, but they still notice difficult-case errors. The updated prototype passes 17 focused software tests. "
    "The final contribution is a complete applied artificial intelligence study with a verified multilingual benchmark, "
    "a domain adapted multilingual encoder, a statistically tested multi-label model, an external robustness check, "
    "a user evaluated prototype, and software engineering evidence."
)

P2_ABSTRAK = (
    "Ulasan pelancongan dalam talian ialah sumber maklum balas yang penting untuk Malaysia. "
    "P1 membina asas projek ini dengan mengumpul ulasan pelancongan pelbagai bahasa, membina penanda aras sentimen "
    "dan topik aduan, menyesuaikan XLM-R kepada teks pelancongan Malaysia, dan menghasilkan prototaip Streamlit. "
    "P2 menyambung kerja itu tanpa mengubah arkib P1. Naik taraf utama P2 ialah pengenalpastian topik aduan pelbagai "
    "label. Tugas ini diperlukan kerana satu ulasan boleh mengandungi beberapa aduan pada masa yang sama. Dakwaan "
    "penyelidikan utama menggunakan model Round 9 MY-TourXLM-R-ML. Dalam set ujian terkawal, model ini mencapai "
    "macro-F1 0.6877, berbanding 0.6728 untuk XLM-R-ML. Selang keyakinan bootstrap berpasangan 95% ialah [0.0030, "
    "0.0263], dan model ini menang dalam semua lima benih rawak. Keputusan ini menyokong peningkatan yang kukuh dalam "
    "tetapan ujian terkawal. Dalam set audit semula jadi, macro-F1 hampir tidak berubah, tetapi subset accuracy meningkat "
    "sebanyak 0.0426 dan hamming loss menurun sebanyak 0.0080. Ini menunjukkan bahawa model lebih baik untuk memadankan "
    "gabungan label aduan. P2 juga menambah ujian luaran Round 10. Skor yang lebih rendah pada set baharu ini menunjukkan "
    "peralihan domain. Untuk prototaip, sistem Streamlit menggunakan pipeline Round 11 dua peringkat. Sistem ini mula-mula "
    "menyemak sama ada ulasan mengandungi aduan, kemudian meramal topik aduan pelbagai label. Kajian pengguna dengan 34 "
    "rekod soal selidik dan 160 penilaian tugasan menunjukkan bahawa pengguna menganggap output pelbagai label berguna, "
    "tetapi mereka masih melihat kes sukar yang salah. Prototaip yang dikemas kini lulus 17 ujian perisian. Sumbangan akhir "
    "kajian ini ialah kajian kecerdasan buatan gunaan yang lengkap dengan penanda aras pelbagai bahasa, model yang "
    "disesuaikan kepada domain, penilaian statistik, semakan luaran, kajian pengguna, dan bukti kejuruteraan perisian."
)


def set_font(paragraph, size: int = 12) -> None:
    for run in paragraph.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(size)


def clear_para(paragraph, text: str = "") -> None:
    paragraph.clear()
    if text:
        paragraph.add_run(text)
    set_font(paragraph)


def find_para(doc: Document, exact: str):
    for p in doc.paragraphs:
        if p.text.strip() == exact:
            return p
    raise ValueError(f"Paragraph not found: {exact}")


def find_para_starts(doc: Document, prefix: str):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    raise ValueError(f"Paragraph not found with prefix: {prefix}")


def insert_paragraph_before(doc: Document, ref_para, text: str = "", style: str | None = None):
    p = doc.add_paragraph(text)
    if style:
        p.style = style
    set_font(p)
    ref_para._p.addprevious(p._p)
    return p


def insert_page_break_before(doc: Document, ref_para):
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    ref_para._p.addprevious(p._p)
    return p


def add_heading_before(doc: Document, ref_para, text: str, level: int):
    return insert_paragraph_before(doc, ref_para, text, f"Heading {level}")


def add_body_before(doc: Document, ref_para, text: str):
    return insert_paragraph_before(doc, ref_para, text)


def insert_table_before(doc: Document, ref_para, rows: list[list[str]], caption: str):
    cap = doc.add_paragraph(caption)
    cap.style = "Caption"
    set_font(cap, 10)
    ref_para._p.addprevious(cap._p)

    table = doc.add_table(rows=1, cols=len(rows[0]))
    table.style = "Table Grid"
    for i, value in enumerate(rows[0]):
        table.rows[0].cells[i].text = value
        for p in table.rows[0].cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
    for row in rows[1:]:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            for p in cell.paragraphs:
                set_font(p, 10)
    ref_para._p.addprevious(table._tbl)
    spacer = doc.add_paragraph()
    ref_para._p.addprevious(spacer._p)
    return table


def insert_image_before(doc: Document, ref_para, image_path: Path, caption: str, width_inches: float = 6.2):
    if not image_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    ref_para._p.addprevious(p._p)
    cap = doc.add_paragraph(caption)
    cap.style = "Caption"
    set_font(cap, 10)
    ref_para._p.addprevious(cap._p)
    spacer = doc.add_paragraph()
    ref_para._p.addprevious(spacer._p)


def update_front_matter(doc: Document) -> None:
    # These indices are stable in the current P1 template.
    clear_para(doc.paragraphs[28], P2_ABSTRACT)
    clear_para(
        doc.paragraphs[29],
        "Keywords: multilingual text mining, multi-label complaint topic identification, Malaysian tourism reviews, domain adapted XLM-R, paired bootstrap confidence intervals, Streamlit prototype",
    )
    clear_para(doc.paragraphs[32], P2_ABSTRAK)
    clear_para(
        doc.paragraphs[33],
        "Kata kunci: perlombongan teks pelbagai bahasa, pengenalpastian topik aduan pelbagai label, ulasan pelancongan Malaysia, XLM-R tersuai domain, selang keyakinan bootstrap berpasangan, prototaip Streamlit",
    )

    list_tables = find_para(doc, "List of Tables")
    for entry in [
        "Figure 4.1: Round 11 deployment architecture.",
        "Figure 4.2: Round 11 review intelligence lab output.",
    ]:
        insert_paragraph_before(doc, list_tables, entry)

    list_symbols = find_para(doc, "List of Symbols and Abbreviations")
    for entry in [
        "Table 4.1: P2 development stages from Round 5 to Round 11.",
        "Table 4.2: Research model and deployment model roles.",
        "Table 4.3: Round 9 controlled test result.",
        "Table 4.4: Round 9 natural audit result.",
        "Table 4.5: Round 10 external audit-like stress test.",
        "Table 4.6: Round 11 deployment model result.",
        "Table 4.7: User study summary.",
        "Table 4.8: Round 11 software test summary.",
        "Table 5.1: Final P2 contribution summary.",
        "Table 5.2: Future work after P2.",
    ]:
        insert_paragraph_before(doc, list_symbols, entry)

    chapter1 = find_para(doc, "CHAPTER 1: Introduction")
    insert_paragraph_before(doc, chapter1, "Appendix D: P2 Model, User Study, and Deployment Evidence")


def insert_p2_chapters(doc: Document) -> None:
    ref = find_para(doc, "References")
    insert_page_break_before(doc, ref)

    add_heading_before(doc, ref, "CHAPTER 4: P2 Results and System Evaluation", 1)
    add_heading_before(doc, ref, "4.1 Why P2 Extends P1", 2)
    add_body_before(
        doc,
        ref,
        "P1 established the main corpus, the sentiment task, the complaint topic benchmark, the MY-TourXLM-R encoder, and the first working prototype. P2 does not replace those parts. P2 extends them by fixing the main weakness found in P1: many tourism reviews contain more than one complaint topic.",
    )
    add_body_before(
        doc,
        ref,
        "The P2 work therefore moves the complaint topic task from single-label prediction toward a multi-label setting. This change is practical. A review can complain about slow service, dirty rooms, and poor value at the same time. A manager needs all of those signals, not only the strongest one.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Round", "Main role", "Use in final thesis"],
            ["Round 5", "First expanded multi-label baseline.", "P1 to P2 transition."],
            ["Round 6 to Round 8", "Targeted label repair, threshold checks, and diagnostics.", "Development evidence."],
            ["Round 9", "Clean comparison against XLM-R-ML.", "Main statistical research claim."],
            ["Round 10", "New audit-like reviews.", "External domain shift check."],
            ["Round 11", "No complaint gate plus topic model.", "Final Streamlit deployment."],
        ],
        "Table 4.1: P2 development stages from Round 5 to Round 11.",
    )

    add_heading_before(doc, ref, "4.2 Research Model and Deployment Model", 2)
    add_body_before(
        doc,
        ref,
        "P2 separates the research model from the deployment model. This separation is important. The research claim needs the cleanest statistical comparison. The deployed prototype needs safer practical behaviour for real review input. Round 9 is therefore used as the main statistical claim, while Round 11 is used in the software prototype.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Component", "Model or file", "Role"],
            ["Direct baseline", "XLM-R-ML", "Baseline multi-label encoder."],
            ["Main research model", "Round 9 MY-TourXLM-R-ML", "Main controlled-test statistical claim."],
            ["Deployment gate", "Round 11 no complaint gate", "Filters reviews that are not complaints."],
            ["Deployment topic model", "Round 11 MY-TourXLM-R-ML", "Topic output used by Streamlit."],
        ],
        "Table 4.2: Research model and deployment model roles.",
    )
    insert_image_before(doc, ref, FIG_ARCH, "Figure 4.1: Round 11 deployment architecture.")

    add_heading_before(doc, ref, "4.3 Round 9 Main Controlled Test Result", 2)
    add_body_before(
        doc,
        ref,
        "Round 9 is the main P2 research result. It compares MY-TourXLM-R-ML with XLM-R-ML under the same controlled test split and five random seeds. The result supports the claim that the domain adapted encoder is useful in the multi-label complaint setting.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Model", "Test macro-F1", "Delta vs XLM-R-ML", "95% paired bootstrap CI", "Seed wins"],
            ["XLM-R-ML", "0.6728", "reference", "-", "-"],
            ["MY-TourXLM-R-ML", "0.6877", "+0.0150", "[+0.0030, +0.0263]", "5/5"],
        ],
        "Table 4.3: Round 9 controlled test result.",
    )
    add_body_before(
        doc,
        ref,
        "The confidence interval does not cross zero. For this reason, Round 9 is the safest model result to use as the main thesis claim. The correct wording is that MY-TourXLM-R-ML significantly improves over XLM-R-ML on the controlled test split.",
    )

    add_heading_before(doc, ref, "4.4 Round 9 Natural Audit Result", 2)
    add_body_before(
        doc,
        ref,
        "The natural audit set is harder because it keeps the natural distribution of reviews. On this set, macro-F1 is almost unchanged. However, subset accuracy and hamming loss improve. This matters because a multi-label system should match the whole label set, not only one label at a time.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"],
            ["Macro-F1", "0.6967", "0.6976", "+0.0008", "[-0.0189, +0.0193]"],
            ["Subset accuracy", "-", "-", "+0.0426", "[+0.0109, +0.0760]"],
            ["Hamming loss", "-", "-", "-0.0080", "[-0.0150, -0.0014]"],
        ],
        "Table 4.4: Round 9 natural audit result.",
    )

    add_heading_before(doc, ref, "4.5 Round 10 External Audit-like Stress Test", 2)
    add_body_before(
        doc,
        ref,
        "Round 10 uses newly collected audit-like reviews. It is not used for model tuning. Its role is to test how the system behaves on new data. The lower score shows a real domain shift problem. This is useful because it identifies a future research direction instead of hiding a weakness.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Metric", "Value", "Interpretation"],
            ["Rows", "300", "New audit-like reviews, not used for tuning."],
            ["Macro-F1", "0.3949", "Lower external result; shows domain shift."],
            ["Supported-label macro-F1", "0.4607", "Score after unsupported labels are excluded."],
            ["Micro-F1", "0.5682", "Overall label decision quality."],
            ["Samples-F1", "0.5870", "Average per-review label match."],
            ["Subset accuracy", "0.2700", "Strict full label-set match."],
            ["Hamming loss", "0.1838", "Lower is better."],
        ],
        "Table 4.5: Round 10 external audit-like stress test.",
    )

    add_heading_before(doc, ref, "4.6 Round 11 Deployment Upgrade", 2)
    add_body_before(
        doc,
        ref,
        "Round 11 is the deployment model for the prototype. It adds a no complaint gate before the multi-label topic model. The gate is useful in a real dashboard because not every positive or neutral review should be forced into a complaint topic.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Component", "Controlled test", "Natural audit or external check", "Use"],
            ["Round 11 topic model", "Macro-F1 0.7021, subset accuracy 0.5303, hamming loss 0.1066", "Macro-F1 0.7365, subset accuracy 0.5853, hamming loss 0.0808", "Streamlit topic output."],
            ["Round 11 gate", "F1 0.9524, precision 0.9302, recall 0.9756", "External complaint-only stress F1 0.7152", "Complaint filtering before topic prediction."],
        ],
        "Table 4.6: Round 11 deployment model result.",
    )
    add_body_before(
        doc,
        ref,
        "Round 11 should not be described as the main statistical replacement for Round 9. Its MY-versus-XLM-R confidence interval narrowly crosses zero. The safe claim is that Round 11 is a deployment upgrade with better practical behaviour and higher absolute scores.",
    )
    insert_image_before(doc, ref, FIG_REVIEW, "Figure 4.2: Round 11 review intelligence lab output.")

    add_heading_before(doc, ref, "4.7 User Study", 2)
    add_body_before(
        doc,
        ref,
        "The user study evaluates whether the prototype output is understandable and useful. It does not prove that the model is always correct. It provides applied evidence that the interface and multi-label output can support review inspection.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Measure", "Result", "Interpretation"],
            ["Questionnaire records", "34", "Enough for a small applied prototype evaluation."],
            ["Task judgements", "160", "Users checked model outputs on review tasks."],
            ["Topic labels clear", "4.412 / 5", "Users generally understand the labels."],
            ["Multi-label output useful", "4.706 / 5", "Users prefer multiple topics over one topic."],
            ["Management response useful", "4.235 / 5", "The action suggestions are useful but can improve."],
            ["Model prediction reasonable", "3.819 / 5", "Users still notice difficult-case errors."],
            ["Would use or recommend", "4.529 / 5", "Users see practical value in the system."],
        ],
        "Table 4.7: User study summary.",
    )

    add_heading_before(doc, ref, "4.8 Software Testing", 2)
    add_body_before(
        doc,
        ref,
        "The prototype is also evaluated as software. The goal is to verify that model files, database evidence, and the Streamlit app are available in the current environment. This is important for a software engineering component of an applied AI thesis.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Test group", "Result", "Purpose"],
            ["Model files", "Pass", "Gate and topic model files exist."],
            ["Database tables", "Pass", "Round 9, Round 10, Round 11, and user study tables exist."],
            ["Application compile check", "Pass", "app_upgrade.py compiles."],
            ["Streamlit launch check", "Pass", "Local page returns HTTP 200."],
            ["Total", "17 checks passed, 0 failed", "Current Round 11 software evidence."],
        ],
        "Table 4.8: Round 11 software test summary.",
    )

    insert_page_break_before(doc, ref)
    add_heading_before(doc, ref, "CHAPTER 5: Discussion, Conclusion and Future Work", 1)
    add_heading_before(doc, ref, "5.1 What P2 Adds Beyond P1", 2)
    add_body_before(
        doc,
        ref,
        "P2 changes the study from a strong progress report into a fuller applied AI thesis. P1 proved that the project direction was valid. P2 repairs the main task definition, adds stronger labels, tests a main statistical claim, checks new external data, evaluates the prototype with users, and documents software evidence.",
    )
    add_heading_before(doc, ref, "5.2 Statistical Claim and Deployment Claim", 2)
    add_body_before(
        doc,
        ref,
        "The final thesis should keep two claims separate. The main statistical claim is based on Round 9. The final Streamlit prototype uses the Round 11 deployment pipeline. This separation avoids a false overclaim and makes the research story clearer.",
    )
    add_heading_before(doc, ref, "5.3 External Generalisation and Domain Shift", 2)
    add_body_before(
        doc,
        ref,
        "Round 10 shows that the model becomes weaker on newly collected audit-like reviews. This is not a failure of the thesis. It is a useful finding. It shows that real tourism review streams can shift across platform, time, language, and place. Future work should collect a larger independent audit set and test domain adaptation without leaking audit labels into training.",
    )
    add_heading_before(doc, ref, "5.4 User Study Interpretation", 2)
    add_body_before(
        doc,
        ref,
        "The user study supports the applied value of the system. Users find multi-label output useful and can understand the labels. At the same time, the lower reasonableness score shows that users can detect difficult-case errors. This is useful because it confirms that the dashboard should include confidence, caution notes, and manual review support.",
    )
    add_heading_before(doc, ref, "5.5 Final P2 Contributions", 2)
    insert_table_before(
        doc,
        ref,
        [
            ["Contribution", "P2 status"],
            ["Verified multilingual tourism benchmark", "Built from P1 and expanded through P2 annotation repair."],
            ["Domain adapted multilingual encoder", "MY-TourXLM-R remains the backbone."],
            ["Multi-label complaint topic model", "Round 9 provides the main statistically secure result."],
            ["External robustness check", "Round 10 shows domain shift on new audit-like data."],
            ["Deployment prototype", "Round 11 two-stage pipeline powers the Streamlit demo."],
            ["User and software evidence", "34 questionnaire records, 160 task judgements, and 17 passed software tests."],
        ],
        "Table 5.1: Final P2 contribution summary.",
    )
    add_heading_before(doc, ref, "5.6 Limitations", 2)
    add_body_before(
        doc,
        ref,
        "The study still has limits. The other label remains broad. The location_access label can be over-predicted. Chinese, Malay, and mixed-language samples remain smaller than English samples. Round 10 also shows that external domain shift is still difficult. These limits should be reported clearly because they define the next research step.",
    )
    add_heading_before(doc, ref, "5.7 Future Work", 2)
    insert_table_before(
        doc,
        ref,
        [
            ["Future work", "Reason"],
            ["Split or refine the other label", "This label remains broad and causes ambiguous decisions."],
            ["Add more location_access negative examples", "This can reduce over-prediction of location complaints."],
            ["Collect more Chinese, Malay, and mixed-language reviews", "Low-resource languages remain harder than English."],
            ["Build a larger independent audit-like set", "This is needed to test real external generalisation."],
            ["Add confidence and manual review support in the dashboard", "Users should see when the model is uncertain."],
            ["Run a larger tourism manager user study", "The current study is useful but still small."],
        ],
        "Table 5.2: Future work after P2.",
    )
    add_heading_before(doc, ref, "5.8 Conclusion", 2)
    add_body_before(
        doc,
        ref,
        "The final P2 result is not only a small model change. It is a complete applied AI pipeline for multilingual Malaysian tourism reviews. The study contributes a benchmark, a domain adapted encoder, a multi-label complaint model, an external robustness check, a tested Streamlit prototype, user study evidence, and software testing evidence. The main research claim remains Round 9. The deployed system uses Round 11. This distinction makes the final thesis more rigorous and easier to defend.",
    )


def append_appendix_d(doc: Document) -> None:
    doc.add_page_break()
    h = doc.add_paragraph("Appendix D: P2 Model, User Study, and Deployment Evidence")
    h.style = "Heading 1"
    set_font(h)
    p = doc.add_paragraph(
        "The P2 files are kept separate from the P1 archive. The main P2 folder is P2/ under the project root. "
        "The final demo package is stored at P2/demo_package/round11_demo_package_2026-05-17.zip. "
        "The software evidence is stored under P2/software_engineering_materials/."
    )
    set_font(p)
    for item in [
        "Round 9 main research model path: models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42.",
        "Round 11 no complaint gate path: models/round11_no_complaint_gate_my_tourxlm_r_seed42/seed_42.",
        "Round 11 topic model path: models/round11_multilabel_my_tourxlm_r_ml_seed42/seed_42.",
        "Database file: data/db/reviews.db.",
        "Software test report: software_testing/ROUND11_DEMO_TEST_REPORT.md.",
        "User study and deployment status are stored in the SQLite database and P2 status files.",
    ]:
        bp = doc.add_paragraph(item, style="List Bullet")
        set_font(bp)


def patch_static_lists(docx_path: Path) -> None:
    ns = {"w": W_NS}

    def para_text(p):
        return "".join(p.xpath(".//w:t/text()", namespaces=ns))

    def set_toc_text(p, title: str, page: str = ""):
        p_pr = p.find(f"{{{W_NS}}}pPr")
        for child in list(p):
            if child is not p_pr:
                p.remove(child)
        r1 = etree.SubElement(p, f"{{{W_NS}}}r")
        t1 = etree.SubElement(r1, f"{{{W_NS}}}t")
        t1.text = title
        if page:
            r2 = etree.SubElement(p, f"{{{W_NS}}}r")
            etree.SubElement(r2, f"{{{W_NS}}}tab")
            r3 = etree.SubElement(p, f"{{{W_NS}}}r")
            t3 = etree.SubElement(r3, f"{{{W_NS}}}t")
            t3.text = page

    with zipfile.ZipFile(docx_path, "r") as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}

    root = etree.fromstring(entries["word/document.xml"])
    paragraphs = root.xpath(".//w:p", namespaces=ns)

    references_toc_para = None
    existing_ch4 = False

    nonempty_idx = -1
    for p in paragraphs:
        text = para_text(p).strip()
        if not text:
            continue
        nonempty_idx += 1

        # Main cached Table of Contents.
        if nonempty_idx < 95 and text.startswith("References"):
            references_toc_para = p
            set_toc_text(p, "References", "75")
        elif nonempty_idx < 95 and text.startswith("List of Publications and Papers Presented"):
            set_toc_text(p, "List of Publications and Papers Presented", "85")
        elif nonempty_idx < 95 and text.startswith("Appendix A:"):
            set_toc_text(p, "Appendix A: Annotation Codebook (7-class complaint topic + 3-class sentiment)", "85")
        elif nonempty_idx < 95 and text.startswith("Appendix B:"):
            set_toc_text(p, "Appendix B: LLM Zero-Shot Prompt Template", "88")
        elif nonempty_idx < 95 and text.startswith("Appendix C:"):
            set_toc_text(p, "Appendix C: P1 Proof-of-Concept Model, Database, and Demo Paths", "89")
        elif nonempty_idx < 95 and text.startswith("Appendix D:"):
            set_toc_text(p, "Appendix D: P2 Model, User Study, and Deployment Evidence", "90")
        elif nonempty_idx < 95 and text.startswith("CHAPTER 4: P2 Results"):
            existing_ch4 = True

        # Static List of Figures.
        elif nonempty_idx < 130 and text.startswith("Figure 4.1:"):
            set_toc_text(p, "Figure 4.1: Round 11 deployment architecture.", "65")
        elif nonempty_idx < 130 and text.startswith("Figure 4.2:"):
            set_toc_text(p, "Figure 4.2: Round 11 review intelligence lab output.", "69")

        # Static List of Tables.
        elif nonempty_idx < 150 and text.startswith("Table 4.1:"):
            set_toc_text(p, "Table 4.1: P2 development stages from Round 5 to Round 11.", "63")
        elif nonempty_idx < 150 and text.startswith("Table 4.2:"):
            set_toc_text(p, "Table 4.2: Research model and deployment model roles.", "64")
        elif nonempty_idx < 150 and text.startswith("Table 4.3:"):
            set_toc_text(p, "Table 4.3: Round 9 controlled test result.", "65")
        elif nonempty_idx < 150 and text.startswith("Table 4.4:"):
            set_toc_text(p, "Table 4.4: Round 9 natural audit result.", "66")
        elif nonempty_idx < 150 and text.startswith("Table 4.5:"):
            set_toc_text(p, "Table 4.5: Round 10 external audit-like stress test.", "67")
        elif nonempty_idx < 150 and text.startswith("Table 4.6:"):
            set_toc_text(p, "Table 4.6: Round 11 deployment model result.", "68")
        elif nonempty_idx < 150 and text.startswith("Table 4.7:"):
            set_toc_text(p, "Table 4.7: User study summary.", "70")
        elif nonempty_idx < 150 and text.startswith("Table 4.8:"):
            set_toc_text(p, "Table 4.8: Round 11 software test summary.", "71")
        elif nonempty_idx < 150 and text.startswith("Table 5.1:"):
            set_toc_text(p, "Table 5.1: Final P2 contribution summary.", "73")
        elif nonempty_idx < 150 and text.startswith("Table 5.2:"):
            set_toc_text(p, "Table 5.2: Future work after P2.", "74")

        # Static List of Appendices.
        elif 130 <= nonempty_idx <= 165 and text.startswith("Appendix A:"):
            set_toc_text(p, "Appendix A: Annotation Codebook (7-class complaint topic + 3-class sentiment)", "85")
        elif 130 <= nonempty_idx <= 165 and text.startswith("Appendix B:"):
            set_toc_text(p, "Appendix B: LLM Zero-Shot Prompt Template", "88")
        elif 130 <= nonempty_idx <= 165 and text.startswith("Appendix C:"):
            set_toc_text(p, "Appendix C: P1 Proof-of-Concept Model, Database, and Demo Paths", "89")
        elif 130 <= nonempty_idx <= 165 and text.startswith("Appendix D:"):
            set_toc_text(p, "Appendix D: P2 Model, User Study, and Deployment Evidence", "90")

    if references_toc_para is not None and not existing_ch4:
        toc_entries = [
            ("CHAPTER 4: P2 Results and System Evaluation", "63"),
            ("4.1 Why P2 Extends P1", "63"),
            ("4.2 Research Model and Deployment Model", "64"),
            ("4.3 Round 9 Main Controlled Test Result", "65"),
            ("4.4 Round 9 Natural Audit Result", "66"),
            ("4.5 Round 10 External Audit-like Stress Test", "67"),
            ("4.6 Round 11 Deployment Upgrade", "67"),
            ("4.7 User Study", "70"),
            ("4.8 Software Testing", "70"),
            ("CHAPTER 5: Discussion, Conclusion and Future Work", "72"),
            ("5.1 What P2 Adds Beyond P1", "72"),
            ("5.2 Statistical Claim and Deployment Claim", "72"),
            ("5.3 External Generalisation and Domain Shift", "72"),
            ("5.4 User Study Interpretation", "72"),
            ("5.5 Final P2 Contributions", "73"),
            ("5.6 Limitations", "73"),
            ("5.7 Future Work", "74"),
            ("5.8 Conclusion", "74"),
        ]
        for title, page in toc_entries:
            new_p = deepcopy(references_toc_para)
            set_toc_text(new_p, title, page)
            references_toc_para.addprevious(new_p)

    entries["word/document.xml"] = etree.tostring(
        root, xml_declaration=True, encoding="UTF-8", standalone="yes"
    )
    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
        tmp_path = Path(tmp.name)
    try:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for name, data in entries.items():
                zout.writestr(name, data)
        shutil.move(str(tmp_path), docx_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(P1, OUT)
    doc = Document(OUT)
    update_front_matter(doc)
    insert_p2_chapters(doc)
    append_appendix_d(doc)
    doc.save(OUT)
    patch_static_lists(OUT)
    shutil.copy2(OUT, ARCHIVE_COPY)
    print(f"Created {OUT}")
    print(f"Archived {ARCHIVE_COPY}")


if __name__ == "__main__":
    main()
