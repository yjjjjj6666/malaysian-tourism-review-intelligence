from __future__ import annotations

import shutil
import tempfile
import zipfile
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK, WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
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
    "The P1 study built the first complete version of this project. It collected multilingual tourism reviews, "
    "built sentiment and complaint topic benchmarks, adapted XLM-R to Malaysian tourism text, and produced a working Streamlit prototype. "
    "P2 extends that work instead of replacing it. The main P2 change is a stronger multi-label complaint topic formulation, because many reviews contain more than one complaint at the same time. "
    "The final research claim uses the Round 9 MY-TourXLM-R-ML model. On the controlled test split, MY-TourXLM-R-ML reaches a macro-F1 of 0.6877, compared with 0.6728 for XLM-R-ML. "
    "The paired bootstrap 95% confidence interval is [0.0030, 0.0263], and the model wins in all five random seeds. "
    "This supports a statistically secure improvement on the controlled test setting. "
    "On the natural audit set, macro-F1 is almost unchanged, but subset accuracy improves by 0.0426 and hamming loss decreases by 0.0080. "
    "This shows that the model is better at matching the full set of complaint labels, even when macro-F1 is affected by difficult labels such as other and location_access. "
    "P2 also adds a Round 10 external audit-like stress test. The lower score on this new set shows domain shift and supports a clear future work direction. "
    "For deployment, the Streamlit prototype uses a Round 11 two-stage pipeline. It first checks whether a review contains a complaint and then applies the multi-label topic model. "
    "A user study with 34 questionnaire records and 160 task judgements shows that users find multi-label output useful, but they still notice hard-case errors. "
    "The updated prototype passes 17 focused software tests. "
    "The final contribution is a complete applied artificial intelligence study: a verified multilingual tourism benchmark, a domain adapted multilingual encoder, a statistically tested multi-label model, an external robustness check, a user evaluated prototype, and software engineering evidence."
)

P2_ABSTRAK = (
    "Ulasan pelancongan dalam talian ialah sumber maklum balas yang penting untuk Malaysia. "
    "Kajian P1 telah membina versi lengkap pertama bagi projek ini. Kajian itu mengumpul ulasan pelancongan pelbagai bahasa, membina penanda aras sentimen dan topik aduan, menyesuaikan XLM-R kepada teks pelancongan Malaysia, dan menghasilkan prototaip Streamlit. "
    "P2 menyambung kerja itu. Perubahan utama P2 ialah tugas topik aduan pelbagai label, kerana satu ulasan boleh mengandungi lebih daripada satu aduan. "
    "Dakwaan penyelidikan utama menggunakan model Round 9 MY-TourXLM-R-ML. Dalam set ujian terkawal, model ini mencapai macro-F1 0.6877, berbanding 0.6728 untuk XLM-R-ML. "
    "Selang keyakinan bootstrap berpasangan 95% ialah [0.0030, 0.0263], dan model ini menang dalam semua lima benih rawak. "
    "Keputusan ini menyokong peningkatan yang kukuh dalam tetapan ujian terkawal. "
    "Dalam set audit semula jadi, macro-F1 hampir tidak berubah, tetapi subset accuracy meningkat sebanyak 0.0426 dan hamming loss menurun sebanyak 0.0080. "
    "Ini menunjukkan bahawa model lebih baik untuk memadankan gabungan label aduan. "
    "P2 juga menambah ujian luaran Round 10. Skor yang lebih rendah pada set baharu ini menunjukkan peralihan domain. "
    "Untuk prototaip, sistem Streamlit menggunakan pipeline Round 11 dua peringkat. Sistem ini mula-mula menyemak sama ada ulasan mengandungi aduan, kemudian meramal topik aduan pelbagai label. "
    "Kajian pengguna dengan 34 rekod soal selidik dan 160 penilaian tugasan menunjukkan bahawa pengguna menganggap output pelbagai label berguna, tetapi mereka masih melihat kes sukar yang salah. "
    "Prototaip yang dikemas kini lulus 17 ujian perisian. "
    "Sumbangan akhir kajian ini ialah kajian kecerdasan buatan gunaan yang lengkap dengan penanda aras pelbagai bahasa, model yang disesuaikan kepada domain, penilaian statistik, semakan luaran, kajian pengguna, dan bukti kejuruteraan perisian."
)


def clear_para(paragraph, text: str = "") -> None:
    paragraph.clear()
    if text:
        paragraph.add_run(text)


def set_font(paragraph, size: int = 12) -> None:
    for run in paragraph.runs:
        run.font.name = "Times New Roman"
        run.font.size = Pt(size)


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
    ref_para._p.addprevious(p._p)
    return p


def insert_page_break_before(doc: Document, ref_para):
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    ref_para._p.addprevious(p._p)
    return p


def insert_table_before(doc: Document, ref_para, rows: list[list[str]], caption: str):
    cap = doc.add_paragraph(caption)
    cap.style = "Caption"
    ref_para._p.addprevious(cap._p)

    table = doc.add_table(rows=1, cols=len(rows[0]))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, value in enumerate(rows[0]):
        hdr[i].text = value
        for para in hdr[i].paragraphs:
            for run in para.runs:
                run.bold = True
    for row in rows[1:]:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = value
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        for cell in row.cells:
            for para in cell.paragraphs:
                set_font(para, 10)
    ref_para._p.addprevious(table._tbl)
    spacer = doc.add_paragraph()
    ref_para._p.addprevious(spacer._p)
    return table


def insert_image_before(doc: Document, ref_para, image_path: Path, caption: str, width_inches: float = 6.3):
    if not image_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    ref_para._p.addprevious(p._p)
    cap = doc.add_paragraph(caption)
    cap.style = "Caption"
    ref_para._p.addprevious(cap._p)
    spacer = doc.add_paragraph()
    ref_para._p.addprevious(spacer._p)


def add_heading_before(doc: Document, ref_para, text: str, level: int):
    style = f"Heading {level}"
    p = insert_paragraph_before(doc, ref_para, text, style)
    return p


def add_body_before(doc: Document, ref_para, text: str):
    p = insert_paragraph_before(doc, ref_para, text)
    set_font(p)
    return p


def add_bullet_before(doc: Document, ref_para, text: str):
    p = insert_paragraph_before(doc, ref_para, text, "List Bullet")
    set_font(p)
    return p


def update_front_matter(doc: Document) -> None:
    # Title remains the same thesis title; the abstract and keywords now reflect the completed P2 scope.
    clear_para(doc.paragraphs[30], P2_ABSTRACT)
    clear_para(
        doc.paragraphs[31],
        "Keywords: multilingual text mining, multi-label complaint topic identification, Malaysian tourism reviews, domain adapted XLM-R, paired bootstrap confidence intervals, Streamlit prototype",
    )
    clear_para(doc.paragraphs[34], P2_ABSTRAK)
    clear_para(
        doc.paragraphs[35],
        "Kata kunci: perlombongan teks pelbagai bahasa, pengenalpastian topik aduan pelbagai label, ulasan pelancongan Malaysia, XLM-R tersuai domain, selang keyakinan bootstrap berpasangan, prototaip Streamlit",
    )
    for idx in [30, 31, 34, 35]:
        set_font(doc.paragraphs[idx])

    # Static front matter lists used by the P1 document are extended for P2.
    list_fig_end = find_para(doc, "List of Tables")
    insert_paragraph_before(doc, list_fig_end, "Figure 6.1: Round 11 deployment architecture.", None)
    insert_paragraph_before(doc, list_fig_end, "Figure 7.1: Round 11 review intelligence lab output.", None)

    list_table_end = find_para(doc, "List of Symbols and Abbreviations")
    table_entries = [
        "Table 6.1: P2 development stages from Round 5 to Round 11.",
        "Table 6.2: Research model and deployment model roles.",
        "Table 7.1: Round 9 controlled test result.",
        "Table 7.2: Round 9 natural audit result.",
        "Table 7.3: Round 10 external audit-like stress test.",
        "Table 7.4: Round 11 deployment model result.",
        "Table 7.5: User study summary.",
        "Table 7.6: Round 11 software test summary.",
        "Table 8.1: Final P2 contribution summary.",
        "Table 8.2: Future work after P2.",
    ]
    for entry in table_entries:
        insert_paragraph_before(doc, list_table_end, entry, None)

    chapter_start = find_para(doc, "CHAPTER 1: Introduction")
    insert_paragraph_before(doc, chapter_start, "Appendix D: P2 Model, User Study, and Deployment Evidence", None)


def update_chapter5(doc: Document) -> None:
    replacements = {
        "CHAPTER 5: Final Work Plan and Journal Preparation Plan": "CHAPTER 5: P2 Development Status and Journal Preparation Plan",
        "5.1 Current Final Thesis Position": "5.1 Final Thesis Position After P2",
        "5.2 Remaining Work Before Final Thesis": "5.2 Remaining Work Before Final Submission",
        "5.3 Journal Preparation Direction": "5.3 Journal Preparation Direction",
    }
    for old, new in replacements.items():
        p = find_para(doc, old)
        clear_para(p, new)

    clear_para(
        doc.paragraphs[312],
        "The project has now moved beyond the P1 progress stage. P1 established the corpus, the Round 4 verified benchmark, the domain adapted MY-TourXLM-R encoder, the first multi-label extension, and the prototype foundation. P2 keeps those parts and adds a stronger final result. The main statistical claim now comes from Round 9. In that round, MY-TourXLM-R-ML significantly improves over XLM-R-ML on the controlled test split.",
    )
    clear_para(
        doc.paragraphs[313],
        "The final thesis should still avoid an overclaim. It should not say that the study invents a new transformer architecture. The correct claim is that the study builds a verified multilingual tourism benchmark, adapts a multilingual encoder to the Malaysian tourism domain, repairs the complaint task into a multi-label setting, tests the result with paired bootstrap confidence intervals, and deploys the model in a tested Streamlit prototype.",
    )
    for i in [312, 313]:
        set_font(doc.paragraphs[i])

    bullets = {
        315: "Keep Round 9 as the main statistical research result because its paired bootstrap confidence interval does not cross zero.",
        316: "Use Round 10 as an external audit-like stress test. Do not use it for tuning or training.",
        317: "Use Round 11 as the deployment pipeline in the prototype because it adds a no complaint gate and improves practical handling.",
        318: "Use the user study and 17 software tests as applied artificial intelligence and software engineering evidence.",
    }
    for idx, text in bullets.items():
        clear_para(doc.paragraphs[idx], text)
        set_font(doc.paragraphs[idx])

    clear_para(
        doc.paragraphs[320],
        "For journal preparation, the strongest position is applied multilingual NLP for tourism review intelligence. The paper should be framed as a resource, model, evaluation, and prototype study. The main contribution is not a single model block. The contribution is the full research pipeline and the evidence around it.",
    )
    clear_para(
        doc.paragraphs[321],
        "The final manuscript should separate three results. First, Round 9 provides the clean statistical model claim. Second, Round 10 shows external domain shift on newly collected audit-like reviews. Third, Round 11 provides the final deployed prototype pipeline. This separation prevents confusion between research significance and software deployment.",
    )
    clear_para(doc.paragraphs[322], "Table 5.1: Final P2 writing and submission preparation tasks.")
    clear_para(
        doc.paragraphs[324],
        "The remaining writing work is concentrated in final integration. The thesis should align the abstract, methodology, results, discussion, limitations, software evidence, and appendices with the Round 9 to Round 11 story. No current result should claim that Round 11 statistically replaces Round 9.",
    )
    clear_para(
        doc.paragraphs[325],
        "For publication, Round 9 should be reported as the main controlled test improvement. Round 10 should be reported as an honest external robustness check. Round 11 should be reported as a deployment upgrade. The user study should be reported as applied validation of the prototype, not as evidence that the model is always correct.",
    )
    clear_para(
        doc.paragraphs[326],
        "Suitable publication directions include applied artificial intelligence, multilingual text mining, tourism informatics, and resource-oriented NLP. A journal submission should also include a data statement, a model card, software evidence, and a clear limit on platform terms for any public release.",
    )
    for i in [320, 321, 322, 324, 325, 326]:
        set_font(doc.paragraphs[i], 12 if i != 322 else 10)

    # Update the original P1 timeline table so it no longer presents P2 work
    # as future work.
    for table in doc.tables:
        header = [c.text.strip() for c in table.rows[0].cells]
        if header == ["Phase", "Activity", "Period", "Status"]:
            rows = [
                ["Phase", "Activity", "Period", "Status"],
                ["Phase 1", "Data collection across Google Play, Tripadvisor, and Google Reviews; preprocessing and language tagging.", "Sem 1, 2025", "Done"],
                ["Phase 2", "P1 sentiment benchmark and Round 4 complaint-topic benchmark construction.", "Sem 1 to Sem 2, 2025/2026", "Done"],
                ["Phase 3", "TAPT corpus preparation and 30,000-step MY-TourXLM-R continual pretraining.", "Sem 2, 2026", "Done"],
                ["Phase 4", "Round 5 multi-label extension and first MY-TourXLM-R-ML result.", "Sem 2, 2026", "Done"],
                ["Phase 5", "Round 6 to Round 8 targeted label repair, threshold checks, and diagnostic experiments.", "Sem 2, 2026", "Done"],
                ["Phase 6", "Round 9 final controlled statistical comparison against XLM-R-ML.", "Sem 2, 2026", "Done"],
                ["Phase 7", "Round 10 new external audit-like robustness check.", "Sem 2, 2026", "Done"],
                ["Phase 8", "Round 11 two-stage deployment pipeline, Streamlit integration, and software testing.", "Sem 2, 2026", "Done"],
                ["Phase 9", "User study analysis and P2 full thesis writing.", "Sem 2, 2026", "Current"],
                ["Phase 10", "Supervisor review, final defence preparation, and journal manuscript preparation.", "Sem 1, 2026/2027", "Upcoming"],
            ]
            for r, row in enumerate(rows):
                for c, value in enumerate(row):
                    table.rows[r].cells[c].text = value
                    for para in table.rows[r].cells[c].paragraphs:
                        set_font(para, 9 if r else 10)
            break


def update_chapter4_p1_status(doc: Document) -> None:
    # Chapter 4 remains as the P1 result chapter, but P2 should not call its
    # Round 5 content "latest". Later chapters hold the final P2 result.
    replacements = {
        "CHAPTER 4: Current Results, Discussion and Expected Contributions": "CHAPTER 4: P1 Results, Diagnostic Findings and Round 5 Baseline",
        "4.8 Expected Contributions": "4.8 P1 Contributions Before P2",
        "4.9 Latest Round 5 Multi-label Results": "4.9 P1 Round 5 Multi-label Baseline",
        "4.10 Current Prototype and Database Checks": "4.10 P1 Prototype and Database Checks",
    }
    for old, new in replacements.items():
        try:
            p = find_para(doc, old)
            clear_para(p, new)
        except ValueError:
            pass
    try:
        p = find_para_starts(doc, "The latest results update the thesis from a single-label complaint model")
        clear_para(
            p,
            "The Round 5 result updated the P1 thesis from a single-label complaint model to an early multi-label complaint model. This result is kept in the P2 thesis as a historical baseline. The final P2 research claim is reported later in Chapter 7 using Round 9.",
        )
        set_font(p)
    except ValueError:
        pass
    try:
        p = find_para_starts(doc, "The correct claim is precise: MY-TourXLM-R-ML significantly improves over XLM-R-ML on the controlled Round 5")
        clear_para(
            p,
            "The correct P1-stage claim is precise: the Round 5 MY-TourXLM-R-ML result improved over XLM-R-ML on its controlled test split, while audit performance remained comparable. P2 later strengthened this claim through Round 9 and added external robustness and deployment evidence.",
        )
        set_font(p)
    except ValueError:
        pass


def insert_p2_chapters(doc: Document) -> None:
    ref = find_para(doc, "References")
    insert_page_break_before(doc, ref)

    add_heading_before(doc, ref, "CHAPTER 6: P2 Multi-label Extension", 1)
    add_heading_before(doc, ref, "6.1 Why P2 Extends P1", 2)
    add_body_before(
        doc,
        ref,
        "P2 starts from the P1 finding that many tourism reviews contain more than one complaint. A single-label task forced each review into one topic. This was useful for an early benchmark, but it did not match the real review structure. P2 therefore keeps the P1 corpus and encoder, then strengthens the complaint task as multi-label classification.",
    )
    add_body_before(
        doc,
        ref,
        "This design choice is not a cosmetic change. It changes the output from one topic to a set of possible topics. For example, one review can mention slow service, a dirty room, and poor value at the same time. A tourism manager needs all three signals. P2 uses this logic as the main research upgrade.",
    )

    add_heading_before(doc, ref, "6.2 Development From Round 5 to Round 11", 2)
    add_body_before(
        doc,
        ref,
        "The P2 work was developed in stages. Each stage had a clear role. Some rounds improved the gold labels. Some rounds tested robustness. The final thesis should not treat all rounds as the same type of result.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Round", "Main role", "Use in final thesis"],
            ["Round 5", "First multi-label model.", "P1 to P2 transition."],
            ["Round 6 to Round 8", "Targeted label repair and diagnostics.", "Development evidence."],
            ["Round 9", "Clean comparison against XLM-R-ML.", "Main research claim."],
            ["Round 10", "New audit-like reviews.", "External domain shift check."],
            ["Round 11", "Gate plus topic model.", "Final Streamlit deployment."],
        ],
        "Table 6.1: P2 development stages from Round 5 to Round 11.",
    )

    add_heading_before(doc, ref, "6.3 Research Model and Deployment Model", 2)
    add_body_before(
        doc,
        ref,
        "P2 uses different model roles for a specific reason. The research claim needs the cleanest statistical comparison. The deployed prototype needs better practical behaviour for real review input. Round 9 is therefore the main statistical result, while Round 11 is the software deployment model.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Component", "Model or file", "Role"],
            ["Direct baseline", "XLM-R-ML", "Baseline multi-label encoder."],
            ["Main research model", "Round 9 MY-TourXLM-R-ML", "Main statistical claim."],
            ["Deployment gate", "Round 11 no complaint gate", "Filters non-complaint reviews."],
            ["Deployment topic model", "Round 11 MY-TourXLM-R-ML", "Topic output used by Streamlit."],
        ],
        "Table 6.2: Research model and deployment model roles.",
    )
    insert_image_before(
        doc,
        ref,
        FIG_ARCH,
        "Figure 6.1: Round 11 deployment architecture.",
        6.2,
    )

    insert_page_break_before(doc, ref)
    add_heading_before(doc, ref, "CHAPTER 7: P2 Results and Prototype Evaluation", 1)
    add_heading_before(doc, ref, "7.1 Round 9 Main Controlled Test Result", 2)
    add_body_before(
        doc,
        ref,
        "Round 9 is the main P2 research result. It compares MY-TourXLM-R-ML with XLM-R-ML under the same controlled test split and five random seeds. The result supports the claim that the domain adapted encoder is useful in the multi-label complaint setting.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Model", "Controlled test macro-F1", "Delta", "95% CI", "Seed wins"],
            ["XLM-R-ML", "0.6728", "-", "-", "-"],
            ["MY-TourXLM-R-ML", "0.6877", "+0.0150", "[0.0030, 0.0263]", "5 / 5"],
        ],
        "Table 7.1: Round 9 controlled test result.",
    )
    add_body_before(
        doc,
        ref,
        "The confidence interval does not cross zero. The thesis can therefore claim that MY-TourXLM-R-ML significantly improves over XLM-R-ML on the controlled test split. This claim should stay limited to that setting.",
    )

    add_heading_before(doc, ref, "7.2 Round 9 Natural Audit Result", 2)
    add_body_before(
        doc,
        ref,
        "The natural audit set is harder because it keeps the natural distribution of reviews. On this set, macro-F1 is almost unchanged. However, subset accuracy and hamming loss improve. This matters because multi-label systems should match the whole label set, not only one label at a time.",
    )
    insert_page_break_before(doc, ref)
    insert_table_before(
        doc,
        ref,
        [
            ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"],
            ["Macro-F1", "0.6967", "0.6976", "+0.0008", "[-0.0189, 0.0193]"],
            ["Subset accuracy", "-", "-", "+0.0426", "[0.0109, 0.0760]"],
            ["Hamming loss", "-", "-", "-0.0080", "[-0.0150, -0.0014]"],
        ],
        "Table 7.2: Round 9 natural audit result.",
    )
    add_body_before(
        doc,
        ref,
        "The audit macro-F1 result should not be overclaimed. The safe interpretation is that Round 9 is clearly better on the controlled test split and improves multi-label match quality on the natural audit set, but it does not clearly improve audit macro-F1.",
    )

    add_heading_before(doc, ref, "7.3 Round 10 External Audit-like Stress Test", 2)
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
            ["Samples-F1", "0.5870", "Average per-review multi-label match."],
            ["Subset accuracy", "0.2700", "Strict full-label-set match."],
            ["Hamming loss", "0.1838", "Per-label error rate."],
        ],
        "Table 7.3: Round 10 external audit-like stress test.",
    )

    add_heading_before(doc, ref, "7.4 Round 11 Deployment Upgrade", 2)
    add_body_before(
        doc,
        ref,
        "Round 11 is the deployment model for the prototype. It adds a no complaint gate before the multi-label topic model. This gate is useful for a real dashboard because users may enter neutral or positive reviews that do not need complaint routing.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Component", "Controlled test result", "Natural audit result", "Use"],
            ["No complaint gate", "F1 0.9524, precision 0.9302, recall 0.9756", "External complaint-only stress F1 0.7152", "Checks whether topic routing should run."],
            ["Round 11 topic model", "Macro-F1 0.7021, subset accuracy 0.5303, hamming loss 0.1066", "Macro-F1 0.7365, subset accuracy 0.5853, hamming loss 0.0808", "Provides the demo topic output."],
        ],
        "Table 7.4: Round 11 deployment model result.",
    )
    add_body_before(
        doc,
        ref,
        "Round 11 should be described as a deployment upgrade. It should not replace the Round 9 statistical claim. This wording keeps the research claim clean and still explains why the final prototype uses Round 11.",
    )

    add_heading_before(doc, ref, "7.5 User Study", 2)
    add_body_before(
        doc,
        ref,
        "The P2 prototype was also checked with users. The user study contains 34 questionnaire records and 160 task judgements. The results show that users find the multi-label idea useful, but they still notice errors on hard examples. This is expected for a task with overlapping labels and difficult categories.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Measure", "Result", "Interpretation"],
            ["Topic labels are clear", "4.412 / 5", "Users generally understand the labels."],
            ["Multi-label output is more useful", "4.706 / 5", "Users strongly prefer seeing more than one complaint topic."],
            ["Management response is useful", "4.235 / 5", "The action guidance is useful but can be improved."],
            ["Dashboard is easy to use", "4.059 / 5", "The interface is usable for a prototype."],
            ["Would use or recommend", "4.529 / 5", "Users see practical value in the tool."],
            ["Model prediction is reasonable", "3.819 / 5", "Users notice hard-case model errors."],
        ],
        "Table 7.5: User study summary.",
    )

    add_heading_before(doc, ref, "7.6 Software Testing and Prototype Evidence", 2)
    add_body_before(
        doc,
        ref,
        "The P2 prototype is not only a notebook result. It is connected to the Streamlit dashboard, the SQLite database, and local model directories. The focused Round 11 software test suite passes 17 of 17 tests.",
    )
    insert_table_before(
        doc,
        ref,
        [
            ["Area", "Evidence", "Status"],
            ["Application file", "app_upgrade.py exists and compiles.", "Pass"],
            ["Model files", "Round 11 gate and topic model directories are present.", "Pass"],
            ["Database", "SQLite database and required tables are reachable.", "Pass"],
            ["Prediction examples", "The review lab returns gate and topic outputs.", "Pass"],
            ["Total", "17 checks passed, 0 failed.", "Pass"],
        ],
        "Table 7.6: Round 11 software test summary.",
    )
    insert_image_before(
        doc,
        ref,
        FIG_REVIEW,
        "Figure 7.1: Round 11 review intelligence lab output.",
        5.9,
    )

    insert_page_break_before(doc, ref)
    add_heading_before(doc, ref, "CHAPTER 8: P2 Discussion, Conclusion and Future Work", 1)
    add_heading_before(doc, ref, "8.1 What P2 Adds Beyond P1", 2)
    add_body_before(
        doc,
        ref,
        "P2 changes the thesis from a strong progress report into a fuller applied AI study. P1 proved that the project direction was valid. P2 repairs the main task definition, adds stronger labels, tests a main statistical claim, checks new external data, evaluates the prototype with users, and documents the software evidence.",
    )
    add_body_before(
        doc,
        ref,
        "The most important technical change is the multi-label setting. It fits the real review problem better than single-label classification. The most important evaluation change is the separation between controlled test performance, natural audit behaviour, and external audit-like stress testing.",
    )

    add_heading_before(doc, ref, "8.2 Why Round 9 and Round 11 Have Different Roles", 2)
    add_body_before(
        doc,
        ref,
        "Round 9 is best for the thesis claim because it gives a clean significant comparison against XLM-R-ML. Round 11 is best for the deployed system because the two-stage gate helps the dashboard handle real input. These two choices do not conflict. They answer different questions.",
    )
    add_body_before(
        doc,
        ref,
        "The thesis should say: the main statistical claim is based on Round 9; the final Streamlit prototype uses the Round 11 deployment pipeline. This sentence should be repeated in the final methodology, results, and prototype sections to avoid confusion.",
    )

    add_heading_before(doc, ref, "8.3 External Generalisation and Domain Shift", 2)
    add_body_before(
        doc,
        ref,
        "Round 10 shows that the model becomes weaker on newly collected audit-like reviews. This is not a failure of the thesis. It is a useful finding. It shows that real tourism review streams can shift across platform, time, language, and place. Future work should collect a larger independent audit set and test domain adaptation without leaking audit labels into training.",
    )

    add_heading_before(doc, ref, "8.4 Applied AI and Software Engineering Contribution", 2)
    add_body_before(
        doc,
        ref,
        "The software contribution matters because the thesis is for a Master of Artificial Intelligence, not only for a model leaderboard. The final system links data, model inference, a database, a dashboard, user tasks, and software tests. This makes the work closer to a deployed applied AI pipeline.",
    )

    add_heading_before(doc, ref, "8.5 Final Contribution", 2)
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
        "Table 8.1: Final P2 contribution summary.",
    )

    add_heading_before(doc, ref, "8.6 Future Work", 2)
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
        "Table 8.2: Future work after P2.",
    )



def append_appendix_d(doc: Document) -> None:
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    h = doc.add_paragraph("Appendix D: P2 Model, User Study, and Deployment Evidence")
    h.style = "Heading 1"
    add = doc.add_paragraph
    p = add(
        "The P2 files are kept separate from the P1 archive. The main P2 folder is P2/ under the project root. The final demo package is stored at P2/demo_package/round11_demo_package_2026-05-17.zip. The software evidence is stored under P2/software_engineering_materials/."
    )
    set_font(p)
    items = [
        "Round 9 main research model path: models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42.",
        "Round 11 no complaint gate path: models/round11_no_complaint_gate_my_tourxlm_r_seed42/seed_42.",
        "Round 11 topic model path: models/round11_multilabel_my_tourxlm_r_ml_seed42/seed_42.",
        "Prototype file: app_upgrade.py.",
        "Database file: data/db/reviews.db.",
        "Software test report: software_testing/ROUND11_DEMO_TEST_REPORT.md.",
        "User study result folder: results/round9_user_study/.",
    ]
    for item in items:
        p = add(item, style="List Bullet")
        set_font(p)


def patch_static_toc(docx_path: Path) -> None:
    """Patch the static/cached TOC text inherited from the P1 file.

    The P1 file uses cached TOC text that LibreOffice does not refresh in
    headless mode. These page numbers are based on the rendered P2 PDF after
    the P2 chapters were added.
    """

    ns = {"w": W_NS}

    def para_text(p):
        return "".join(p.xpath(".//w:t/text()", namespaces=ns))

    def set_toc_text(p, title: str, page: str):
        p_pr = p.find(f"{{{W_NS}}}pPr")
        for child in list(p):
            if child is not p_pr:
                p.remove(child)
        r1 = etree.SubElement(p, f"{{{W_NS}}}r")
        t1 = etree.SubElement(r1, f"{{{W_NS}}}t")
        t1.text = title
        r2 = etree.SubElement(p, f"{{{W_NS}}}r")
        etree.SubElement(r2, f"{{{W_NS}}}tab")
        r3 = etree.SubElement(p, f"{{{W_NS}}}r")
        t3 = etree.SubElement(r3, f"{{{W_NS}}}t")
        t3.text = page

    with zipfile.ZipFile(docx_path, "r") as zin:
        entries = {name: zin.read(name) for name in zin.namelist()}

    root = etree.fromstring(entries["word/document.xml"])
    paragraphs = root.xpath(".//w:p", namespaces=ns)

    chapter5_para = None
    references_para = None
    toc_appendix_c_para = None
    toc_appendix_d_exists = False

    nonempty_idx = -1
    for p in paragraphs:
        text = para_text(p).strip()
        if not text:
            continue
        nonempty_idx += 1

        # Main cached Table of Contents. Keep this scope narrow so actual
        # headings in the document body are not accidentally changed.
        if nonempty_idx < 130 and text.startswith("CHAPTER 4: Current Results"):
            set_toc_text(p, "CHAPTER 4: P1 Results, Diagnostic Findings and Round 5 Baseline", "52")
        elif nonempty_idx < 130 and text.startswith("CHAPTER 5: Final Work Plan"):
            set_toc_text(p, "CHAPTER 5: P2 Development Status and Journal Preparation Plan", "70")
            chapter5_para = p
        elif nonempty_idx < 130 and text.startswith("References") and text.endswith("75"):
            set_toc_text(p, "References", "87")
            references_para = p
        elif nonempty_idx < 130 and text.startswith("List of Publications and Papers Presented"):
            set_toc_text(p, "List of Publications and Papers Presented", "97")
        elif nonempty_idx < 130 and text.startswith("Appendix A: Annotation Codebook") and text.endswith("84"):
            set_toc_text(p, "Appendix A: Annotation Codebook (7-class complaint topic + 3-class sentiment)", "97")
        elif nonempty_idx < 130 and text.startswith("Appendix B: LLM Zero-Shot Prompt Template"):
            set_toc_text(p, "Appendix B: LLM Zero-Shot Prompt Template", "100")
        elif nonempty_idx < 130 and text.startswith("Appendix C: Current Round 5 Model"):
            set_toc_text(p, "Appendix C: Current Round 5 Model, Database, and Demo Paths", "101")
            toc_appendix_c_para = p
        elif nonempty_idx < 130 and text.startswith("Appendix D: P2 Model"):
            set_toc_text(p, "Appendix D: P2 Model, User Study, and Deployment Evidence", "102")
            toc_appendix_d_exists = True

        # Static List of Figures page.
        elif nonempty_idx < 160 and text.startswith("Figure 4.1: TAPT step ablation curve"):
            set_toc_text(p, "Figure 4.1: TAPT step ablation curve.", "58")
        elif nonempty_idx < 160 and text.startswith("Figure 6.1: Round 11 deployment architecture"):
            set_toc_text(p, "Figure 6.1: Round 11 deployment architecture.", "77")
        elif nonempty_idx < 160 and text.startswith("Figure 7.1: Round 11 review intelligence lab output"):
            set_toc_text(p, "Figure 7.1: Round 11 review intelligence lab output.", "83")

        # Static List of Tables page.
        elif nonempty_idx < 160 and text.startswith("Table 3.1:"):
            set_toc_text(p, "Table 3.1: Round 4 verified complaint topic data distribution.", "37")
        elif nonempty_idx < 160 and text.startswith("Table 3.2:"):
            set_toc_text(p, "Table 3.2: Round 5 multi-label data update.", "40")
        elif nonempty_idx < 160 and text.startswith("Table 4.1:"):
            set_toc_text(p, "Table 4.1: Sentiment classification results.", "52")
        elif nonempty_idx < 160 and text.startswith("Table 4.2:"):
            set_toc_text(p, "Table 4.2: Complaint topic classification results.", "54")
        elif nonempty_idx < 160 and text.startswith("Table 4.3:"):
            set_toc_text(p, "Table 4.3: MY-TourXLM-R vs LLM zero-shot baselines.", "55")
        elif nonempty_idx < 160 and text.startswith("Table 4.4:"):
            set_toc_text(p, "Table 4.4: TAPT step ablation results.", "57")
        elif nonempty_idx < 160 and text.startswith("Table 4.5:"):
            set_toc_text(p, "Table 4.5: Two-round Cohen's kappa (Cohen, 1960) inter-annotator agreement.", "59")
        elif nonempty_idx < 160 and text.startswith("Table 4.6:"):
            set_toc_text(p, "Table 4.6: Error analysis category distribution.", "60")
        elif nonempty_idx < 160 and text.startswith("Table 4.7:"):
            set_toc_text(p, "Table 4.7: Round 5 expanded-1500 multi-label results.", "67")
        elif nonempty_idx < 160 and text.startswith("Table 4.8:"):
            set_toc_text(p, "Table 4.8: Current prototype and database checks.", "68")
        elif nonempty_idx < 160 and text.startswith("Table 5.1:"):
            set_toc_text(p, "Table 5.1: Final work schedule and remaining tasks.", "72")
        elif nonempty_idx < 160 and text.startswith("Table 6.1:"):
            set_toc_text(p, "Table 6.1: P2 development stages from Round 5 to Round 11.", "75")
        elif nonempty_idx < 160 and text.startswith("Table 6.2:"):
            set_toc_text(p, "Table 6.2: Research model and deployment model roles.", "76")
        elif nonempty_idx < 160 and text.startswith("Table 7.1:"):
            set_toc_text(p, "Table 7.1: Round 9 controlled test result.", "78")
        elif nonempty_idx < 160 and text.startswith("Table 7.2:"):
            set_toc_text(p, "Table 7.2: Round 9 natural audit result.", "79")
        elif nonempty_idx < 160 and text.startswith("Table 7.3:"):
            set_toc_text(p, "Table 7.3: Round 10 external audit-like stress test.", "79")
        elif nonempty_idx < 160 and text.startswith("Table 7.4:"):
            set_toc_text(p, "Table 7.4: Round 11 deployment model result.", "80")
        elif nonempty_idx < 160 and text.startswith("Table 7.5:"):
            set_toc_text(p, "Table 7.5: User study summary.", "81")
        elif nonempty_idx < 160 and text.startswith("Table 7.6:"):
            set_toc_text(p, "Table 7.6: Round 11 software test summary.", "82")
        elif nonempty_idx < 160 and text.startswith("Table 8.1:"):
            set_toc_text(p, "Table 8.1: Final P2 contribution summary.", "85")
        elif nonempty_idx < 160 and text.startswith("Table 8.2:"):
            set_toc_text(p, "Table 8.2: Future work after P2.", "86")

        # Static List of Appendices page. This is separate from the TOC.
        elif 145 <= nonempty_idx <= 170 and text.startswith("Appendix A: Annotation Codebook"):
            set_toc_text(p, "Appendix A: Annotation Codebook (7-class complaint topic + 3-class sentiment)", "97")
        elif 145 <= nonempty_idx <= 170 and text.startswith("Appendix B: LLM Zero-Shot Prompt Template"):
            set_toc_text(p, "Appendix B: LLM Zero-Shot Prompt Template", "100")
        elif 145 <= nonempty_idx <= 170 and text.startswith("Appendix C: Current Round 5 Model"):
            set_toc_text(p, "Appendix C: Current Round 5 Model, Database, and Demo Paths", "101")
        elif 145 <= nonempty_idx <= 170 and text.startswith("Appendix D: P2 Model"):
            set_toc_text(p, "Appendix D: P2 Model, User Study, and Deployment Evidence", "102")

    if chapter5_para is not None and references_para is not None:
        for title, page in [
            ("CHAPTER 6: P2 Multi-label Extension", "75"),
            ("CHAPTER 7: P2 Results and Prototype Evaluation", "78"),
            ("CHAPTER 8: P2 Discussion, Conclusion and Future Work", "84"),
        ]:
            new_p = deepcopy(chapter5_para)
            set_toc_text(new_p, title, page)
            references_para.addprevious(new_p)

    if toc_appendix_c_para is not None and not toc_appendix_d_exists:
        new_p = deepcopy(toc_appendix_c_para)
        set_toc_text(new_p, "Appendix D: P2 Model, User Study, and Deployment Evidence", "102")
        toc_appendix_c_para.addnext(new_p)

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
    if not P1.exists():
        raise FileNotFoundError(P1)
    shutil.copy2(P1, OUT)

    doc = Document(OUT)
    # Update Chapter 5 before adding front-matter rows. Chapter 5 is a small
    # local rewrite over fixed P1 paragraphs, while front-matter insertions
    # change paragraph indices.
    update_chapter4_p1_status(doc)
    update_chapter5(doc)
    update_front_matter(doc)
    insert_p2_chapters(doc)
    append_appendix_d(doc)
    doc.save(OUT)
    patch_static_toc(OUT)
    shutil.copy2(OUT, ARCHIVE_COPY)
    print(f"Created {OUT}")
    print(f"Archived {ARCHIVE_COPY}")


if __name__ == "__main__":
    main()
