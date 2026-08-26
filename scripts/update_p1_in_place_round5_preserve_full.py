from __future__ import annotations

import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parents[1]
BACKUP = ROOT / "YANG_JIONG_P1_ORIGINAL_BACKUP_BEFORE_ROUND5_INPLACE_2026-05-13.docx"
TARGET = ROOT / "YANG_JIONG_P1.docx"
COPY_OUT = ROOT / "thesis_drafts" / "YANG_JIONG_P1_INPLACE_UPDATED_ROUND5_FULL_2026-05-13.docx"
PDF_OUT = ROOT / "thesis_drafts" / "YANG_JIONG_P1_INPLACE_UPDATED_ROUND5_FULL_2026-05-13.pdf"


def body_children(doc: Document):
    return list(doc._body._element)


def element_text(el) -> str:
    if el.tag.endswith("}p"):
        return "".join(t.text or "" for t in el.iter(qn("w:t"))).strip()
    return ""


def find_child_by_text(doc: Document, text: str) -> int:
    for i, child in enumerate(body_children(doc)):
        if element_text(child) == text:
            return i
    raise ValueError(f"Text not found: {text}")


def delete_between(doc: Document, start_text: str, end_text: str | None) -> None:
    children = body_children(doc)
    start = find_child_by_text(doc, start_text)
    end = len(children) if end_text is None else find_child_by_text(doc, end_text)
    body = doc._body._element
    for child in children[start + 1 : end]:
        body.remove(child)


def insert_paragraph_after(anchor_el, doc: Document, text: str = "", style: str | None = None, bold: bool = False):
    new_p = OxmlElement("w:p")
    anchor_el.addnext(new_p)
    p = Paragraph(new_p, doc._body)
    if style:
        p.style = doc.styles[style]
    if text:
        run = p.add_run(text)
        run.bold = bold
    if style in (None, "Normal"):
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p._p


def insert_toc_field_after(anchor_el, doc: Document):
    new_p = OxmlElement("w:p")
    anchor_el.addnext(new_p)
    p = Paragraph(new_p, doc._body)
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run._r.append(fld_begin)
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = ' TOC \\o "1-3" \\h \\z \\u '
    run._r.append(instr)
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run._r.append(fld_sep)
    text = OxmlElement("w:t")
    text.text = "Right-click and update field to generate the table of contents."
    run._r.append(text)
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_end)
    return p._p


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def insert_table_after(anchor_el, doc: Document, headers: list[str], rows: list[list[str]], caption: str):
    anchor_el = insert_paragraph_after(anchor_el, doc, caption, style="Caption", bold=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.autofit = True
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = header
        shade_cell(table.rows[0].cells[i], "D9EAF7")
        for run in table.rows[0].cells[i].paragraphs[0].runs:
            run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    if len(headers) == 3:
        widths = [Inches(1.2), Inches(3.3), Inches(2.0)]
    elif len(headers) == 4:
        widths = [Inches(1.5), Inches(1.4), Inches(1.5), Inches(2.2)]
    else:
        widths = None
    for row in table.rows:
        for i, cell in enumerate(row.cells):
            if widths and i < len(widths):
                cell.width = widths[i]
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(0)
                for run in para.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(10)
    tbl_el = table._tbl
    tbl_el.getparent().remove(tbl_el)
    anchor_el.addnext(tbl_el)
    return tbl_el


def add_blocks_after(doc: Document, anchor_text: str, blocks: list[dict]) -> None:
    anchor = body_children(doc)[find_child_by_text(doc, anchor_text)]
    for block in blocks:
        kind = block["type"]
        if kind == "heading":
            anchor = insert_paragraph_after(anchor, doc, block["text"], style=f"Heading {block.get('level', 2)}")
        elif kind == "p":
            anchor = insert_paragraph_after(anchor, doc, block["text"], style="Normal")
        elif kind == "left":
            anchor = insert_paragraph_after(anchor, doc, block["text"], style="Normal")
            Paragraph(anchor, doc._body).paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        elif kind == "bullet":
            anchor = insert_paragraph_after(anchor, doc, block["text"], style="List Bullet")
        elif kind == "table":
            anchor = insert_table_after(anchor, doc, block["headers"], block["rows"], block["caption"])
        elif kind == "toc":
            anchor = insert_toc_field_after(anchor, doc)
        elif kind == "page_break":
            new_p = Paragraph(OxmlElement("w:p"), doc._body)
            new_p.add_run().add_break(WD_BREAK.PAGE)
            p_el = new_p._p
            anchor.addnext(p_el)
            anchor = p_el
        else:
            raise ValueError(kind)


def add_blocks_before(doc: Document, before_text: str, blocks: list[dict]) -> None:
    # Insert after the previous body element by using a temporary anchor.
    idx = find_child_by_text(doc, before_text)
    children = body_children(doc)
    if idx == 0:
        raise ValueError("Cannot insert before first element.")
    anchor = children[idx - 1]
    for block in blocks:
        kind = block["type"]
        if kind == "heading":
            anchor = insert_paragraph_after(anchor, doc, block["text"], style=f"Heading {block.get('level', 2)}")
        elif kind == "p":
            anchor = insert_paragraph_after(anchor, doc, block["text"], style="Normal")
        elif kind == "left":
            anchor = insert_paragraph_after(anchor, doc, block["text"], style="Normal")
            Paragraph(anchor, doc._body).paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        elif kind == "bullet":
            anchor = insert_paragraph_after(anchor, doc, block["text"], style="List Bullet")
        elif kind == "table":
            anchor = insert_table_after(anchor, doc, block["headers"], block["rows"], block["caption"])
        elif kind == "toc":
            anchor = insert_toc_field_after(anchor, doc)
        elif kind == "page_break":
            new_p = Paragraph(OxmlElement("w:p"), doc._body)
            new_p.add_run().add_break(WD_BREAK.PAGE)
            p_el = new_p._p
            anchor.addnext(p_el)
            anchor = p_el
        else:
            raise ValueError(kind)


def apply_style(doc: Document) -> None:
    for style_name in ["Normal", "Heading 1", "Heading 2", "Heading 3", "Caption"]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    doc.styles["Normal"].font.size = Pt(12)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.5
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)


def get_latest_numbers() -> dict:
    with (ROOT / "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/aggregate_summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)
    with (ROOT / "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/bootstrap_my_vs_xlmr_test.json").open("r", encoding="utf-8") as f:
        boot_test = json.load(f)
    with (ROOT / "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/bootstrap_my_vs_xlmr_natural_audit.json").open("r", encoding="utf-8") as f:
        boot_audit = json.load(f)
    return {"summary": summary, "boot_test": boot_test, "boot_audit": boot_audit}


def update_title(doc: Document) -> None:
    old = "Multilingual Sentiment Analysis and Complaint Topic Identification in Malaysian Tourism Reviews"
    new = "Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews"
    for para in doc.paragraphs:
        if old in para.text:
            para.text = para.text.replace(old, new)
        if para.text.strip().startswith("Title of Project Paper: Multilingual Sentiment Analysis"):
            para.text = "Title of Project Paper: " + new


def update_front_matter(doc: Document) -> None:
    add_blocks_before(doc, "Abstract", [
        {"type": "heading", "level": 2, "text": "Acknowledgements"},
        {"type": "p", "text": "I would like to thank my supervisor, Dr. Uzair Ishtiaq, for his guidance during this research project. I also thank the annotators who helped with the independent review of complaint-topic labels. Their work helped improve the reliability of the Round 5 multi-label dataset. I am also grateful to my classmates and friends who tested the prototype and gave practical feedback."},
    ])
    add_blocks_before(doc, "List of Figures", [
        {"type": "heading", "level": 2, "text": "Table of Contents"},
        {"type": "toc"},
    ])
    delete_between(doc, "List of Symbols and Abbreviations", "List of Appendices")
    add_blocks_after(doc, "List of Symbols and Abbreviations", [
        {"type": "left", "text": "API: Application Programming Interface"},
        {"type": "left", "text": "BERT: Bidirectional Encoder Representations from Transformers"},
        {"type": "left", "text": "CI: Confidence Interval"},
        {"type": "left", "text": "F1: Harmonic mean of precision and recall"},
        {"type": "left", "text": "IAA: Inter-Annotator Agreement"},
        {"type": "left", "text": "LLM: Large Language Model"},
        {"type": "left", "text": "MLM: Masked Language Modelling"},
        {"type": "left", "text": "NLP: Natural Language Processing"},
        {"type": "left", "text": "TAPT: Task-Adaptive Pretraining"},
        {"type": "left", "text": "XLM-R: XLM-RoBERTa"},
        {"type": "left", "text": "κ: Cohen's kappa coefficient"},
    ])


def replace_abstracts(doc: Document) -> None:
    abstract = [
        {"type": "p", "text": "Online tourism reviews are useful service signals for Malaysia. In 2024, Malaysia recorded 37,961,485 visitor arrivals and RM106.8 billion in tourism receipts (Tourism Malaysia, 2024). Review collections are large and multilingual, so managers cannot process them by hand. This study builds a multilingual NLP workflow for reviews from Google Play, Tripadvisor, and Google Reviews."},
        {"type": "p", "text": "The study evaluates two tasks. The first task is three-class sentiment classification on 21,532 reviews. Plain mBERT is the strongest sentiment model, with a test macro-F1 of 0.7668. The second and main task is complaint topic identification. The earlier single-label setting produced useful results, but error analysis showed that many reviews mention more than one issue. For this reason, the current thesis adds a Round 5 multi-label extension."},
        {"type": "p", "text": "The current proposed model is MY-TourXLM-R-ML. It uses the domain-adapted MY-TourXLM-R encoder and replaces the single-label head with a sigmoid multi-label head. The latest Round 5 expanded-1500 experiment uses 1,500 final gold rows and 2,040 training rows. MY-TourXLM-R-ML reaches 0.6188 test macro-F1, while XLM-R-ML reaches 0.6032. The paired bootstrap 95% confidence interval is [0.0026, 0.0294], and all five seeds favour MY-TourXLM-R-ML. The audit macro-F1 is 0.6423, with no clear audit regression."},
        {"type": "p", "text": "The model is connected to a SQLite-backed Streamlit prototype. The current demo uses the Round 5 expanded-1500 model and passes four software tests covering model files, database tables, prediction examples, and Streamlit launch. The study contributes a Malaysian multilingual tourism review benchmark, a verified multi-label complaint-topic gold set, a domain-adapted multilingual encoder, a statistically checked evaluation process, and a working research prototype."},
        {"type": "left", "text": "Keywords: multilingual sentiment analysis, multi-label complaint topic identification, Malaysian tourism reviews, task-adaptive pretraining, paired bootstrap confidence intervals."},
    ]
    abstrak = [
        {"type": "p", "text": "Ulasan pelancongan dalam talian ialah sumber maklum balas yang penting untuk Malaysia. Pada tahun 2024, Malaysia merekodkan 37,961,485 ketibaan pelawat dan RM106.8 bilion dalam penerimaan pelancongan (Tourism Malaysia, 2024). Jumlah ulasan yang besar sukar dibaca secara manual. Kajian ini membina aliran kerja NLP pelbagai bahasa untuk ulasan daripada Google Play, Tripadvisor, dan Google Reviews."},
        {"type": "p", "text": "Kajian ini menilai dua tugas. Tugas pertama ialah pengelasan sentimen tiga kelas untuk 21,532 ulasan. mBERT biasa memberikan keputusan terbaik dengan makro-F1 ujian 0.7668. Tugas kedua dan utama ialah pengenalpastian topik aduan. Tetapan satu label pada peringkat awal berguna, tetapi analisis ralat menunjukkan banyak ulasan mengandungi lebih daripada satu isu. Oleh itu, kajian semasa menambah peluasan Round 5 pelbagai label."},
        {"type": "p", "text": "Model yang dicadangkan sekarang ialah MY-TourXLM-R-ML. Model ini menggunakan pengekod MY-TourXLM-R dan kepala sigmoid pelbagai label. Eksperimen Round 5 expanded-1500 menggunakan 1,500 baris emas dan 2,040 baris latihan. MY-TourXLM-R-ML mencapai makro-F1 ujian 0.6188, berbanding 0.6032 untuk XLM-R-ML. Selang keyakinan bootstrap berpasangan 95% ialah [0.0026, 0.0294], dan kelima-lima seed memihak kepada MY-TourXLM-R-ML."},
        {"type": "p", "text": "Model ini disambungkan kepada prototaip Streamlit dengan pangkalan data SQLite. Prototaip semasa menggunakan model Round 5 expanded-1500 dan lulus empat ujian perisian. Kajian ini menyumbang set data ulasan pelancongan pelbagai bahasa, set emas topik aduan pelbagai label, pengekod pelbagai bahasa yang disesuaikan dengan domain, proses penilaian statistik, dan prototaip penyelidikan yang berfungsi."},
        {"type": "left", "text": "Kata kunci: analisis sentimen pelbagai bahasa, pengenalpastian topik aduan pelbagai label, ulasan pelancongan Malaysia, pra-latihan adaptif tugas, selang keyakinan bootstrap berpasangan."},
    ]
    delete_between(doc, "Abstract", "Abstrak")
    add_blocks_after(doc, "Abstract", abstract)
    delete_between(doc, "Abstrak", "List of Figures")
    add_blocks_after(doc, "Abstrak", abstrak)


def update_lists(doc: Document) -> None:
    delete_between(doc, "List of Tables", "List of Symbols and Abbreviations")
    add_blocks_after(doc, "List of Tables", [
        {"type": "left", "text": "Table 3.1: Round 4 verified complaint-topic data distribution."},
        {"type": "left", "text": "Table 3.2: Round 5 multi-label data update."},
        {"type": "left", "text": "Table 4.1: Sentiment classification results."},
        {"type": "left", "text": "Table 4.2: Complaint topic classification results."},
        {"type": "left", "text": "Table 4.3: MY-TourXLM-R vs LLM zero-shot baselines."},
        {"type": "left", "text": "Table 4.4: TAPT step ablation results."},
        {"type": "left", "text": "Table 4.5: Two-round Cohen's kappa inter-annotator agreement."},
        {"type": "left", "text": "Table 4.6: Error analysis category distribution."},
        {"type": "left", "text": "Table 4.7: Round 5 expanded-1500 multi-label results."},
        {"type": "left", "text": "Table 4.8: Current prototype and database checks."},
        {"type": "left", "text": "Table 5.1: Research work schedule."},
    ])
    delete_between(doc, "List of Appendices", "Chapter 1: Introduction")
    add_blocks_after(doc, "List of Appendices", [
        {"type": "left", "text": "Appendix A: Annotation Codebook (7-class complaint topic + 3-class sentiment)"},
        {"type": "left", "text": "Appendix B: LLM Zero-Shot Prompt Template"},
        {"type": "left", "text": "Appendix C: Current Round 5 Model, Database, and Demo Paths"},
    ])


def update_research_questions(doc: Document) -> None:
    delete_between(doc, "1.4 Research Questions", "1.5 Research Objectives")
    add_blocks_after(doc, "1.4 Research Questions", [
        {"type": "p", "text": "This study now uses the following research questions. They keep the original sentiment and complaint-topic scope, but they also reflect the latest Round 5 multi-label extension."},
        {"type": "bullet", "text": "RQ1. How do classical models and multilingual transformers compare on three-class sentiment classification for Malaysian tourism reviews?"},
        {"type": "bullet", "text": "RQ2. Can a domain-adapted XLM-R encoder improve complaint topic classification when compared with a vanilla XLM-R baseline?"},
        {"type": "bullet", "text": "RQ3. Does a multi-label complaint-topic setting better match the real structure of tourism complaint reviews than a forced single-label setting?"},
        {"type": "bullet", "text": "RQ4. Does MY-TourXLM-R-ML improve over the direct XLM-R-ML baseline under five-seed and paired-bootstrap evaluation?"},
        {"type": "bullet", "text": "RQ5. Can the final model output be integrated into a database-backed Streamlit prototype for review monitoring and management support?"},
    ])
    delete_between(doc, "1.5 Research Objectives", "1.6 Scope of Study")
    add_blocks_after(doc, "1.5 Research Objectives", [
        {"type": "bullet", "text": "RO1. To build and evaluate a multilingual sentiment benchmark from 21,532 Malaysian tourism reviews."},
        {"type": "bullet", "text": "RO2. To construct verified complaint-topic gold data and extend it from a single-label setting to a multi-label setting."},
        {"type": "bullet", "text": "RO3. To develop MY-TourXLM-R and MY-TourXLM-R-ML as domain-adapted multilingual models for Malaysian tourism reviews."},
        {"type": "bullet", "text": "RO4. To evaluate the models with macro-F1, micro-F1, samples-F1, subset accuracy, Hamming loss, seed wins, audit-set checking, and paired bootstrap confidence intervals."},
        {"type": "bullet", "text": "RO5. To connect the final model to a SQLite-backed Streamlit prototype and verify the prototype with software tests."},
    ])


def add_round5_intro(doc: Document) -> None:
    add_blocks_before(doc, "Chapter 2: Literature Review", [
        {"type": "heading", "level": 2, "text": "1.8 Latest Round 5 Update"},
        {"type": "p", "text": "The current version of the project adds a Round 5 multi-label extension. This update does not replace the original research direction. It strengthens it. The earlier single-label complaint model showed that the task was difficult. The error analysis then showed why it was difficult: many reviews contain more than one valid complaint topic. A review can mention slow service, dirty facilities, and poor value in the same text. A forced single-label task loses this structure."},
        {"type": "p", "text": "The latest model is therefore MY-TourXLM-R-ML. It keeps the domain-adapted MY-TourXLM-R encoder and changes the output layer to a sigmoid multi-label head. The direct baseline is XLM-R-ML, which uses the same multi-label head on top of vanilla xlm-roberta-base. This design keeps the comparison fair because the two models differ mainly in the encoder weights."},
        {"type": "p", "text": "The latest Round 5 expanded-1500 experiment gives the strongest model claim in this P1. MY-TourXLM-R-ML improves over XLM-R-ML on the controlled test split, with a paired bootstrap 95% confidence interval that does not cross zero. This is now the main model result. The earlier single-label MY-TourXLM-R result remains important as the stage that exposed the multi-label problem."},
    ])


def replace_research_gap(doc: Document) -> None:
    delete_between(doc, "2.11 Research Gap", "Chapter 3: Research Methodology")
    add_blocks_after(doc, "2.11 Research Gap", [
        {"type": "p", "text": "The literature reviewed in this chapter shows progress in tourism review mining, multilingual sentiment analysis, transformer modelling, complaint identification, multi-label classification, and statistical validation. Five gaps remain. These gaps define the contribution of this study."},
        {"type": "p", "text": "First, Malaysian multilingual tourism review data remains under-studied. Recent tourism-review studies show that BERT-based models are useful for hotel and experience reviews (Wen et al., 2023; Zhang et al., 2024). However, many studies still use one main language, translated data, or cleaner benchmark data. In the dataset collected for this study, English, Chinese, Malay, mixed-language, and unknown-language reviews appear in one workflow. This is an empirical property of the project dataset, not a general claim about all Malaysian tourism reviews."},
        {"type": "p", "text": "Second, evaluation depth remains uneven. Many studies report accuracy or a single F1 score. They do not always report neutral-class weakness, language-specific behaviour, audit-set robustness, seed stability, or confidence intervals. This study uses macro-F1, multi-seed evaluation, audit checking, and paired bootstrap confidence intervals."},
        {"type": "p", "text": "Third, complaint understanding often stops at sentiment prediction or unsupervised topic discovery. A negative sentiment label does not tell a manager what service area needs action. This study therefore builds a verified complaint-topic benchmark and evaluates supervised complaint-topic models."},
        {"type": "p", "text": "Fourth, single-label complaint modelling is too narrow for many real reviews. A review can contain service, cleanliness, value, and location issues at the same time. The Round 5 update addresses this gap by adding a multi-label complaint-topic setting, which is supported by multi-label classification literature (Han et al., 2023)."},
        {"type": "p", "text": "Fifth, applied reproducibility remains limited. Many studies report scores, but fewer studies connect data preparation, model prediction, statistical validation, database storage, software testing, and a user-facing prototype. This study addresses this gap with a SQLite-backed Streamlit prototype and a software test report."},
    ])


def add_round5_methodology(doc: Document) -> None:
    add_blocks_before(doc, "3.3 Data Preprocessing", [
        {"type": "heading", "level": 3, "text": "3.2.3 Round 5 Multi-label Complaint Topic Extension"},
        {"type": "p", "text": "The Round 5 extension builds on the Round 4 verified complaint data. The purpose is to correct the main weakness found in the single-label setting. The Round 4 error analysis showed that many reviews contain more than one valid complaint topic. Because of this, Round 5 adds secondary and third topic labels where needed."},
        {"type": "p", "text": "The current Round 5 final gold set contains 1,500 multi-label rows. It combines the first 500 adjudicated rows and an additional 1,000-row expansion. The expanded training set contains 2,040 rows. The validation, test, and audit sets remain 523, 528, and 258 rows. This design keeps the main held-out test split stable while giving the model more multi-label training evidence."},
        {"type": "table", "caption": "Table 3.2. Round 5 multi-label data update.", "headers": ["Data asset", "Rows", "Purpose"], "rows": [
            ["Round 5 final multi-label gold", "1,500", "Adjudicated gold labels with one or more complaint topics."],
            ["Expanded training set", "2,040", "Main training set for the latest multi-label model."],
            ["Validation / test / audit", "523 / 528 / 258", "Model selection, held-out test, and natural audit checks."],
            ["Database table", "thesis_round5_expanded1500_train", "SQLite table used by the demo and reporting layer."],
        ]},
    ])
    add_blocks_before(doc, "3.6 MY-TourXLM-R: Task-Adaptive Pretraining", [
        {"type": "heading", "level": 3, "text": "3.5.1 Current Multi-label Model: MY-TourXLM-R-ML"},
        {"type": "p", "text": "The latest model is MY-TourXLM-R-ML. It uses the MY-TourXLM-R encoder and replaces the old single-label softmax classifier with a sigmoid multi-label classifier. The output layer has seven units, one for each complaint topic: food, service, facility_condition, cleanliness, value, location_access, and other. Each unit returns one probability."},
        {"type": "p", "text": "The direct baseline is XLM-R-ML. It uses xlm-roberta-base with the same sigmoid multi-label head. This comparison is important because it isolates the effect of the domain-adapted encoder. If both models use the same head and the same training data, the difference comes mainly from the encoder adaptation."},
        {"type": "p", "text": "The multi-label models use per-label thresholds selected on the validation set. This matters because the seven complaint labels are not equally frequent. For example, the threshold for a common label should not be forced to match the threshold for a rare label. The threshold values are frozen before test and audit evaluation."},
    ])
    delete_between(doc, "3.10 Software Prototype and Testing", "3.11 Evaluation Strategy")
    add_blocks_after(doc, "3.10 Software Prototype and Testing", [
        {"type": "p", "text": "The current software prototype is implemented in `app_upgrade.py`. It runs with `streamlit run app_upgrade.py`. The prototype uses the SQLite database `data/db/reviews.db` as the persistent store. The database stores processed reviews, Round 5 gold tables, model summaries, model inventory, and demo support tables."},
        {"type": "p", "text": "The current demo model is stored at `models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42`. The checkpoint includes `model_state.pt`, tokenizer files, metrics, test predictions, audit predictions, and a model manifest. The model is loaded by the Review Intelligence Lab page in the Streamlit application."},
        {"type": "p", "text": "The prototype is tested with a focused software test script. The tests check four things: model files, database tables, prediction examples, and Streamlit launch. The latest test report shows four passed tests and zero failed tests."},
    ])


def add_round5_results(doc: Document, nums: dict) -> None:
    summary = nums["summary"]
    boot_test = nums["boot_test"]
    boot_audit = nums["boot_audit"]
    x = summary["xlmr_ml"]
    m = summary["my_tourxlm_r_ml"]
    rows = [
        ["Test macro-F1", f"{x['test_macro_f1_mean']:.4f}", f"{m['test_macro_f1_mean']:.4f}", f"+{boot_test['bootstrap']['macro_f1']['mean_delta']:.4f}, CI [{boot_test['bootstrap']['macro_f1']['ci_low']:.4f}, {boot_test['bootstrap']['macro_f1']['ci_high']:.4f}]"],
        ["Test micro-F1", f"{x['test_micro_f1_mean']:.4f}", f"{m['test_micro_f1_mean']:.4f}", f"+{boot_test['bootstrap']['micro_f1']['mean_delta']:.4f}"],
        ["Test samples-F1", f"{x['test_samples_f1_mean']:.4f}", f"{m['test_samples_f1_mean']:.4f}", f"+{boot_test['bootstrap']['samples_f1']['mean_delta']:.4f}"],
        ["Test subset accuracy", f"{x['test_subset_accuracy_mean']:.4f}", f"{m['test_subset_accuracy_mean']:.4f}", f"+{boot_test['bootstrap']['subset_accuracy']['mean_delta']:.4f}"],
        ["Test Hamming loss", f"{x['test_hamming_loss_mean']:.4f}", f"{m['test_hamming_loss_mean']:.4f}", f"{boot_test['bootstrap']['hamming_loss']['mean_delta']:.4f}; lower is better"],
        ["Audit macro-F1", f"{x['audit_macro_f1_mean']:.4f}", f"{m['audit_macro_f1_mean']:.4f}", f"CI [{boot_audit['bootstrap']['macro_f1']['ci_low']:.4f}, {boot_audit['bootstrap']['macro_f1']['ci_high']:.4f}]"],
    ]
    add_blocks_before(doc, "Chapter 5: Work Plan and P2 Upgrade Plan", [
        {"type": "heading", "level": 2, "text": "4.9 Latest Round 5 Multi-label Results"},
        {"type": "p", "text": "The latest results update the thesis from a single-label complaint model to a multi-label complaint model. This is the main change after the earlier P1 draft. The single-label MY-TourXLM-R result is still reported because it explains the research path. However, the latest final model is MY-TourXLM-R-ML."},
        {"type": "table", "caption": "Table 4.7. Round 5 expanded-1500 multi-label results.", "headers": ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Main comparison"], "rows": rows},
        {"type": "p", "text": "The test-set result is statistically secure. MY-TourXLM-R-ML reaches 0.6188 test macro-F1, while XLM-R-ML reaches 0.6032. The paired bootstrap mean macro-F1 gain is 0.0152, with 95% CI [0.0026, 0.0294]. All five seeds favour MY-TourXLM-R-ML."},
        {"type": "p", "text": "The audit-set result is more conservative. MY-TourXLM-R-ML reaches 0.6423 audit macro-F1. The audit delta is 0.0002, with 95% CI [-0.0190, 0.0202]. This means the model improves the controlled test split and remains comparable on the natural audit split."},
        {"type": "p", "text": "The correct claim is therefore precise: MY-TourXLM-R-ML significantly improves over XLM-R-ML on the controlled Round 5 test split, while audit performance remains comparable. The study does not claim that the model is a new transformer architecture. The model contribution is the combination of a domain-adapted encoder, a multi-label output layer, and a verified multi-label complaint benchmark."},
        {"type": "heading", "level": 2, "text": "4.10 Current Prototype and Database Checks"},
        {"type": "table", "caption": "Table 4.8. Current prototype and database checks.", "headers": ["Item", "Current value", "Status"], "rows": [
            ["Demo app", "app_upgrade.py", "Current Streamlit app."],
            ["Database", "data/db/reviews.db", "Current SQLite database."],
            ["Model", "models/.../seed_42", "Round 5 demo checkpoint."],
            ["Model file", "model_state.pt, 1060.75 MB", "PASS"],
            ["DB tables", "Round 5 tables found", "PASS"],
            ["Examples", "English, Chinese, Malay-English", "PASS"],
            ["Smoke test", "HTTP 200", "PASS"],
        ]},
        {"type": "p", "text": "The prototype is not only a display page. It connects model inference, database tables, model inventory, review-level inspection, and management response suggestions. This software layer supports the applied artificial intelligence direction of the thesis."},
    ])


def update_chapter5(doc: Document) -> None:
    for para in doc.paragraphs:
        if para.text.strip() == "Chapter 5: Work Plan and P2 Upgrade Plan":
            para.text = "Chapter 5: Final Work Plan and Journal Preparation Plan"
            break
    add_blocks_after(doc, "Chapter 5: Final Work Plan and Journal Preparation Plan", [
        {"type": "heading", "level": 2, "text": "5.1 Current Final Thesis Position"},
        {"type": "p", "text": "The project is now stronger than the earlier P1 version. The earlier version had a useful but non-significant single-label gain over XLM-R. The current version has a Round 5 multi-label model with a statistically secure test-set improvement over the direct XLM-R-ML baseline. This should be the main model claim when the work is presented to the supervisor."},
        {"type": "p", "text": "The final thesis should still be written carefully. It should not claim a new transformer architecture. It should claim a verified Malaysian tourism review benchmark, a domain-adapted multilingual encoder, a multi-label complaint-topic extension, a statistically checked comparison, and a working software prototype."},
        {"type": "heading", "level": 2, "text": "5.2 Remaining Work Before Final Thesis"},
        {"type": "bullet", "text": "Clean the thesis narrative so that Round 4 is presented as the diagnostic stage and Round 5 is presented as the current final model stage."},
        {"type": "bullet", "text": "Ask the supervisor whether the final submission should include all Round 5 annotation files as appendices or only summary tables."},
        {"type": "bullet", "text": "Run one final software smoke test before presentation day."},
        {"type": "bullet", "text": "Prepare presentation slides that show the problem, data, model path, Round 5 result, audit result, and demo workflow."},
        {"type": "heading", "level": 2, "text": "5.3 Journal Preparation Direction"},
        {"type": "p", "text": "For journal preparation, the safest positioning is applied multilingual NLP and software-supported tourism review intelligence. The paper should not be framed as a pure architecture paper. It should be framed as a complete empirical and applied system study with data construction, model adaptation, multi-label formulation, statistical validation, database-backed implementation, and software testing."},
    ])


def append_references(doc: Document) -> None:
    existing = "\n".join(p.text for p in doc.paragraphs)
    refs = [
        "Han, M., Wu, H., Chen, Z., Li, M., & Zhang, X. (2023). A survey of multi-label classification based on supervised and semi-supervised learning. International Journal of Machine Learning and Cybernetics, 14(3), 697-724. https://doi.org/10.1007/s13042-022-01658-9",
        "Wen, Y., Liang, Y., & Zhu, X. (2023). Sentiment analysis of hotel online reviews using the BERT model and ERNIE model: Data from China. PLOS ONE, 18(3), Article e0275382. https://doi.org/10.1371/journal.pone.0275382",
        "Zhang, H., Liu, R., & Egger, R. (2024). Unlocking uniqueness: Analyzing online reviews of Airbnb Experiences using BERT-based models. Journal of Travel Research, 63(7), 1688-1708. https://doi.org/10.1177/00472875231197381",
    ]
    blocks = []
    for ref in refs:
        if ref.split(". (")[0] not in existing:
            blocks.append({"type": "left", "text": ref})
    if blocks:
        add_blocks_before(doc, "Appendix", blocks)


def add_appendix_c(doc: Document) -> None:
    add_blocks_after(doc, "Appendix B: LLM Zero-Shot Prompt Template", [
        {"type": "heading", "level": 2, "text": "Appendix C: Current Round 5 Model, Database, and Demo Paths"},
        {"type": "p", "text": "Current demo command: `streamlit run app_upgrade.py`."},
        {"type": "p", "text": "Current SQLite database: `data/db/reviews.db`."},
        {"type": "p", "text": "Current model path: `models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42`."},
        {"type": "p", "text": "Latest software test report: `software_testing/ROUND5_DEMO_TEST_REPORT.md`."},
        {"type": "p", "text": "The latest software test report shows four passed tests and zero failed tests. The tests cover model artifacts, Round 5 database tables, prediction examples, and Streamlit launch."},
    ])


def format_references(doc: Document) -> None:
    in_refs = False
    for para in doc.paragraphs:
        text = para.text.strip()
        if text == "References":
            in_refs = True
            continue
        if text == "Appendix":
            in_refs = False
        if in_refs and text:
            para.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            para.paragraph_format.left_indent = Inches(0.5)
            para.paragraph_format.first_line_indent = Inches(-0.5)
            para.paragraph_format.line_spacing = 1.5
            para.paragraph_format.space_after = Pt(6)


def main() -> None:
    if not BACKUP.exists():
        shutil.copy2(TARGET, BACKUP)
    doc = Document(BACKUP)
    apply_style(doc)
    nums = get_latest_numbers()
    update_title(doc)
    replace_abstracts(doc)
    update_lists(doc)
    update_research_questions(doc)
    add_round5_intro(doc)
    replace_research_gap(doc)
    add_round5_methodology(doc)
    add_round5_results(doc, nums)
    update_chapter5(doc)
    append_references(doc)
    add_appendix_c(doc)
    update_front_matter(doc)
    format_references(doc)
    doc.save(TARGET)
    COPY_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(TARGET, COPY_OUT)
    print(TARGET)
    print(COPY_OUT)


if __name__ == "__main__":
    main()
