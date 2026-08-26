from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.table import Table
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DOCX = ROOT / "YANG_JIONG_P1.docx"
OUT_DOCX = ROOT / "thesis_drafts" / "YANG_JIONG_P1_FULL_UPDATED_ROUND5_EXPANDED1500_2026-05-13.docx"
ASSET_DIR = ROOT / "thesis_drafts" / "p1_full_updated_round5_assets"


def read_json(rel: str) -> dict:
    with (ROOT / rel).open("r", encoding="utf-8") as f:
        return json.load(f)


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
    raise ValueError(f"Heading/text not found: {text}")


def delete_between(doc: Document, start_text: str, end_text: str | None) -> None:
    children = body_children(doc)
    start = find_child_by_text(doc, start_text)
    if end_text is None:
        end = len(children) - 1
        # Preserve section properties at the very end.
        if children and children[-1].tag.endswith("}sectPr"):
            end = len(children) - 1
    else:
        end = find_child_by_text(doc, end_text)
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
    if style == "Normal" or style is None:
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p._p


def insert_table_after(anchor_el, doc: Document, headers: list[str], rows: list[list[str]], caption: str):
    anchor_el = insert_paragraph_after(anchor_el, doc, caption, style="Caption", bold=True)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        table.rows[0].cells[i].text = header
        for run in table.rows[0].cells[i].paragraphs[0].runs:
            run.bold = True
        shade_cell(table.rows[0].cells[i], "D9EAF7")
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    tbl_el = table._tbl
    tbl_el.getparent().remove(tbl_el)
    anchor_el.addnext(tbl_el)
    return tbl_el


def insert_picture_after(anchor_el, doc: Document, image_path: Path, caption: str, width: float = 6.1):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(image_path), width=Inches(width))
    pic_el = p._p
    pic_el.getparent().remove(pic_el)
    anchor_el.addnext(pic_el)
    anchor_el = pic_el
    anchor_el = insert_paragraph_after(anchor_el, doc, caption, style="Caption", bold=True)
    return anchor_el


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_blocks(doc: Document, start_text: str, blocks: list[dict]) -> None:
    anchor = body_children(doc)[find_child_by_text(doc, start_text)]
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
        elif kind == "picture":
            anchor = insert_picture_after(anchor, doc, block["path"], block["caption"], block.get("width", 6.1))
        elif kind == "page_break":
            new_p = Paragraph(OxmlElement("w:p"), doc._body)
            r = new_p.add_run()
            r.add_break(WD_BREAK.PAGE)
            p_el = new_p._p
            anchor.addnext(p_el)
            anchor = p_el
        else:
            raise ValueError(kind)


def set_all_normal_style(doc: Document) -> None:
    for style_name in ["Normal", "Heading 1", "Heading 2", "Heading 3", "Caption"]:
        style = doc.styles[style_name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    doc.styles["Normal"].font.size = Pt(12)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.5
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)


def add_page_break_before(paragraph: Paragraph) -> None:
    new_p = OxmlElement("w:p")
    r = OxmlElement("w:r")
    br = OxmlElement("w:br")
    br.set(qn("w:type"), "page")
    r.append(br)
    new_p.append(r)
    paragraph._p.addprevious(new_p)


def format_reference_section(doc: Document) -> None:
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


def make_assets(summary: dict) -> tuple[Path, Path]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    arch = ASSET_DIR / "architecture_round5.png"
    chart = ASSET_DIR / "round5_metrics.png"

    plt.figure(figsize=(10.5, 5.3), dpi=180)
    ax = plt.gca()
    ax.axis("off")
    boxes = [
        (0.04, 0.62, 0.16, 0.22, "Data\nGoogle Play\nTripadvisor\nGoogle Reviews\nRound 5 gold"),
        (0.25, 0.62, 0.16, 0.22, "Preprocessing\nclean text\ndeduplicate\nlanguage group\nsafe split"),
        (0.46, 0.62, 0.16, 0.22, "Tokenizer\nXLM-R tokenizer\nmax length 192\nmultilingual tokens"),
        (0.68, 0.73, 0.22, 0.16, "Baseline\nXLM-R-ML\nxlm-roberta-base\nsigmoid head"),
        (0.68, 0.48, 0.22, 0.18, "Proposed\nMY-TourXLM-R-ML\nTAPT encoder\nsigmoid multi-label head"),
        (0.25, 0.18, 0.27, 0.18, "SQLite database\ndata/db/reviews.db\nRound 5 tables\nmodel summaries"),
        (0.58, 0.18, 0.21, 0.18, "Evaluation\nmacro-F1\nmicro-F1\npaired bootstrap CI"),
        (0.83, 0.18, 0.13, 0.18, "Streamlit demo\napp_upgrade.py\nreview input\nmanager action"),
    ]
    for x, y, w, h, text in boxes:
        face = "#CCFBF1" if "Proposed" in text else "#E0F2FE"
        rect = plt.Rectangle((x, y), w, h, facecolor=face, edgecolor="#0F172A", linewidth=1.4)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9, color="#0F172A")
    for start, end in [
        ((0.20, 0.73), (0.25, 0.73)),
        ((0.41, 0.73), (0.46, 0.73)),
        ((0.62, 0.73), (0.68, 0.81)),
        ((0.62, 0.73), (0.68, 0.57)),
        ((0.79, 0.48), (0.66, 0.36)),
        ((0.52, 0.27), (0.58, 0.27)),
        ((0.79, 0.27), (0.83, 0.27)),
        ((0.33, 0.62), (0.38, 0.36)),
    ]:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.4, color="#334155"))
    ax.set_title("Current P1 system workflow", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(arch)
    plt.close()

    metrics = [
        ("macro-F1", "test_macro_f1_mean"),
        ("micro-F1", "test_micro_f1_mean"),
        ("samples-F1", "test_samples_f1_mean"),
        ("subset acc.", "test_subset_accuracy_mean"),
    ]
    x = range(len(metrics))
    width = 0.36
    xlmr = [summary["xlmr_ml"][k] for _, k in metrics]
    my = [summary["my_tourxlm_r_ml"][k] for _, k in metrics]
    plt.figure(figsize=(8.4, 4.6), dpi=180)
    plt.bar([i - width / 2 for i in x], xlmr, width=width, label="XLM-R-ML", color="#94A3B8")
    plt.bar([i + width / 2 for i in x], my, width=width, label="MY-TourXLM-R-ML", color="#0F766E")
    plt.ylim(0.25, 0.75)
    plt.xticks(list(x), [m[0] for m in metrics])
    plt.ylabel("score")
    plt.title("Round 5 expanded-1500 multi-label test scores")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(chart)
    plt.close()
    return arch, chart


def chapter1_blocks() -> list[dict]:
    return [
        {"type": "heading", "level": 2, "text": "1.1 Research Background"},
        {"type": "p", "text": "Tourism managers need fast and clear feedback. Online reviews give this feedback because travellers describe hotels, restaurants, attractions, booking apps, transport, and staff service after their trips. Star ratings give a quick signal, but they do not explain the service problem. A manager still needs to know whether the problem is food, service, cleanliness, value, facility condition, location access, or another issue."},
        {"type": "p", "text": "Malaysia is a useful setting for this problem. Tourism Malaysia reported 37,961,485 visitor arrivals and RM106.8 billion in tourism receipts in 2024 (Tourism Malaysia, 2024). This large tourism market creates many public reviews. In the dataset collected for this study, the reviews include English, Chinese, Malay, mixed-language, and unknown-language text. This language mix comes from this study's own dataset, not from a general claim about all Malaysian tourism reviews."},
        {"type": "p", "text": "Natural language processing can help managers read this feedback at scale. Sentiment analysis can show whether a review is positive, neutral, or negative. Complaint topic identification can show which service area is discussed. Recent multilingual transformer models support cross-language text modelling (Conneau et al., 2020; Xu et al., 2022). Task-adaptive pretraining can also adapt a model to a target domain (Gururangan et al., 2020)."},
        {"type": "heading", "level": 2, "text": "1.2 Research Motivation"},
        {"type": "p", "text": "The first motivation is practical. Tourism managers cannot read thousands of reviews by hand. They need a tool that turns review text into structured signals. A useful tool should show sentiment, complaint topics, and suggested management actions."},
        {"type": "p", "text": "The second motivation is methodological. The early single-label complaint task was useful, but it was too strict for many reviews. A review can complain about food and service in the same sentence. If the gold label allows only one topic, a reasonable second topic is counted as wrong. The Round 5 stage therefore extends the task into multi-label complaint topic identification."},
        {"type": "p", "text": "The third motivation is software-oriented. The thesis is not only a model comparison. It also builds a Streamlit prototype, stores outputs in SQLite, and tests whether the current model can run in a user-facing workflow. This makes the project closer to an applied artificial intelligence and software engineering thesis."},
        {"type": "heading", "level": 2, "text": "1.3 Problem Statement"},
        {"type": "p", "text": "Four linked problems motivate this study. First, the project dataset is multilingual and sometimes mixed-language. Second, sentiment alone is too broad for operational action. Third, many complaint reviews contain more than one valid topic. Fourth, model claims need statistical validation, because small gains from one random seed can be unstable."},
        {"type": "p", "text": "These problems mean that a simple accuracy score is not enough. The study needs macro-F1, micro-F1, multi-label metrics, audit-set checking, and paired bootstrap confidence intervals. It also needs a prototype that can show how the model output may be used by a manager."},
        {"type": "heading", "level": 2, "text": "1.4 Research Questions"},
        {"type": "p", "text": "This study addresses five research questions."},
        {"type": "bullet", "text": "RQ1. How do classical models and multilingual transformers compare on three-class sentiment classification for Malaysian tourism reviews?"},
        {"type": "bullet", "text": "RQ2. Can a domain-adapted XLM-R encoder improve complaint topic classification when compared with a vanilla XLM-R baseline?"},
        {"type": "bullet", "text": "RQ3. Does a multi-label complaint topic formulation better match the real structure of tourism complaint reviews?"},
        {"type": "bullet", "text": "RQ4. Does MY-TourXLM-R-ML significantly improve over XLM-R-ML under five-seed and paired-bootstrap evaluation?"},
        {"type": "bullet", "text": "RQ5. Can the final models be integrated into a SQLite-backed Streamlit prototype with basic software tests?"},
        {"type": "heading", "level": 2, "text": "1.5 Research Objectives"},
        {"type": "bullet", "text": "RO1. To build and evaluate a multilingual sentiment benchmark from 21,532 Malaysian tourism reviews."},
        {"type": "bullet", "text": "RO2. To construct verified complaint topic gold data and extend it from a single-label setting to a multi-label setting."},
        {"type": "bullet", "text": "RO3. To propose MY-TourXLM-R and MY-TourXLM-R-ML as domain-adapted multilingual encoders for Malaysian tourism reviews."},
        {"type": "bullet", "text": "RO4. To evaluate the models with macro-F1, micro-F1, samples-F1, subset accuracy, Hamming loss, and paired bootstrap confidence intervals."},
        {"type": "bullet", "text": "RO5. To connect the outputs to a SQLite-backed Streamlit prototype and test the main software functions."},
        {"type": "heading", "level": 2, "text": "1.6 Scope of Study"},
        {"type": "p", "text": "The study uses public review text from Google Play, Tripadvisor, and Google Reviews. The sentiment task uses 21,532 reviews. The complaint task uses a verified Round 4 pool and a newer Round 5 multi-label extension. The current Round 5 expanded-1500 gold set contains 1,500 final multi-label rows. The current supervised training set contains 2,040 rows, with separate validation, test, and natural audit sets."},
        {"type": "p", "text": "The implementation scope includes data cleaning, model training, evaluation, a SQLite database, and a Streamlit prototype. The study does not claim a new transformer architecture. It claims a domain-adapted multilingual encoder, a more suitable multi-label task design, and a tested applied prototype."},
        {"type": "heading", "level": 2, "text": "1.7 Significance of Study"},
        {"type": "p", "text": "This study makes three practical contributions. First, it gives a multilingual tourism review benchmark for Malaysia. Second, it shows why multi-label modelling is more suitable than a forced single-label complaint task. Third, it connects the model to a working prototype, so the research does not stop at a metric table."},
        {"type": "p", "text": "This study also makes a methodological contribution. It shows a clear research path: a single-label model found the initial problem, error analysis exposed the multi-label nature of the data, and Round 5 multi-label training produced a statistically secure improvement over the direct XLM-R-ML baseline."},
    ]


def research_gap_blocks() -> list[dict]:
    return [
        {"type": "p", "text": "The literature reviewed in this chapter shows progress in tourism review mining, multilingual sentiment analysis, transformer modelling, complaint identification, and statistical validation. Five gaps remain."},
        {"type": "p", "text": "First, Malaysian multilingual tourism review data remains under-studied. Many tourism review studies use English-only or translated text. In the dataset collected for this study, English, Chinese, Malay, mixed-language, and unknown-language reviews appear in one workflow."},
        {"type": "p", "text": "Second, evaluation depth remains uneven. Many studies report accuracy or one F1 score. They do not always report neutral-class weakness, language-specific behaviour, audit-set robustness, or confidence intervals."},
        {"type": "p", "text": "Third, complaint understanding often stops at sentiment or unsupervised topics. A negative sentiment label does not tell a manager what service area needs action. A verified complaint-topic benchmark is needed."},
        {"type": "p", "text": "Fourth, single-label complaint modelling is too narrow for many real reviews. A review can contain service, cleanliness, and value complaints together. The literature on multi-label classification supports a setting where more than one label can be true (Han et al., 2023)."},
        {"type": "p", "text": "Fifth, applied reproducibility remains limited. Many studies report model scores, but fewer studies connect data preparation, model prediction, statistical validation, database storage, and a user-facing prototype."},
        {"type": "p", "text": "This study addresses these gaps through a multilingual sentiment benchmark, a verified complaint-topic benchmark, MY-TourXLM-R, the Round 5 MY-TourXLM-R-ML multi-label model, paired-bootstrap evaluation, a SQLite database, and a tested Streamlit prototype."},
    ]


def chapter3_blocks(summary: dict, arch: Path) -> list[dict]:
    return [
        {"type": "heading", "level": 2, "text": "3.1 Research Design"},
        {"type": "p", "text": "This study follows a staged NLP design. The first stage builds a sentiment benchmark. The second stage builds a single-label complaint topic benchmark. The third stage uses the single-label error analysis to motivate a Round 5 multi-label extension. The fourth stage integrates the final model into a Streamlit prototype backed by SQLite."},
        {"type": "p", "text": "This design keeps the thesis honest. The study does not pretend that the first single-label model solved the whole problem. It uses the first result to identify the real limitation, then updates the task definition and model output layer."},
        {"type": "heading", "level": 2, "text": "3.2 Data Collection and Sources"},
        {"type": "heading", "level": 3, "text": "3.2.1 Sentiment Corpus (21,532 reviews)"},
        {"type": "p", "text": "The sentiment corpus comes from three public platforms. Google Play contributes 16,327 reviews about mobile booking apps and travel services. Tripadvisor contributes 4,994 reviews about hotels, restaurants, and attractions. Google Reviews contributes 211 location-based reviews."},
        {"type": "p", "text": "The full warehouse contains 21,532 reviews. The language distribution is English 16,769, Chinese 2,430, Malay 1,305, mixed-language 936, and unknown 92. The labelled sentiment dataset is split into 14,798 train, 3,171 validation, and 3,172 test samples. The training set is imbalanced, so macro-F1 is used as the main sentiment metric."},
        {"type": "heading", "level": 3, "text": "3.2.2 Complaint Topic Data"},
        {"type": "p", "text": "The complaint-topic data started from a Round 4 verified pool of 4,787 rows. The early supervised complaint experiments used a 2,886-row negative-leaning subset. It was split into 1,577 train, 523 validation, 528 test, and 258 natural audit rows."},
        {"type": "p", "text": "The later Round 5 stage extends the data into a multi-label setting. The Round 5 final gold set contains 1,500 adjudicated multi-label rows. The expanded training set contains 2,040 rows. The validation, test, and audit splits remain 523, 528, and 258 rows. This keeps the main comparison tied to the existing benchmark while improving the label design."},
        {"type": "table", "caption": "Table 3.1. Current complaint-topic data assets.", "headers": ["Asset", "Rows", "Purpose"], "rows": [
            ["Round 4 verified pool", "4,787", "Original verified complaint-topic pool."],
            ["Round 4 modelling subset", "2,886", "Early single-label training and evaluation subset."],
            ["Round 5 final multi-label gold", "1,500", "Final adjudicated multi-label gold rows."],
            ["Round 5 expanded train", "2,040", "Training rows for current multi-label model."],
            ["Validation / test / audit", "523 / 528 / 258", "Model selection, final test, and natural-distribution check."],
        ]},
        {"type": "heading", "level": 2, "text": "3.3 Data Preprocessing"},
        {"type": "p", "text": "The preprocessing pipeline removes empty text, duplicate rows, broken markup, malformed symbols, and non-review noise. It keeps meaningful English, Chinese, Malay, and mixed-language content. It also normalises source fields so that data from Google Play, Tripadvisor, and Google Reviews can be stored in one schema."},
        {"type": "p", "text": "For the sentiment task, star ratings are mapped into positive, neutral, and negative labels. For the complaint task, the seven topic labels are food, service, facility_condition, cleanliness, value, location_access, and other. In the Round 5 multi-label task, each row becomes a seven-value binary vector. A value of 1 means the topic is present. A value of 0 means the topic is absent."},
        {"type": "heading", "level": 2, "text": "3.4 Sentiment Classification Models"},
        {"type": "p", "text": "The sentiment task compares TF-IDF + MultinomialNB, TF-IDF + LinearSVC, XLM-R, and mBERT. All models use the same train, validation, and test split. Macro-F1 is the main metric because the neutral class is small."},
        {"type": "p", "text": "The sentiment task is not the final model contribution, but it remains part of the prototype. The best sentiment model is plain mBERT. Its output is used in the dashboard as the sentiment layer."},
        {"type": "heading", "level": 2, "text": "3.5 Complaint Topic Classification Models"},
        {"type": "p", "text": "The early complaint experiments compare TF-IDF + Logistic Regression, mBERT, XLM-R, MY-TourXLM-R, focal-loss XLM-R, Domain-Gated XLM-R, DAG-XLM-R v2-lite, hard voting, and LLM zero-shot baselines. These experiments show that MY-TourXLM-R has a positive but not statistically secure single-label gain over XLM-R."},
        {"type": "p", "text": "The current main model is MY-TourXLM-R-ML. It keeps the MY-TourXLM-R encoder and replaces the single-label softmax head with a sigmoid multi-label head. The direct baseline is XLM-R-ML, which uses xlm-roberta-base with the same sigmoid multi-label head. This comparison isolates the value of the domain-adapted encoder."},
        {"type": "table", "caption": "Table 3.2. Current model design.", "headers": ["Model", "Role", "Design"], "rows": [
            ["mBERT", "Sentiment model", "bert-base-multilingual-cased with a three-class classifier."],
            ["XLM-R-ML", "Main complaint baseline", "xlm-roberta-base with a sigmoid seven-label head."],
            ["MY-TourXLM-R", "Domain-adapted encoder", "xlm-roberta-base after 30,000 MLM pretraining steps."],
            ["MY-TourXLM-R-ML", "Proposed current model", "MY-TourXLM-R encoder with a sigmoid multi-label head."],
        ]},
        {"type": "picture", "path": arch, "caption": "Figure 3.1. Current system workflow.", "width": 6.2},
        {"type": "heading", "level": 2, "text": "3.6 MY-TourXLM-R and MY-TourXLM-R-ML"},
        {"type": "p", "text": "MY-TourXLM-R is initialised from xlm-roberta-base. It continues masked language model pretraining for 30,000 steps on a 150,000-sentence language-balanced Malaysian tourism corpus. The corpus contains 50,000 English, 50,000 Chinese, and 50,000 Malay sentences. Evaluation leakage is filtered by hash matching against validation, test, and audit splits."},
        {"type": "p", "text": "MY-TourXLM-R-ML uses this encoder for multi-label complaint topic identification. It predicts seven probabilities, one for each topic. Per-label thresholds are selected on validation data and then frozen for test evaluation. This design fits reviews that mention more than one complaint."},
        {"type": "heading", "level": 2, "text": "3.7 Inter-Annotator Agreement and Round 5 Adjudication"},
        {"type": "p", "text": "The Round 4 IAA study uses a 200-row sample and a second independent annotator. The official round-2 Cohen's kappa for seven-class complaint topic labelling is 0.4809. This is moderate agreement. It shows that the topic task is subjective and that a perfect model score is not realistic."},
        {"type": "p", "text": "The Round 5 extension responds to this issue. It adds multi-label adjudication. Multiple annotators review candidate rows and mark optional secondary and third topics. The final Round 5 expanded gold set contains 1,500 multi-label rows."},
        {"type": "heading", "level": 2, "text": "3.8 Statistical Validation"},
        {"type": "p", "text": "The neural complaint models use five seeds: 13, 42, 77, 123, and 3407. The current Round 5 setting uses max length 192, batch size 16, gradient accumulation 2, learning rate 2e-5, weight decay 0.01, warmup ratio 0.08, dropout 0.2, and early stopping on validation macro-F1."},
        {"type": "p", "text": "The main comparison uses paired bootstrap confidence intervals with 1000 resamples. A result is treated as statistically secure only when the 95% confidence interval does not cross zero."},
        {"type": "heading", "level": 2, "text": "3.9 Error Analysis Protocol"},
        {"type": "p", "text": "The single-label error analysis samples 50 errors from MY-TourXLM-R. Each error is assigned one category: ambiguous boundary, true multi-label, language-specific expression, likely annotation error, model bias, or other. The largest group is true multi-label content. This is the main reason the thesis moves to the Round 5 multi-label model."},
        {"type": "heading", "level": 2, "text": "3.10 Software Prototype and Database"},
        {"type": "p", "text": "The current prototype is `app_upgrade.py`. It runs with `streamlit run app_upgrade.py`. The persistent store is the SQLite database `data/db/reviews.db`. The database stores processed reviews, model predictions, Round 5 gold tables, model summaries, and demo support tables."},
        {"type": "p", "text": "The current demo model is stored at `models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42`. The checkpoint includes `model_state.pt`, tokenizer files, metrics, test predictions, audit predictions, and a model manifest."},
        {"type": "heading", "level": 2, "text": "3.11 Evaluation Strategy"},
        {"type": "p", "text": "Sentiment classification is evaluated with accuracy, macro-F1, weighted-F1, and per-class F1. Complaint topic classification is evaluated with macro-F1, micro-F1, samples-F1, subset accuracy, Hamming loss, audit-set performance, seed wins, and paired bootstrap confidence intervals. The prototype is evaluated with software tests that check model files, database tables, prediction examples, and Streamlit launch."},
    ]


def chapter4_blocks(summary: dict, boot_test: dict, boot_audit: dict, chart: Path) -> list[dict]:
    return [
        {"type": "heading", "level": 2, "text": "4.1 Sentiment Classification Results"},
        {"type": "table", "caption": "Table 4.1. Sentiment classification results.", "headers": ["Model", "Test accuracy", "Test macro-F1", "Neutral F1"], "rows": [
            ["TF-IDF + MultinomialNB", "0.8984", "0.5701", "0.0000"],
            ["TF-IDF + LinearSVC", "0.9101", "0.6384", "0.1449"],
            ["XLM-R", "0.9228", "0.7264", "0.2988"],
            ["mBERT", "0.9231", "0.7668", "0.4271"],
        ]},
        {"type": "p", "text": "Plain mBERT is the strongest sentiment model. It is therefore used as the sentiment layer in the current prototype. The neutral class remains the hardest class, which confirms that overall accuracy alone is not enough."},
        {"type": "heading", "level": 2, "text": "4.2 Round 4 Single-label Complaint Results"},
        {"type": "table", "caption": "Table 4.2. Round 4 single-label complaint-topic summary.", "headers": ["Model", "Test macro-F1", "Audit macro-F1", "Interpretation"], "rows": [
            ["XLM-R baseline", "0.6430", "0.6418", "Main single-label baseline."],
            ["MY-TourXLM-R", "0.6549", "0.6429", "Positive trend, but CI crossed zero."],
            ["Hard voting ensemble", "0.6715", "-", "Best test-only ensemble, not final model."],
        ]},
        {"type": "p", "text": "The Round 4 single-label result was useful, but it was not strong enough for the final thesis claim. MY-TourXLM-R improved over XLM-R by 0.0119 macro-F1, but the confidence interval crossed zero. The error analysis then showed that many counted errors were actually multi-label cases."},
        {"type": "heading", "level": 2, "text": "4.3 Round 5 Multi-label Complaint Results"},
        {"type": "table", "caption": "Table 4.3. Round 5 expanded-1500 multi-label results.", "headers": ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Main comparison"], "rows": [
            ["Test macro-F1", f"{summary['xlmr_ml']['test_macro_f1_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['test_macro_f1_mean']:.4f}", "+0.0152 bootstrap mean delta."],
            ["Test micro-F1", f"{summary['xlmr_ml']['test_micro_f1_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['test_micro_f1_mean']:.4f}", "+0.0211 bootstrap mean delta."],
            ["Test samples-F1", f"{summary['xlmr_ml']['test_samples_f1_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['test_samples_f1_mean']:.4f}", "+0.0190 bootstrap mean delta."],
            ["Test subset accuracy", f"{summary['xlmr_ml']['test_subset_accuracy_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['test_subset_accuracy_mean']:.4f}", "+0.0704 bootstrap mean delta."],
            ["Test Hamming loss", f"{summary['xlmr_ml']['test_hamming_loss_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['test_hamming_loss_mean']:.4f}", "-0.0169; lower is better."],
            ["Audit macro-F1", f"{summary['xlmr_ml']['audit_macro_f1_mean']:.4f}", f"{summary['my_tourxlm_r_ml']['audit_macro_f1_mean']:.4f}", "Audit gain is not statistically secure."],
        ]},
        {"type": "p", "text": f"The latest main result is the Round 5 expanded-1500 multi-label experiment. MY-TourXLM-R-ML reaches {summary['my_tourxlm_r_ml']['test_macro_f1_mean']:.4f} test macro-F1. XLM-R-ML reaches {summary['xlmr_ml']['test_macro_f1_mean']:.4f}. The paired bootstrap mean macro-F1 gain is {boot_test['bootstrap']['macro_f1']['mean_delta']:.4f}, with 95% CI [{boot_test['bootstrap']['macro_f1']['ci_low']:.4f}, {boot_test['bootstrap']['macro_f1']['ci_high']:.4f}]. All five seeds favour MY-TourXLM-R-ML."},
        {"type": "p", "text": f"The audit result is more conservative. MY-TourXLM-R-ML has audit macro-F1 {summary['my_tourxlm_r_ml']['audit_macro_f1_mean']:.4f}. The audit delta is {boot_audit['bootstrap']['macro_f1']['mean_delta']:.4f}, with 95% CI [{boot_audit['bootstrap']['macro_f1']['ci_low']:.4f}, {boot_audit['bootstrap']['macro_f1']['ci_high']:.4f}]. This means the model improves the controlled test split and remains comparable on the natural audit split."},
        {"type": "picture", "path": chart, "caption": "Figure 4.1. Round 5 expanded-1500 multi-label test scores.", "width": 5.8},
        {"type": "heading", "level": 2, "text": "4.4 LLM Zero-shot Baselines"},
        {"type": "p", "text": "Earlier fixed-prompt LLM zero-shot experiments are kept as supporting evidence. MY-TourXLM-R outperformed gpt-5.4-mini and gpt-5.5 under the fixed prompt and test setting. However, those results used a third-party OpenAI-compatible gateway. They should not be treated as the main reproducible benchmark."},
        {"type": "heading", "level": 2, "text": "4.5 Inter-Annotator Agreement and Error Analysis"},
        {"type": "table", "caption": "Table 4.4. IAA and single-label error analysis summary.", "headers": ["Item", "Result", "Meaning"], "rows": [
            ["Topic IAA", "Cohen's kappa = 0.4809", "Moderate agreement."],
            ["Sentiment IAA", "Raw agreement = 89.5%", "Kappa undefined because gold sentiment was constant negative."],
            ["True multi-label errors", "23 / 50", "Largest single-label error source."],
            ["Likely gold-label noise", "21 / 50", "Shows need for adjudication."],
            ["Model bias category", "0 / 50", "No clear model-bias pattern in the sampled errors."],
        ]},
        {"type": "p", "text": "The IAA and error analysis explain why the single-label score looked limited. The problem was not only the model. The task design and gold labels also limited the measured score. This is why the Round 5 stage uses multi-label adjudication."},
        {"type": "heading", "level": 2, "text": "4.6 Software Prototype, Database, and Testing"},
        {"type": "table", "caption": "Table 4.5. Current software and database checks.", "headers": ["Check", "Status", "Details"], "rows": [
            ["Model artifact", "PASS", "model_state.pt exists; size 1060.75 MB."],
            ["Database tables", "PASS", "Round 5 gold, train, test, audit, and summary tables exist."],
            ["Prediction examples", "PASS", "English, Chinese, and Malay-English examples return expected topics."],
            ["Streamlit launch", "PASS", "HTTP 200 in smoke testing."],
        ]},
        {"type": "p", "text": "The current database is `data/db/reviews.db`. It contains 58 tables. Key Round 5 tables include thesis_round5_expanded1500_train with 2,040 rows, thesis_round5_expanded1500_test with 528 rows, thesis_round5_expanded1500_audit with 258 rows, thesis_round5_expansion_final_gold_1000 with 1,000 rows, and thesis_round5_final_gold_500 with 500 rows."},
        {"type": "p", "text": "The current demo is `app_upgrade.py`. It uses the checkpoint in `models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42`. The demo accepts review text, predicts one or more complaint topics, and returns a management response. This connects the machine-learning result to the software engineering part of the thesis."},
        {"type": "heading", "level": 2, "text": "4.7 Discussion"},
        {"type": "p", "text": "The main result has changed from the earlier P1 version. The old single-label model was only a stable positive trend. The current Round 5 multi-label model gives a statistically secure test-set improvement over the direct XLM-R-ML baseline. This is the strongest model claim in the thesis so far."},
        {"type": "p", "text": "The result should still be stated carefully. The test split shows a secure gain. The audit split shows comparable performance, but the audit gain is not secure. The correct claim is: MY-TourXLM-R-ML significantly improves over XLM-R-ML on the controlled Round 5 test split, while audit performance remains comparable."},
        {"type": "heading", "level": 3, "text": "4.7.1 Limitations"},
        {"type": "bullet", "text": "The Round 5 gold set is stronger than Round 4, but subgroup sample sizes are still limited."},
        {"type": "bullet", "text": "The audit set is smaller than the test split, so audit confidence intervals remain wide."},
        {"type": "bullet", "text": "The prototype is a research prototype, not a production deployment."},
        {"type": "bullet", "text": "Any public release of raw review text must follow platform terms and university guidance."},
        {"type": "bullet", "text": "The old LLM zero-shot comparison used a third-party gateway, so it should be described as supporting evidence only."},
        {"type": "heading", "level": 2, "text": "4.8 Expected Contributions"},
        {"type": "bullet", "text": "A multilingual Malaysian tourism review sentiment corpus with 21,532 reviews."},
        {"type": "bullet", "text": "A verified complaint-topic benchmark that moves from Round 4 single-label labels to Round 5 multi-label gold data."},
        {"type": "bullet", "text": "MY-TourXLM-R, a domain-adapted multilingual encoder for Malaysian tourism reviews."},
        {"type": "bullet", "text": "MY-TourXLM-R-ML, a multi-label complaint topic model that significantly improves over XLM-R-ML on the Round 5 test split."},
        {"type": "bullet", "text": "A SQLite-backed Streamlit prototype with tested model and database integration."},
    ]


def chapter5_blocks() -> list[dict]:
    return [
        {"type": "p", "text": "The project now has a complete P1 research base. The data warehouse, sentiment benchmark, Round 4 single-label complaint benchmark, Round 5 multi-label extension, current model, database, and Streamlit prototype are in place."},
        {"type": "table", "caption": "Table 5.1. Remaining work schedule.", "headers": ["Phase", "Activity", "Purpose", "Status"], "rows": [
            ["1", "Supervisor review", "Confirm Round 5 framing and thesis direction.", "Next"],
            ["2", "Writing cleanup", "Turn P1 into final thesis chapters with consistent claims.", "Next"],
            ["3", "Model freeze", "Freeze MY-TourXLM-R-ML expanded-1500 as current final model unless supervisor requests more validation.", "Planned"],
            ["4", "User feedback", "Ask several target users to test dashboard clarity and usefulness.", "Planned"],
            ["5", "Release check", "Check whether the codebook, model checkpoint, and derived data can be released.", "Planned"],
        ]},
        {"type": "p", "text": "The first supervisor question is whether the final thesis should now use MY-TourXLM-R-ML as the main model. The technical recommendation is yes. It is the first version where the proposed model has a statistically secure test-set gain over its direct baseline."},
        {"type": "p", "text": "The second supervisor question is whether more data should be added. More data may help, but it should be added in a controlled way. The most useful extra data would be more adjudicated multi-label complaint rows, not unverified raw reviews."},
        {"type": "p", "text": "The third supervisor question is how to position the journal paper. The safest positioning is an applied multilingual NLP and software prototype paper. The paper should not claim a new transformer architecture. It should claim a domain-adapted multilingual encoder, a better multi-label task design, statistical validation, and a working prototype."},
    ]


def references_blocks() -> list[dict]:
    refs = [
        "Artstein, R., & Poesio, M. (2008). Inter-coder agreement for computational linguistics. Computational Linguistics, 34(4), 555-596. https://doi.org/10.1162/coli.07-034-R2",
        "Berg-Kirkpatrick, T., Burkett, D., & Klein, D. (2012). An empirical investigation of statistical significance in NLP. Proceedings of EMNLP-CoNLL 2012, 995-1005. https://aclanthology.org/D12-1091",
        "Bi, J. W., Liu, Y., Fan, Z. P., & Zhang, J. (2019). Wisdom of crowds: Conducting importance-performance analysis through online reviews. Tourism Management, 70, 460-478. https://doi.org/10.1016/j.tourman.2018.09.010",
        "Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., Agarwal, S., Herbert-Voss, A., Krueger, G., Henighan, T., Child, R., Ramesh, A., Ziegler, D. M., Wu, J., Winter, C., ... Amodei, D. (2020). Language models are few-shot learners. Advances in Neural Information Processing Systems, 33, 1877-1901.",
        "Bucher, M. J. J., & Martini, M. (2024). Fine-tuned 'small' LLMs (still) significantly outperform zero-shot generative AI models in text classification. arXiv. https://doi.org/10.48550/arXiv.2406.08660",
        "Cohen, J. (1960). A coefficient of agreement for nominal scales. Educational and Psychological Measurement, 20(1), 37-46. https://doi.org/10.1177/001316446002000104",
        "Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzman, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, 8440-8451. https://doi.org/10.18653/v1/2020.acl-main.747",
        "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. Proceedings of NAACL-HLT 2019, 4171-4186. https://doi.org/10.18653/v1/N19-1423",
        "Dodge, J., Gururangan, S., Card, D., Schwartz, R., & Smith, N. A. (2019). Show your work: Improved reporting of experimental results. Proceedings of EMNLP-IJCNLP 2019, 2185-2194. https://doi.org/10.18653/v1/D19-1224",
        "Egger, R., & Yu, J. (2022). A topic modeling comparison between LDA, NMF, Top2Vec, and BERTopic to demystify Twitter posts. Frontiers in Sociology, 7, Article 886498. https://doi.org/10.3389/fsoc.2022.886498",
        "Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. arXiv. https://doi.org/10.48550/arXiv.2203.05794",
        "Gururangan, S., Marasovic, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). Don't stop pretraining: Adapt language models to domains and tasks. Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, 8342-8360. https://doi.org/10.18653/v1/2020.acl-main.740",
        "Han, Y., Chen, J., Wang, Z., & Liu, H. (2023). A survey of multi-label classification based on supervised and semi-supervised learning. International Journal of Machine Learning and Cybernetics, 14, 697-724. https://doi.org/10.1007/s13042-022-01658-9",
        "Hashmi, E., Yildirim-Yayilgan, S., & Shaikh, S. (2024). Augmenting sentiment prediction capabilities for code-mixed tweets with multilingual transformers. Social Network Analysis and Mining, 14, Article 86. https://doi.org/10.1007/s13278-024-01245-6",
        "Hovy, E., & Lavid, J. (2010). Towards a 'science' of corpus annotation: A new methodological challenge for corpus linguistics. International Journal of Translation, 22(1), 13-36.",
        "Hua, Y. C., Denny, P., Wicker, J., & Taskova, K. (2024). A systematic review of aspect-based sentiment analysis: Domains, methods, and trends. Artificial Intelligence Review, 57, Article 296. https://doi.org/10.1007/s10462-024-10906-z",
        "Islam, M. S., Kabir, M. N., Ab Ghani, N., Zamli, K. Z., Zulkifli, N. S. A., & Rahman, M. M. (2024). Challenges and future in deep learning for sentiment analysis: A comprehensive review and a proposed novel hybrid approach. Artificial Intelligence Review, 57, Article 62. https://doi.org/10.1007/s10462-023-10651-9",
        "Jin, M., & Aletras, N. (2020). Complaint identification in social media with transformer networks. Proceedings of the 28th International Conference on Computational Linguistics, 1765-1771. https://doi.org/10.18653/v1/2020.coling-main.157",
        "Jin, M., & Aletras, N. (2021). Modeling the severity of complaints in social media. Proceedings of NAACL-HLT 2021, 2264-2274. https://doi.org/10.18653/v1/2021.naacl-main.180",
        "Koehn, P. (2004). Statistical significance tests for machine translation evaluation. Proceedings of the 2004 Conference on Empirical Methods in Natural Language Processing, 388-395. https://aclanthology.org/W04-3250",
        "Khan, L., Qazi, A., Chang, H.-T., Alhajlah, M., & Mahmood, A. (2025). Empowering Urdu sentiment analysis: An attention-based stacked CNN-Bi-LSTM DNN with multilingual BERT. Complex & Intelligent Systems, 11, Article 10. https://doi.org/10.1007/s40747-024-01631-9",
        "Krippendorff, K. (2019). Content analysis: An introduction to its methodology (4th ed.). SAGE Publications.",
        "Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. Biometrics, 33(1), 159-174. https://doi.org/10.2307/2529310",
        "Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollar, P. (2017). Focal loss for dense object detection. Proceedings of the IEEE International Conference on Computer Vision, 2980-2988. https://doi.org/10.1109/ICCV.2017.324",
        "Miah, M. S. U., Kabir, M. M., Sarwar, T. B., Safran, M., Alfarhood, S., & Mridha, M. F. (2024). A multimodal approach to cross-lingual sentiment analysis with ensemble of transformer and LLM. Scientific Reports, 14, Article 9603. https://doi.org/10.1038/s41598-024-60210-7",
        "Nawawi, I., Ilmawan, K. F., Maarif, M. R., & Syafrudin, M. (2024). Exploring tourist experience through online reviews using aspect-based sentiment analysis with zero-shot learning for hospitality service enhancement. Information, 15(8), Article 499. https://doi.org/10.3390/info15080499",
        "OpenAI. (2026). OpenAI API model documentation. https://platform.openai.com/docs/models",
        "Preotiuc-Pietro, D., Gaman, M., & Aletras, N. (2019). Automatically identifying complaints in social media. Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, 5008-5019. https://doi.org/10.18653/v1/P19-1495",
        "Smith, N. A. (2019). Contextual word representations: A contextual introduction. arXiv. https://doi.org/10.48550/arXiv.1902.06006",
        "Tourism Malaysia. (2024). Malaysia tourism key performance indicators 2024. Malaysia Tourism Data Portal. https://data.tourism.gov.my/frontend/pdf/2024/publications/kpi/kpi_2024.pdf",
        "Wen, Y., Liang, Y., & Zhu, X. (2023). Sentiment analysis of hotel online reviews using the BERT model and ERNIE model: Data from China. PLOS ONE, 18(3), Article e0275382. https://doi.org/10.1371/journal.pone.0275382",
        "Xu, Y., Cao, H., Du, W., & Wang, W. (2022). A survey of cross-lingual sentiment analysis: Methodologies, models and evaluations. Data Science and Engineering, 7, 279-299. https://doi.org/10.1007/s41019-022-00187-3",
        "Zhang, H., Liu, R., & Egger, R. (2024). Unlocking uniqueness: Analyzing online reviews of Airbnb Experiences using BERT-based models. Journal of Travel Research, 63(7), 1688-1708. https://doi.org/10.1177/00472875231197381",
    ]
    return [{"type": "left", "text": ref} for ref in refs]


def appendix_blocks() -> list[dict]:
    return [
        {"type": "heading", "level": 2, "text": "Appendix A: Complaint Topic Codebook"},
        {"type": "p", "text": "The complaint topic labels are food, service, facility_condition, cleanliness, value, location_access, and other. In the Round 5 multi-label setting, one review may receive more than one of these labels."},
        {"type": "table", "caption": "Appendix Table A1. Complaint topic labels.", "headers": ["Label", "Meaning"], "rows": [
            ["food", "Food quality, taste, freshness, menu, drinks, or dishes."],
            ["service", "Staff attitude, waiting time, communication, and complaint handling."],
            ["facility_condition", "Physical state of rooms, buildings, equipment, decor, or smell."],
            ["cleanliness", "Hygiene, dirt, stains, pests, or mould."],
            ["value", "Price, value for money, hidden fees, or expensive service."],
            ["location_access", "Location, parking, transport, hard-to-find places, or access problems."],
            ["other", "Booking issues, policy issues, photos, COVID rules, or other cases."],
        ]},
        {"type": "heading", "level": 2, "text": "Appendix B: Current Prototype Paths"},
        {"type": "p", "text": "Demo command: streamlit run app_upgrade.py."},
        {"type": "p", "text": "Database: data/db/reviews.db."},
        {"type": "p", "text": "Current model: models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42."},
        {"type": "p", "text": "Main test report: software_testing/ROUND5_DEMO_TEST_REPORT.md."},
    ]


def build() -> None:
    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SOURCE_DOCX, OUT_DOCX)
    doc = Document(str(OUT_DOCX))
    set_all_normal_style(doc)

    summary = read_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/aggregate_summary.json")
    boot_test = read_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/bootstrap_my_vs_xlmr_test.json")
    boot_audit = read_json("results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/bootstrap_my_vs_xlmr_natural_audit.json")
    arch, chart = make_assets(summary)

    # Update title-like paragraphs.
    for para in doc.paragraphs:
        if para.text.strip() == "Multilingual Sentiment Analysis and Complaint Topic Identification in Malaysian Tourism Reviews":
            para.text = "Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews"
        if para.text.strip().startswith("Title of Project Paper: Multilingual Sentiment Analysis"):
            para.text = "Title of Project Paper: Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews"

    abstract = [
        {"type": "p", "text": "Online tourism reviews are useful service signals for Malaysia. In 2024, Malaysia recorded 37,961,485 visitor arrivals and RM106.8 billion in tourism receipts (Tourism Malaysia, 2024). Review collections are large and multilingual, so managers cannot process them by hand. This study builds a multilingual NLP workflow for reviews from Google Play, Tripadvisor, and Google Reviews."},
        {"type": "p", "text": "The study evaluates sentiment and complaint topics. The sentiment task uses 21,532 reviews, and plain mBERT reaches 0.7668 test macro-F1. The complaint task moves from single-label classification to multi-label classification because many reviews mention more than one issue. The proposed model, MY-TourXLM-R-ML, uses a domain-adapted MY-TourXLM-R encoder and a sigmoid multi-label head."},
        {"type": "p", "text": "Round 5 uses 1,500 final gold rows and 2,040 training rows. MY-TourXLM-R-ML reaches 0.6188 test macro-F1, while XLM-R-ML reaches 0.6032. The paired bootstrap 95% confidence interval is [0.0026, 0.0294], and all five seeds favour MY-TourXLM-R-ML. The audit macro-F1 is 0.6423. The model is connected to a SQLite-backed Streamlit prototype and passes four software tests. The study contributes a benchmark, a multi-label gold set, a domain-adapted encoder, a checked evaluation process, and a working prototype."},
        {"type": "left", "text": "Keywords: multilingual sentiment analysis, multi-label complaint topic identification, Malaysian tourism reviews, task-adaptive pretraining, paired bootstrap confidence intervals."},
        {"type": "page_break"},
    ]
    abstrak = [
        {"type": "p", "text": "Ulasan pelancongan dalam talian ialah sumber maklum balas yang penting untuk Malaysia. Pada tahun 2024, Malaysia merekodkan 37,961,485 ketibaan pelawat dan RM106.8 bilion dalam penerimaan pelancongan (Tourism Malaysia, 2024). Jumlah ulasan yang besar sukar dibaca secara manual. Kajian ini membina aliran kerja NLP pelbagai bahasa untuk ulasan daripada Google Play, Tripadvisor, dan Google Reviews."},
        {"type": "p", "text": "Kajian ini menilai sentimen dan topik aduan. Tugas sentimen menggunakan 21,532 ulasan, dan mBERT biasa mencapai makro-F1 ujian 0.7668. Tugas aduan ditukar daripada satu label kepada pelbagai label kerana banyak ulasan mempunyai lebih daripada satu isu. Model yang dicadangkan ialah MY-TourXLM-R-ML, iaitu pengekod MY-TourXLM-R dengan kepala sigmoid pelbagai label."},
        {"type": "p", "text": "Round 5 menggunakan 1,500 baris emas dan 2,040 baris latihan. MY-TourXLM-R-ML mencapai makro-F1 ujian 0.6188, berbanding 0.6032 untuk XLM-R-ML. Selang keyakinan bootstrap berpasangan 95% ialah [0.0026, 0.0294]. Model ini disambungkan kepada prototaip Streamlit dengan pangkalan data SQLite dan lulus empat ujian perisian."},
        {"type": "left", "text": "Kata kunci: analisis sentimen pelbagai bahasa, pengenalpastian topik aduan pelbagai label, ulasan pelancongan Malaysia, pra-latihan adaptif tugas, selang keyakinan bootstrap berpasangan."},
        {"type": "page_break"},
    ]
    lof = [
        {"type": "left", "text": "Figure 3.1: Current system workflow."},
        {"type": "left", "text": "Figure 4.1: Round 5 expanded-1500 multi-label test scores."},
    ]
    lot = [
        {"type": "left", "text": "Table 3.1: Current complaint-topic data assets."},
        {"type": "left", "text": "Table 3.2: Current model design."},
        {"type": "left", "text": "Table 4.1: Sentiment classification results."},
        {"type": "left", "text": "Table 4.2: Round 4 single-label complaint-topic summary."},
        {"type": "left", "text": "Table 4.3: Round 5 expanded-1500 multi-label results."},
        {"type": "left", "text": "Table 4.4: IAA and single-label error analysis summary."},
        {"type": "left", "text": "Table 4.5: Current software and database checks."},
        {"type": "left", "text": "Table 5.1: Remaining work schedule."},
    ]
    abbreviations = [
        {"type": "table", "caption": "", "headers": ["Abbreviation", "Meaning"], "rows": [
            ["ABSA", "Aspect-Based Sentiment Analysis"],
            ["API", "Application Programming Interface"],
            ["BERT", "Bidirectional Encoder Representations from Transformers"],
            ["CI", "Confidence Interval"],
            ["IAA", "Inter-Annotator Agreement"],
            ["LLM", "Large Language Model"],
            ["ML", "Machine Learning"],
            ["MLM", "Masked Language Modelling"],
            ["mBERT", "Multilingual BERT"],
            ["NLP", "Natural Language Processing"],
            ["TAPT", "Task-Adaptive Pretraining"],
            ["XLM-R", "XLM-RoBERTa"],
        ]},
        {"type": "page_break"},
    ]
    appendices = [
        {"type": "left", "text": "Appendix A: Complaint Topic Codebook"},
        {"type": "left", "text": "Appendix B: Current Prototype Paths"},
    ]

    replacements = [
        ("Abstract", "Abstrak", abstract),
        ("Abstrak", "List of Figures", abstrak),
        ("List of Figures", "List of Tables", lof),
        ("List of Tables", "List of Symbols and Abbreviations", lot),
        ("List of Symbols and Abbreviations", "List of Appendices", abbreviations),
        ("List of Appendices", "Chapter 1: Introduction", appendices),
        ("Chapter 1: Introduction", "Chapter 2: Literature Review", chapter1_blocks()),
        ("2.11 Research Gap", "Chapter 3: Research Methodology", research_gap_blocks()),
        ("Chapter 3: Research Methodology", "Chapter 4: Current Results, Discussion and Expected Contributions", chapter3_blocks(summary, arch)),
        ("Chapter 4: Current Results, Discussion and Expected Contributions", "Chapter 5: Work Plan and P2 Upgrade Plan", chapter4_blocks(summary, boot_test, boot_audit, chart)),
        ("Chapter 5: Work Plan and P2 Upgrade Plan", "References", chapter5_blocks()),
        ("References", "Appendix", references_blocks()),
        ("Appendix", None, appendix_blocks()),
    ]
    for start, end, blocks in replacements:
        delete_between(doc, start, end)
        add_blocks(doc, start, blocks)

    for para in doc.paragraphs:
        if para.text.strip() in {
            "Chapter 3: Research Methodology",
            "Chapter 4: Current Results, Discussion and Expected Contributions",
            "Chapter 5: Work Plan and P2 Upgrade Plan",
            "References",
            "Appendix",
        }:
            add_page_break_before(para)

    format_reference_section(doc)

    doc.save(OUT_DOCX)
    print(OUT_DOCX)


if __name__ == "__main__":
    build()
