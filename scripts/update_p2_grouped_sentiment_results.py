from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "P2" / "reports" / "YANG_JIONG_FINAL_P2.docx"


def find_paragraph(document: Document, text: str):
    matches = [paragraph for paragraph in document.paragraphs if paragraph.text.strip() == text]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph matching {text!r}, found {len(matches)}")
    return matches[0]


def replace_exact(document: Document, old: str, new: str) -> None:
    paragraph = find_paragraph(document, old)
    paragraph.text = new


def replace_fragment(document: Document, old: str, new: str) -> None:
    matches = [paragraph for paragraph in document.paragraphs if old in paragraph.text]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph containing {old!r}, found {len(matches)}")
    matches[0].text = matches[0].text.replace(old, new)


def replace_prefix(document: Document, prefix: str, new: str) -> None:
    matches = [paragraph for paragraph in document.paragraphs if paragraph.text.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph starting with {prefix!r}, found {len(matches)}")
    matches[0].text = new


def insert_paragraph_before(anchor, text: str, style: str = "Normal"):
    paragraph = anchor._parent.add_paragraph(text, style=style)
    anchor._p.addprevious(paragraph._p)
    return paragraph


def format_table(table) -> None:
    table.style = "Table Grid"
    table.alignment = 1
    for row_index, row in enumerate(table.rows):
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(9)
                    if row_index == 0:
                        run.bold = True


def insert_table_before(anchor, rows: list[list[str]]) -> None:
    table = anchor._parent.add_table(rows=len(rows), cols=len(rows[0]), width=Inches(6.5))
    for row_index, values in enumerate(rows):
        for column_index, value in enumerate(values):
            table.cell(row_index, column_index).text = value
    format_table(table)
    anchor._p.addprevious(table._tbl)


def set_update_fields_on_open(document: Document) -> None:
    settings = document.settings._element
    update_fields = settings.find(qn("w:updateFields"))
    if update_fields is None:
        update_fields = OxmlElement("w:updateFields")
        settings.append(update_fields)
    update_fields.set(qn("w:val"), "true")


def main() -> int:
    document = Document(DOCX_PATH)

    replace_fragment(
        document,
        "The first task is three-class sentiment classification.",
        "The first task is three-class sentiment classification. A leakage-safe grouped benchmark removes cross-split duplicate texts and conflicting duplicate labels. On this benchmark, XLM-R reaches a five-seed mean test macro-F1 of 0.7019, compared with 0.6841 for mBERT. XLM-R is higher in all five matched seeds, but the paired bootstrap confidence interval crosses zero, so the difference is reported as a stable numerical advantage rather than a statistically significant improvement.",
    )
    replace_fragment(
        document,
        "Tugas pertama ialah klasifikasi sentimen tiga kelas.",
        "Tugas pertama ialah klasifikasi sentimen tiga kelas. Penanda aras berkumpulan tanpa kebocoran membuang teks pendua antara set data dan label pendua yang bercanggah. Dalam penanda aras ini, XLM-R mencapai purata macro-F1 ujian lima benih sebanyak 0.7019, berbanding 0.6841 untuk mBERT. XLM-R lebih tinggi dalam semua lima benih yang sepadan, tetapi selang keyakinan bootstrap berpasangan merentasi sifar. Oleh itu, perbezaan ini dilaporkan sebagai kelebihan angka yang stabil dan bukan peningkatan yang signifikan secara statistik.",
    )

    replace_exact(
        document,
        "The data is public text reviews about Malaysian tourism. They come from three platforms, Google Play, Tripadvisor, and Google Reviews, covering attractions, restaurants, and hotels. Reviews were collected with custom scrapers developed earlier in the project, then passed through a deduplication step keyed on (venue_id, user_id, review_text) to drop near-duplicates from cross-platform reposts. Language is detected per row and stored as detected_lang; rows whose language could not be confidently classified are kept but flagged ms_related and audited manually.",
        "The data consists of public text reviews about Malaysian tourism from Google Play, Tripadvisor, and Google Reviews. The sentiment warehouse contains 21,532 rows before experimental filtering. The leakage-safe sentiment benchmark is built from the 21,141-row historical experimental master. Text is standardised with Unicode NFKC normalisation, Unicode case folding, whitespace collapse, and trimming. Rows are grouped by the resulting standardised text. One missing-text row is removed. Groups with conflicting sentiment labels are excluded, and each remaining group contributes one representative row. The resulting train, validation, and test sets have no shared standardised-text hashes. Language is retained as English, Chinese, Malay, or mixed for stratification and subgroup evaluation.",
    )
    replace_exact(
        document,
        "The benchmark superiority of XLM-R first motivates an XLM-R first approach. But downstream performance is task dependent. In this study, mBERT reaches a sentiment test macro-F1 of 0.7668. XLM-R reaches 0.7264. The largest gap is on the neutral class. This finding is consistent with broader observations. Benchmark level rankings between mBERT and XLM-R do not transfer uniformly to every applied multilingual setting (Miah et al., 2024; Khan et al., 2025). For the complaint topic task, XLM-R is the stronger neural baseline. Its macro-F1 is 0.6430, while mBERT is 0.5963. So XLM-R is selected as the backbone for domain adapted pretraining in this study.",
        "The benchmark strength of XLM-R motivates an XLM-R first comparison, but downstream performance remains task dependent. On the final leakage-safe grouped sentiment benchmark, XLM-R reaches a five-seed mean test macro-F1 of 0.7019, while mBERT reaches 0.6841. XLM-R is higher in all five matched seeds. The five-seed ensemble comparison gives 0.7105 for XLM-R and 0.6936 for mBERT. However, the paired bootstrap 95% confidence interval for the XLM-R minus mBERT difference is [-0.0095, 0.0469], so the result is a stable numerical advantage rather than a statistically significant improvement. The neutral class remains the weakest class for both models. This finding is consistent with broader observations that benchmark rankings do not transfer uniformly to every applied multilingual setting (Miah et al., 2024; Khan et al., 2025). XLM-R is also the stronger complaint-topic baseline, so it remains the backbone for domain adapted pretraining in this study.",
    )
    replace_exact(
        document,
        "The full warehouse contains 21,532 reviews. The language distribution is: English 16,769, Chinese 2,430, Malay 1,305, mixed-language 936, and unknown 92. The sentiment labelled experimental dataset is split into 14,798 train, 3,171 validation, and 3,172 test samples. The training distribution is 9,942 positive, 4,343 negative, and 513 neutral. This imbalance is the main reason macro-F1 is the primary sentiment metric.",
        "The full warehouse contains 21,532 reviews. The language distribution is English 16,769, Chinese 2,430, Malay 1,305, mixed-language 936, and unknown 92. The earlier row-level experimental master contained 21,141 rows and produced a 14,798 / 3,171 / 3,172 split. A later audit found 442 shared standardised texts between train and validation, 423 between train and test, and 142 between validation and test. The final grouped benchmark therefore supersedes that split. It removes one missing-text row, identifies 15,083 unique nonempty standardised texts, removes 58 conflicting-label groups, and retains 15,025 unique rows. The final train, validation, and test sets contain 10,517, 2,254, and 2,254 rows. Their standardised-text overlap is zero. The training set contains 6,189 positive, 3,961 negative, and 367 neutral rows, so macro-F1 remains the primary metric.",
    )
    replace_exact(
        document,
        "Four sentiment models are compared under identical experimental conditions: train and validation splits, evaluation metrics, seed control, and early-stopping criteria.",
        "Four sentiment models are compared on the same leakage-safe grouped train, validation, and test split. The classical models are TF-IDF with LinearSVC and TF-IDF with MultinomialNB. The transformer models are mBERT and XLM-R. Both transformers use the same five random seeds, training settings, class-weighted loss, early-stopping rule, and test examples.",
    )
    replace_exact(
        document,
        "XLM-R (xlm-roberta-base) and mBERT (bert-base-multilingual-cased) are fine-tuned for sentiment classification with three classes using weighted cross-entropy and early stopping on validation macro-F1. For the G2 sentiment multiple seed runs, the shared neural settings are AdamW optimizer with learning rate 1e-5 and weight decay 0.01, per device batch size 16, gradient accumulation 2, max sequence length 128, up to 4 epochs, and early-stopping patience of 2 epochs. Mixed precision FP16 is used on a Colab GPU. The sentiment TAPT transfer check uses the same learning rate, weight decay, max sequence length, epoch limit, and patience, with per device batch size 8 and gradient accumulation 4 to keep the effective batch size at 32 under GPU memory limits. The complaint-topic training settings are reported separately in Section 3.5 because the main complaint task uses a different output head and a different evaluation protocol.",
        "XLM-R (xlm-roberta-base) and mBERT (bert-base-multilingual-cased) are fine-tuned for three-class sentiment classification with class-weighted cross-entropy and early stopping on validation macro-F1. The final grouped benchmark uses five random seeds: 13, 42, 77, 123, and 3407. The shared settings are AdamW with learning rate 2e-5 and weight decay 0.01, per device batch size 16, gradient accumulation 2, maximum sequence length 256, up to 6 epochs, and early-stopping patience of 2 epochs. Mixed precision FP16 is used on an A100 Colab GPU. TF-IDF models are deterministic references and are trained once on the same grouped training split. The complaint-topic settings are reported separately in Section 3.5 because the main complaint task uses a different output head and evaluation protocol.",
    )
    replace_prefix(
        document,
        "For sentiment, the IAA sample is drawn from negative only files.",
        "For sentiment, the IAA sample is drawn from negative-only files. Annotator 1's sentiment label is therefore constant for all 200 rows, which makes Cohen's kappa mathematically degenerate. Raw agreement is reported instead. For complaint topics, the Round 4 two-round Cohen's kappa increases from 0.4017 to 0.4809 after codebook review. This falls in the moderate range under the Landis and Koch (1977) interpretation.",
    )
    replace_exact(
        document,
        "Evaluation is split by task. For the sentiment task (three classes), the primary metric is macro-F1, with weighted-F1 and per-class F1 reported alongside as secondary metrics, and overall accuracy reported for legacy comparison.",
        "Evaluation is split by task. For the three-class sentiment task, macro-F1 is the primary metric. Accuracy, weighted-F1, per-class F1, and language-specific macro-F1 are secondary metrics. Transformer results are reported as five-seed means and standard deviations. The paired bootstrap comparison uses the aligned five-seed ensemble predictions on the fixed grouped test set.",
    )
    replace_exact(
        document,
        "The research begins with a clear failure mode. A single-label complaint classifier forces each review into one topic, but many tourism reviews contain several issues at the same time. The final study keeps the original corpus, sentiment benchmark, complaint topic benchmark, and MY-TourXLM-R encoder, but reformulates the main complaint task as multi-label prediction.",
        "The research begins with two verified failure modes. First, the historical sentiment split placed identical standardised texts in different subsets, so the final sentiment benchmark is rebuilt with grouped deduplication and conflicting-label exclusion. Second, a single-label complaint classifier forces each review into one topic even when several issues are present. The final study therefore uses a leakage-safe sentiment benchmark and reformulates the main complaint task as multi-label prediction.",
    )
    replace_exact(
        document,
        "The value of this study is not a single score increase alone. The value is that the task definition, labelled benchmark, model comparison, robustness check, prototype deployment, user evaluation, and software testing all point to the same conclusion: multilingual tourism complaint analysis needs a multi-label and application-aware design. This is the main research closure of the thesis.",
        "The value of this study is not a single score increase alone. The grouped sentiment audit shows that duplicate control can change model ranking and reduce apparent performance. The complaint experiments show that task definition, label quality, controlled model comparison, robustness checks, prototype deployment, user evaluation, and software testing must be interpreted together. Multilingual tourism review analysis therefore needs both leakage-safe evaluation and a multi-label, application-aware complaint design.",
    )
    replace_exact(
        document,
        "The study still has limits. The other label remains broad. The location_access label can be over-predicted. Chinese, Malay, and mixed-language samples remain smaller than English samples. Round 10 also shows that external domain shift is still difficult. These limits should be reported clearly because they define the next research step.",
        "The study still has limits. The grouped sentiment benchmark contains only 367 neutral training rows, and neutral-class F1 remains low even for XLM-R. Chinese, Malay, and mixed-language test subsets are smaller than English, so language-specific estimates have wider uncertainty. For complaint topics, the other label remains broad and location_access can be over-predicted. Round 10 also shows that external domain shift remains difficult. These limits define the next research step.",
    )
    replace_exact(
        document,
        "This study presents a complete applied AI workflow for multilingual Malaysian tourism review analysis. The workflow includes a verified complaint topic benchmark, a domain adapted multilingual encoder, a multi-label complaint topic model, an external robustness check, a Streamlit prototype, user evaluation, and software testing evidence. The main statistical claim is based on the Round 9 model comparison, while the deployed prototype uses the Round 11 two-stage pipeline. This separation keeps the research claim statistically controlled and keeps the prototype suitable for practical use.",
        "This study presents a complete applied AI workflow for multilingual Malaysian tourism review analysis. The workflow includes a leakage-safe grouped sentiment benchmark, a verified complaint topic benchmark, a domain adapted multilingual encoder, a multi-label complaint topic model, an external robustness check, a Streamlit prototype, user evaluation, and software testing evidence. XLM-R is the strongest sentiment model by five-seed mean, although its advantage over mBERT is not statistically significant at the 95% level. The main complaint-model statistical claim is based on Round 9, while the deployed prototype uses the Round 11 two-stage pipeline. This separation keeps the research claims controlled and the prototype suitable for practical use.",
    )

    chapter4_anchor = find_paragraph(document, "4.1 From Single-label Diagnosis to Multi-label Modelling")
    insert_paragraph_before(chapter4_anchor, "4.1 Leakage-Safe Grouped Sentiment Benchmark", "Heading 2")
    insert_paragraph_before(
        chapter4_anchor,
        "The grouped benchmark corrects the leakage found in the historical row-level sentiment split. It preserves one row per consistent standardised text and excludes groups whose ratings produce conflicting sentiment labels. This changes the benchmark from 21,141 historical experimental rows to 15,025 unique and label-consistent rows.",
    )
    insert_paragraph_before(chapter4_anchor, "Table 4.1: Leakage-safe grouped sentiment data audit.", "Caption")
    insert_table_before(
        chapter4_anchor,
        [
            ["Audit item", "Result"],
            ["Historical experimental master", "21,141 rows"],
            ["Unique nonempty standardised texts", "15,083"],
            ["Conflicting-label groups excluded", "58 groups / 3,669 repeated rows"],
            ["Final unique benchmark", "15,025 rows"],
            ["Train / validation / test", "10,517 / 2,254 / 2,254"],
            ["Cross-split standardised-text overlap", "0 / 0 / 0"],
        ],
    )
    insert_paragraph_before(
        chapter4_anchor,
        "The new scores are lower than the historical mBERT macro-F1 of 0.7668. The two protocols are not directly comparable because the new benchmark removes repeated texts, excludes conflicting-label groups, and changes every split. The grouped result supersedes the historical score for final reporting.",
    )
    insert_paragraph_before(chapter4_anchor, "Table 4.2: Leakage-safe grouped sentiment model results.", "Caption")
    insert_table_before(
        chapter4_anchor,
        [
            ["Model", "Runs", "Test accuracy", "Test macro-F1", "Neutral F1"],
            ["TF-IDF + MultinomialNB", "1", "0.8407", "0.5634", "0.0000"],
            ["TF-IDF + LinearSVC", "1", "0.8563", "0.6170", "0.1062"],
            ["mBERT", "5", "0.9043", "0.6841 +/- 0.0116", "0.2018"],
            ["XLM-R", "5", "0.9103", "0.7019 +/- 0.0056", "0.2404"],
        ],
    )
    insert_paragraph_before(
        chapter4_anchor,
        "XLM-R has the highest five-seed mean and wins against mBERT in all five matched seeds. It also has the highest language-specific mean macro-F1 for English, Chinese, Malay, and mixed text. However, the paired bootstrap interval crosses zero. The final claim is therefore a stable numerical advantage, not statistical significance.",
    )
    insert_paragraph_before(chapter4_anchor, "Table 4.3: Paired bootstrap comparison between XLM-R and mBERT.", "Caption")
    insert_table_before(
        chapter4_anchor,
        [
            ["XLM-R ensemble", "mBERT ensemble", "Delta", "95% CI", "Seed wins"],
            ["0.7105", "0.6936", "+0.0169", "[-0.0095, +0.0469]", "5/5 for XLM-R"],
        ],
    )
    insert_paragraph_before(
        chapter4_anchor,
        "The language-specific five-seed mean macro-F1 values for XLM-R are 0.7071 for English, 0.6550 for Chinese, 0.7309 for Malay, and 0.6850 for mixed text. The corresponding mBERT values are 0.6925, 0.6258, 0.7229, and 0.6365. These results support XLM-R as the final grouped sentiment backbone, but the smaller Malay and mixed test subsets each contain only 99 rows, so those subgroup estimates require caution.",
    )

    heading_replacements = {
        "4.1 From Single-label Diagnosis to Multi-label Modelling": "4.2 From Single-label Diagnosis to Multi-label Modelling",
        "4.2 Research Model and Deployment Model": "4.3 Research Model and Deployment Model",
        "4.3 Round 9 Main Controlled Test Result": "4.4 Round 9 Main Controlled Test Result",
        "4.4 Round 9 Natural Audit Result": "4.5 Round 9 Natural Audit Result",
        "4.5 Round 10 External Audit-like Stress Test": "4.6 Round 10 External Audit-like Stress Test",
        "4.6 Round 11 Deployment Upgrade": "4.7 Round 11 Deployment Upgrade",
        "4.7 User Study": "4.8 User Study",
        "4.8 Software Testing": "4.9 Software Testing",
    }
    for old, new in heading_replacements.items():
        replace_exact(document, old, new)

    caption_replacements = {
        "Table 4.1: Model and data development stages from Round 5 to Round 11.": "Table 4.4: Model and data development stages from Round 5 to Round 11.",
        "Table 4.2: Research model and deployment model roles.": "Table 4.5: Research model and deployment model roles.",
        "Table 4.3: Round 9 controlled test result.": "Table 4.6: Round 9 controlled test result.",
        "Table 4.4: Round 9 natural audit result.": "Table 4.7: Round 9 natural audit result.",
        "Table 4.5: Round 10 external audit-like stress test.": "Table 4.8: Round 10 external audit-like stress test.",
        "Table 4.6: Round 11 deployment model result.": "Table 4.9: Round 11 deployment model result.",
        "Table 4.7: User study summary.": "Table 4.10: User study summary.",
        "Table 4.8: Round 11 software test summary.": "Table 4.11: Round 11 software test summary.",
        "Table 4.9: Ablation and negative findings.": "Table 4.12: Ablation and negative findings.",
    }
    for old, new in caption_replacements.items():
        replace_exact(document, old, new)

    list_anchor = find_paragraph(document, "Table 4.1: Model and data development stages from Round 5 to Round 11. 63")
    insert_paragraph_before(list_anchor, "Table 4.1: Leakage-safe grouped sentiment data audit. PAGE")
    insert_paragraph_before(list_anchor, "Table 4.2: Leakage-safe grouped sentiment model results. PAGE")
    insert_paragraph_before(list_anchor, "Table 4.3: Paired bootstrap comparison between XLM-R and mBERT. PAGE")
    list_replacements = {
        "Table 4.1: Model and data development stages from Round 5 to Round 11. 63": "Table 4.4: Model and data development stages from Round 5 to Round 11. PAGE",
        "Table 4.2: Research model and deployment model roles. 64": "Table 4.5: Research model and deployment model roles. PAGE",
        "Table 4.3: Round 9 controlled test result. 66": "Table 4.6: Round 9 controlled test result. PAGE",
        "Table 4.4: Round 9 natural audit result. 66": "Table 4.7: Round 9 natural audit result. PAGE",
        "Table 4.5: Round 10 external audit-like stress test. 67": "Table 4.8: Round 10 external audit-like stress test. PAGE",
        "Table 4.6: Round 11 deployment model result. 68": "Table 4.9: Round 11 deployment model result. PAGE",
        "Table 4.7: User study summary. 70": "Table 4.10: User study summary. PAGE",
        "Table 4.8: Round 11 software test summary. 71": "Table 4.11: Round 11 software test summary. PAGE",
        "Table 4.9: Ablation and negative findings. 71": "Table 4.12: Ablation and negative findings. PAGE",
    }
    for old, new in list_replacements.items():
        replace_exact(document, old, new)

    set_update_fields_on_open(document)
    document.save(DOCX_PATH)
    print(DOCX_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
