from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "thesis_drafts"
OUT_DOCX = OUT_DIR / "YANG_JIONG_P1_CURRENT_FINAL_ROUND5_PRESENTATION_REPORT_2026-05-13.docx"
OUT_BRIEF = OUT_DIR / "YANG_JIONG_P1_CURRENT_FINAL_ROUND5_PRESENTATION_BRIEF_2026-05-13.md"


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


round5_gold = load_json(
    "data/round5_multilabel_annotation/final_gold_2026-05-12/round5_multilabel_final_gold_summary.json"
)
round5_data = load_json("data/complaint_multilabel_round5_extended/round5_extended_data_summary.json")
round5_main = load_json(
    "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192/aggregate_summary.json"
)
round5_main_boot = load_json(
    "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192/bootstrap_my_vs_xlmr_test.json"
)
round5_clean = load_json(
    "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len256_ep12/aggregate_summary.json"
)
round5_clean_boot = load_json(
    "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len256_ep12/bootstrap_my_vs_xlmr_clean_test.json"
)


def fmt(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def set_base_styles(doc: Document) -> None:
    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"].font.size = Pt(12)
    for style_name in ["Title", "Heading 1", "Heading 2", "Heading 3"]:
        styles[style_name].font.name = "Times New Roman"
    styles["Heading 1"].font.size = Pt(16)
    styles["Heading 2"].font.size = Pt(14)
    styles["Heading 3"].font.size = Pt(12)

    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)


def add_para(doc: Document, text: str, style: str | None = None):
    para = doc.add_paragraph(style=style)
    para.paragraph_format.line_spacing = 1.5
    para.paragraph_format.space_after = Pt(6)
    para.add_run(text)
    return para


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        para = doc.add_paragraph(style="List Bullet")
        para.paragraph_format.line_spacing = 1.5
        para.paragraph_format.space_after = Pt(3)
        para.add_run(item)


def add_numbered(doc: Document, items: list[str]) -> None:
    for idx, item in enumerate(items, start=1):
        para = doc.add_paragraph()
        para.paragraph_format.line_spacing = 1.5
        para.paragraph_format.space_after = Pt(3)
        para.add_run(f"{idx}. {item}")


def add_table(doc: Document, headers: list[str], rows: list[list[str]], caption: str) -> None:
    add_para(doc, caption)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    header_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        header_cells[idx].text = header
        for paragraph in header_cells[idx].paragraphs:
            for run in paragraph.runs:
                run.bold = True
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = value
    doc.add_paragraph()


def add_references(doc: Document) -> None:
    doc.add_section(WD_SECTION.NEW_PAGE)
    doc.add_heading("References", level=1)
    references = [
        "Cohen, J. (1960). A coefficient of agreement for nominal scales. Educational and Psychological Measurement, 20(1), 37-46. https://doi.org/10.1177/001316446002000104",
        "Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzman, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (pp. 8440-8451). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.acl-main.747",
        "Gururangan, S., Marasovic, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). Don't stop pretraining: Adapt language models to domains and tasks. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (pp. 8342-8360). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.acl-main.740",
        "Han, M., Wu, H., Chen, Z., Li, M., & Zhang, X. (2023). A survey of multi-label classification based on supervised and semi-supervised learning. International Journal of Machine Learning and Cybernetics, 14, 697-724. https://doi.org/10.1007/s13042-022-01658-9",
        "Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. Biometrics, 33(1), 159-174. https://doi.org/10.2307/2529310",
        "Lepagnol, P., Gerald, T., Ghannay, S., Servan, C., & Rosset, S. (2024). Small language models are good too: An empirical study of zero-shot classification. In Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024) (pp. 14923-14936). ELRA and ICCL. https://aclanthology.org/2024.lrec-main.1299/",
        "Tourism Malaysia. (2024). Malaysia tourism key performance indicators 2024. https://data.tourism.gov.my/frontend/pdf/2024/publications/kpi/kpi_2024.pdf",
        "Wen, Y., Liang, Y., & Zhu, X. (2023). Sentiment analysis of hotel online reviews using the BERT model and ERNIE model-Data from China. PLOS ONE, 18(3), Article e0275382. https://doi.org/10.1371/journal.pone.0275382",
        "Xu, Y., Cao, H., Du, W., & Wang, W. (2022). A survey of cross-lingual sentiment analysis: Methodologies, models and evaluations. Data Science and Engineering, 7, 279-299. https://doi.org/10.1007/s41019-022-00187-3",
        "Zhang, H., Liu, R., & Egger, R. (2024). Unlocking uniqueness: Analyzing online reviews of Airbnb experiences using BERT-based models. Journal of Travel Research, 63(7), 1688-1708. https://doi.org/10.1177/00472875231197381",
    ]
    for ref in references:
        para = doc.add_paragraph()
        para.paragraph_format.line_spacing = 1.5
        para.paragraph_format.first_line_indent = Inches(-0.5)
        para.paragraph_format.left_indent = Inches(0.5)
        para.paragraph_format.space_after = Pt(6)
        para.add_run(ref)


def build_doc() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    set_base_styles(doc)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("UNIVERSITI MALAYA\n").bold = True
    title.add_run("Current P1 Presentation Report\n").bold = True
    title.add_run("Multilingual Sentiment Analysis and Multi-label Complaint Topic Identification in Malaysian Tourism Reviews\n").bold = True
    title.add_run("\nYANG JIONG\nMatric No.: 24212432\nProgramme: Master of Artificial Intelligence\nSupervisor: Dr. Uzair Ishtiaq\nDate: 13 May 2026")

    doc.add_page_break()
    doc.add_heading("Abstract", level=1)
    add_para(
        doc,
        "Online tourism reviews are useful for service monitoring in Malaysia. Tourism Malaysia (2024) reports 37,961,485 foreign visitors and RM106.8 billion in visitor receipts in 2024. This study builds a multilingual NLP workflow for Malaysian tourism reviews. It first evaluates three-class sentiment classification on 21,532 reviews from Google Play, Tripadvisor, and Google Reviews. It then focuses on complaint topic identification using verified multilingual complaint data. The P1 stage produced MY-TourXLM-R, a Malaysian tourism-adapted XLM-R encoder trained through task-adaptive masked language model pretraining. The single-label result showed a stable positive trend over vanilla XLM-R, but the confidence interval crossed zero. The current Round 5 update addresses the main error source found in P1: true multi-label complaint content. A 500-row four-annotator adjudicated multi-label set was added. The final model, MY-TourXLM-R-ML, keeps the MY-TourXLM-R encoder and replaces the softmax head with a sigmoid multi-label head. In five-seed evaluation, MY-TourXLM-R-ML reaches 0.6467 test macro-F1 on the 528-row test split, compared with 0.6255 for XLM-R-ML. The paired bootstrap 95% confidence interval is [0.0071, 0.0351], so the Round 5 multi-label upgrade gives a statistically significant improvement over the direct XLM-R-ML baseline. The model also reaches 0.6844 audit macro-F1. A clean Round 5 held-out test set gives a higher peak macro-F1 of 0.6993, but its macro-F1 confidence interval still crosses zero because the clean test set has only 84 rows. The thesis contribution is therefore a verified multilingual tourism review benchmark, a domain-adapted multilingual encoder, a statistically validated multi-label complaint model, and a Streamlit research prototype that now uses the latest Round 5 model.",
    )
    add_para(
        doc,
        "Keywords: multilingual sentiment analysis, complaint topic identification, multi-label classification, Malaysian tourism reviews, task-adaptive pretraining, paired bootstrap confidence intervals.",
    )

    doc.add_page_break()
    doc.add_heading("Chapter 1: Current P1 Position", level=1)
    add_para(
        doc,
        "This report reorganises the thesis into its current final P1 presentation state. The earlier P1 document should be updated because it stops before the Round 5 multi-label upgrade. The current project is no longer only a single-label complaint topic study. It is now a two-stage research pipeline. The first stage builds the sentiment and single-label complaint benchmark. The second stage uses the P1 error analysis to build a multi-label complaint model.",
    )
    add_para(
        doc,
        "The project does not claim a new transformer architecture. It claims a careful empirical study with a domain-adapted multilingual encoder, a verified benchmark, multi-seed statistical validation, a multi-label task upgrade, and a working research prototype. This claim is safer and stronger than claiming an architectural invention.",
    )
    add_para(doc, "The current claim hierarchy for the P1 presentation is:")
    add_numbered(
        doc,
        [
            "MY-TourXLM-R is a domain-adapted multilingual encoder, not a new transformer architecture.",
            "The single-label MY-TourXLM-R result over vanilla XLM-R is a stable positive trend, not a statistically significant improvement.",
            "The P1 error analysis showed that many counted errors were actually multi-label cases, ambiguous cases, or likely gold-label noise.",
            "Round 5 addresses this problem by adding adjudicated multi-label labels and training MY-TourXLM-R-ML.",
            "MY-TourXLM-R-ML significantly improves over XLM-R-ML on the main 528-row test split under paired bootstrap evaluation.",
            "The Streamlit demo has been updated to use the latest Round 5 MY-TourXLM-R-ML model.",
        ],
    )

    doc.add_heading("Chapter 2: Related Work and Research Gap", level=1)
    add_para(
        doc,
        "The literature supports the project in four areas. First, multilingual pretrained transformers such as XLM-R are standard backbones for cross-lingual NLP because they learn multilingual representations at scale (Conneau et al., 2020). Second, task-adaptive pretraining is a valid way to adapt a pretrained language model to a target domain or task (Gururangan et al., 2020). Third, tourism review studies increasingly use BERT-style models for online review analysis (Wen et al., 2023; Zhang et al., 2024). Fourth, multi-label classification is appropriate when one text may contain more than one valid label (Han et al., 2023).",
    )
    add_para(
        doc,
        "The research gap is therefore not just that Malaysia is understudied. The stronger gap is that multilingual Malaysian tourism reviews in this dataset require a verified benchmark, a domain-adapted encoder, and a task formulation that allows more than one complaint topic. Cross-lingual sentiment analysis surveys also show that multilingual evaluation needs careful treatment of languages and metrics, rather than only reporting one accuracy value (Xu et al., 2022).",
    )
    add_para(
        doc,
        "The project also includes zero-shot LLM baselines. The LLM results are useful as comparison points, but they are not treated as fully reproducible model-release evidence because they were accessed through a third-party OpenAI-compatible gateway. The literature also shows that zero-shot classification performance depends on model choice and prompt setting, so this study reports the LLM comparison with a fixed-prompt limitation (Lepagnol et al., 2024).",
    )

    doc.add_heading("Chapter 3: Data and Methodology", level=1)
    doc.add_heading("3.1 Sentiment Corpus", level=2)
    add_para(
        doc,
        "The sentiment corpus contains 21,532 reviews from Google Play, Tripadvisor, and Google Reviews. The sentiment task uses three classes: negative, neutral, and positive. The strongest sentiment model remains plain mBERT with a test macro-F1 of 0.7668. This part is kept as the supporting task, not the main model contribution.",
    )

    doc.add_heading("3.2 Round 4 Single-label Complaint Benchmark", level=2)
    add_para(
        doc,
        "The complaint topic task starts from a Round 4 verified pool of 4,787 rows. The supervised single-label modelling subset contains 2,886 negative-leaning rows, split into 1,577 train, 523 validation, 528 test, and 258 natural audit rows. The seven complaint topics are food, service, facility_condition, cleanliness, value, location_access, and other.",
    )

    doc.add_heading("3.3 Round 5 Multi-label Gold Extension", level=2)
    add_para(
        doc,
        f"Round 5 adds a 500-row multi-label adjudicated set. It contains {round5_gold['n_manual_adjudicated']} manually adjudicated rows and {round5_gold['n_auto_majority']} auto-majority rows. There are {round5_gold['n_validation_issue_rows']} validation issue rows. The multi-label distribution is {round5_gold['multi_label_distribution']['yes']} yes and {round5_gold['multi_label_distribution']['no']} no. The label-count distribution is {round5_gold['label_count_distribution']['1']} one-label rows, {round5_gold['label_count_distribution']['2']} two-label rows, and {round5_gold['label_count_distribution']['3']} three-label rows.",
    )
    add_para(
        doc,
        f"Only complaint-scope rows were used for training extension. The final extended training split contains {round5_data['extended_train_rows']} rows. The validation, test, and natural audit splits remain unchanged at {round5_data['val_rows']}, {round5_data['test_rows']}, and {round5_data['natural_audit_rows']} rows. Original validation, test, and audit rows were not added to training.",
    )

    add_table(
        doc,
        ["Item", "Value"],
        [
            ["Round 5 final gold rows", str(round5_gold["n_final_rows"])],
            ["Manual adjudicated rows", str(round5_gold["n_manual_adjudicated"])],
            ["Auto-majority rows", str(round5_gold["n_auto_majority"])],
            ["Multi-label rows", str(round5_gold["multi_label_distribution"]["yes"])],
            ["No-multi-label rows", str(round5_gold["multi_label_distribution"]["no"])],
            ["Final extended train rows", str(round5_data["extended_train_rows"])],
            ["Main test rows", str(round5_data["test_rows"])],
            ["Natural audit rows", str(round5_data["natural_audit_rows"])],
        ],
        "Table 1. Round 5 multi-label data summary.",
    )

    doc.add_heading("3.4 Model Design", level=2)
    add_para(
        doc,
        "The single-label MY-TourXLM-R model is XLM-R after task-adaptive masked language model pretraining on a 150,000-sentence language-balanced Malaysian tourism corpus. The architecture is the same as XLM-R. The improvement is in the encoder weights, not in a new transformer block.",
    )
    add_para(
        doc,
        "The current final model is MY-TourXLM-R-ML. It keeps the MY-TourXLM-R encoder and uses a sigmoid multi-label classification head with seven outputs. Each output represents one complaint topic. This design allows one review to receive multiple topics, such as food plus service plus cleanliness. The direct baseline is XLM-R-ML, which uses xlm-roberta-base with the same sigmoid multi-label head.",
    )

    doc.add_heading("3.5 Evaluation Protocol", level=2)
    add_para(
        doc,
        "The multi-label evaluation uses macro-F1, micro-F1, samples-F1, subset accuracy, and hamming loss. Each neural model is trained with five random seeds: 13, 42, 77, 123, and 3407. Statistical comparison uses 1000-resample paired bootstrap confidence intervals. The 95% confidence interval must exclude zero before the study claims a statistically significant improvement.",
    )

    doc.add_heading("Chapter 4: Current Results", level=1)
    doc.add_heading("4.1 Single-label P1 Baseline Result", level=2)
    add_para(
        doc,
        "The earlier single-label result remains important but is no longer the strongest final claim. MY-TourXLM-R achieved 0.6549 test macro-F1 compared with 0.6430 for vanilla XLM-R. The mean delta was +0.0119, but the paired bootstrap confidence interval crossed zero. Therefore, this result is reported as a stable positive trend rather than a statistically significant improvement over XLM-R.",
    )

    doc.add_heading("4.2 Round 5 Main Multi-label Result", level=2)
    main_a = round5_main["xlmr_ml"]
    main_b = round5_main["my_tourxlm_r_ml"]
    boot_macro = round5_main_boot["bootstrap"]["macro_f1"]
    add_para(
        doc,
        f"The main Round 5 result is stronger. XLM-R-ML reaches {fmt(main_a['test_macro_f1_mean'])} test macro-F1. MY-TourXLM-R-ML reaches {fmt(main_b['test_macro_f1_mean'])} test macro-F1. The mean macro-F1 delta is {fmt(round5_main_boot['point_estimates']['macro_f1']['delta_model_b_minus_model_a'])}. The paired bootstrap 95% confidence interval is [{fmt(boot_macro['ci_low'])}, {fmt(boot_macro['ci_high'])}], with {round5_main_boot['seed_wins_macro_f1']['wins']}/5 seed wins. This is the first statistically secure model improvement in the thesis pipeline.",
    )
    add_table(
        doc,
        ["Model", "Test macro-F1", "Test micro-F1", "Samples-F1", "Subset accuracy", "Hamming loss", "Audit macro-F1"],
        [
            [
                "XLM-R-ML",
                fmt(main_a["test_macro_f1_mean"]),
                fmt(main_a["test_micro_f1_mean"]),
                fmt(main_a["test_samples_f1_mean"]),
                fmt(main_a["test_subset_accuracy_mean"]),
                fmt(main_a["test_hamming_loss_mean"]),
                fmt(main_a["audit_macro_f1_mean"]),
            ],
            [
                "MY-TourXLM-R-ML",
                fmt(main_b["test_macro_f1_mean"]),
                fmt(main_b["test_micro_f1_mean"]),
                fmt(main_b["test_samples_f1_mean"]),
                fmt(main_b["test_subset_accuracy_mean"]),
                fmt(main_b["test_hamming_loss_mean"]),
                fmt(main_b["audit_macro_f1_mean"]),
            ],
        ],
        "Table 2. Main Round 5 multi-label result on the 528-row test split.",
    )
    add_table(
        doc,
        ["Metric", "Delta", "95% CI", "Interpretation"],
        [
            ["Macro-F1", fmt(boot_macro["mean_delta"]), f"[{fmt(boot_macro['ci_low'])}, {fmt(boot_macro['ci_high'])}]", "Significant"],
            [
                "Micro-F1",
                fmt(round5_main_boot["bootstrap"]["micro_f1"]["mean_delta"]),
                f"[{fmt(round5_main_boot['bootstrap']['micro_f1']['ci_low'])}, {fmt(round5_main_boot['bootstrap']['micro_f1']['ci_high'])}]",
                "Significant",
            ],
            [
                "Hamming loss",
                fmt(round5_main_boot["bootstrap"]["hamming_loss"]["mean_delta"]),
                f"[{fmt(round5_main_boot['bootstrap']['hamming_loss']['ci_low'])}, {fmt(round5_main_boot['bootstrap']['hamming_loss']['ci_high'])}]",
                "Lower is better; significant reduction",
            ],
        ],
        "Table 3. Paired bootstrap comparison for MY-TourXLM-R-ML minus XLM-R-ML.",
    )

    doc.add_heading("4.3 Clean Round 5 Held-out Robustness Check", level=2)
    clean_a = round5_clean["xlmr_ml"]
    clean_b = round5_clean["my_tourxlm_r_ml"]
    clean_macro = round5_clean_boot["bootstrap"]["macro_f1"]
    add_para(
        doc,
        f"A separate clean Round 5 held-out test set was also created. It contains 84 rows, so the confidence intervals are wider. On this clean test set, MY-TourXLM-R-ML reaches {fmt(clean_b['test_macro_f1_mean'])} macro-F1 compared with {fmt(clean_a['test_macro_f1_mean'])} for XLM-R-ML. The macro-F1 confidence interval is [{fmt(clean_macro['ci_low'])}, {fmt(clean_macro['ci_high'])}], so this is a positive trend rather than a secure macro-F1 claim. However, subset accuracy and hamming loss improve significantly.",
    )

    doc.add_heading("4.4 LLM Zero-shot and Negative Findings", level=2)
    add_para(
        doc,
        "The project also compared the supervised encoder against fixed-prompt LLM zero-shot baselines. MY-TourXLM-R significantly outperformed the two zero-shot baselines under the fixed prompt, label set, test split, and third-party gateway setting. This comparison is useful, but it is reported with a reproducibility limitation because the gateway is not a controlled model-release environment.",
    )
    add_para(
        doc,
        "Several negative findings are also retained. Focal loss, hard domain-gating, soft domain-gating, and cue-enhanced symbolic-context additions did not produce a stronger final model than the selected Round 5 MY-TourXLM-R-ML setting. This is useful for the P1 presentation because it shows that the final improvement comes from fixing the task formulation and labels, not from adding arbitrary complexity.",
    )

    doc.add_heading("4.5 IAA and Error Analysis", level=2)
    add_para(
        doc,
        "The earlier IAA result showed moderate agreement for the single-label complaint task, with Cohen's kappa around 0.48. A 50-sample error analysis then found that many counted errors were not clear model failures. The largest problem was true multi-label content. This finding directly motivated the Round 5 multi-label extension. The logic is therefore coherent: P1 identified the bottleneck, and Round 5 addressed it.",
    )

    doc.add_heading("Chapter 5: Prototype and Demo", level=1)
    add_para(
        doc,
        "The thesis demo is implemented as a Streamlit prototype. The upgraded thesis demo file is app_upgrade.py. It now loads the latest Round 5 model from models/my_tourxlm_r_ml_round5_seed42. The Review Intelligence Lab shows sentiment, complaint state, broad theme routing, Round 5 multi-label complaint topics, topic probabilities, thresholds, and governance recommendation. This makes the demo aligned with the current final thesis model.",
    )
    add_para(
        doc,
        "The demo keeps SQLite as the default data layer and keeps the old sentiment and governance components. The main update is that complaint topic identification is no longer only a single-label or rule-based display. It now uses the trained MY-TourXLM-R-ML transformer model for multi-label topic prediction.",
    )

    doc.add_heading("Chapter 6: Limitations and Next Steps", level=1)
    add_bullets(
        doc,
        [
            "The main Round 5 result is statistically significant on the 528-row test split, but it is still a thesis-scale dataset. A larger multi-label benchmark would improve external validity.",
            "The clean Round 5 held-out set has only 84 rows. It is useful as a robustness check, but it is too small to be the only final claim.",
            "The LLM baseline uses a third-party gateway. Future work should add an official API or open-source LLM baseline for reproducibility.",
            "The current demo loads the seed-42 model for practical inference. The five-seed results are used for evaluation, while a single local seed is used for deployment.",
            "The next thesis step is not to invent another gate. The next step is to expand adjudicated multi-label data and improve external validation.",
        ],
    )

    doc.add_heading("Chapter 7: P1 Presentation Script", level=1)
    add_para(
        doc,
        "For the P1 presentation, the student should state the project in one sentence: This project builds a multilingual Malaysian tourism review intelligence pipeline and upgrades complaint topic identification from single-label classification to statistically validated multi-label classification.",
    )
    add_para(doc, "The recommended presentation order is:")
    add_numbered(
        doc,
        [
            "Start with the practical problem: managers cannot manually read large multilingual review collections.",
            "Show the two tasks: sentiment classification and complaint topic identification.",
            "Explain the original P1 model: MY-TourXLM-R is XLM-R adapted to Malaysian tourism text through TAPT.",
            "Be honest about the single-label result: it improved numerically but was not significant over XLM-R.",
            "Use the error analysis as the turning point: many errors were actually multi-label cases.",
            "Present Round 5: 500 adjudicated multi-label rows and the MY-TourXLM-R-ML model.",
            "Present the final result: MY-TourXLM-R-ML significantly outperforms XLM-R-ML on the 528-row test split.",
            "End with the demo: the Streamlit prototype now uses the latest Round 5 transformer model.",
        ],
    )

    add_references(doc)
    doc.save(OUT_DOCX)

    brief = f"""# P1 Current Final Presentation Brief - 2026-05-13

## One-sentence thesis
This project builds a multilingual Malaysian tourism review intelligence pipeline and upgrades complaint topic identification from single-label classification to statistically validated multi-label classification.

## Current final model
MY-TourXLM-R-ML = MY-TourXLM-R encoder + sigmoid multi-label head.

## Main baseline
XLM-R-ML = xlm-roberta-base + the same sigmoid multi-label head.

## Main result
- XLM-R-ML test macro-F1: {fmt(main_a['test_macro_f1_mean'])}
- MY-TourXLM-R-ML test macro-F1: {fmt(main_b['test_macro_f1_mean'])}
- Delta: {fmt(round5_main_boot['point_estimates']['macro_f1']['delta_model_b_minus_model_a'])}
- 95% CI: [{fmt(boot_macro['ci_low'])}, {fmt(boot_macro['ci_high'])}]
- Seed wins: {round5_main_boot['seed_wins_macro_f1']['wins']}/5
- Audit macro-F1: {fmt(main_b['audit_macro_f1_mean'])}

## Claim wording
Use: MY-TourXLM-R-ML significantly improves over XLM-R-ML on the main 528-row multi-label test split.

Do not use: I invented a new transformer architecture.

## Demo
Run: `streamlit run app_upgrade.py`

The updated demo loads: `models/my_tourxlm_r_ml_round5_seed42`.
"""
    OUT_BRIEF.write_text(brief, encoding="utf-8")


if __name__ == "__main__":
    build_doc()
    print(OUT_DOCX)
    print(OUT_BRIEF)
