"""Generate a P2 Chapter 4-6 draft from Round 9 result artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUT_MD = ROOT / "docs" / "P2_CHAPTERS_4_TO_6_ROUND9_DRAFT_2026-05-16.md"
OUT_DOCX = ROOT / "thesis_drafts" / "P2_chapters_4_to_6_round9_draft_2026-05-16.docx"

BOOT_DIR = ROOT / "results" / "round9_targeted_eval_outputs" / "round9_targeted_eval_5seed_len256_ep12_per_label"
DIAG_DIR = ROOT / "results" / "round9_targeted_eval_diagnostics"
CAL_DIR = ROOT / "results" / "round9_decision_rule_calibration"
USER_DIR = ROOT / "results" / "round9_user_study"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def ci_text(obj: dict) -> str:
    return f"[{fmt(obj['ci_low'])}, {fmt(obj['ci_high'])}]"


def metric_row(name: str, point: dict, boot: dict) -> list[str]:
    return [
        name,
        fmt(point["model_a"]),
        fmt(point["model_b"]),
        fmt(point["delta_model_b_minus_model_a"]),
        ci_text(boot),
    ]


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def add_table(document: Document, headers: list[str], rows: list[list[object]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        hdr_cells[idx].text = str(header)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            cells[idx].text = str(value)


def add_paragraphs(document: Document, text: str) -> None:
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if paragraph:
            document.add_paragraph(paragraph)


def build_content() -> dict:
    test = load_json(BOOT_DIR / "bootstrap_my_vs_xlmr_test.json")
    audit = load_json(BOOT_DIR / "bootstrap_my_vs_xlmr_natural_audit.json")
    user = load_json(USER_DIR / "round9_user_study_summary.json")
    likert = pd.read_csv(USER_DIR / "round9_user_study_likert_summary.csv")
    task_scores = pd.read_csv(USER_DIR / "round9_user_study_task_score_summary.csv")
    label_diag = pd.read_csv(DIAG_DIR / "round9_by_label_5seed_mean.csv")
    lang_delta = pd.read_csv(DIAG_DIR / "round9_by_language_delta.csv")
    domain_delta = pd.read_csv(DIAG_DIR / "round9_by_domain_delta.csv")
    cal_summary = pd.read_csv(CAL_DIR / "round9_decision_rule_summary.csv")

    test_rows = [
        metric_row("macro-F1", test["point_estimates"]["macro_f1"], test["bootstrap"]["macro_f1"]),
        metric_row("micro-F1", test["point_estimates"]["micro_f1"], test["bootstrap"]["micro_f1"]),
        metric_row("samples-F1", test["point_estimates"]["samples_f1"], test["bootstrap"]["samples_f1"]),
        metric_row("subset accuracy", test["point_estimates"]["subset_accuracy"], test["bootstrap"]["subset_accuracy"]),
        metric_row("hamming loss", test["point_estimates"]["hamming_loss"], test["bootstrap"]["hamming_loss"]),
    ]
    audit_rows = [
        metric_row("macro-F1", audit["point_estimates"]["macro_f1"], audit["bootstrap"]["macro_f1"]),
        metric_row("micro-F1", audit["point_estimates"]["micro_f1"], audit["bootstrap"]["micro_f1"]),
        metric_row("samples-F1", audit["point_estimates"]["samples_f1"], audit["bootstrap"]["samples_f1"]),
        metric_row("subset accuracy", audit["point_estimates"]["subset_accuracy"], audit["bootstrap"]["subset_accuracy"]),
        metric_row("hamming loss", audit["point_estimates"]["hamming_loss"], audit["bootstrap"]["hamming_loss"]),
    ]

    weak_label_rows = (
        label_diag[
            (label_diag["model"] == "my_tourxlm_r_ml")
            & (label_diag["split"].isin(["test", "natural_audit"]))
            & (label_diag["label"].isin(["other", "location_access"]))
        ][["split", "label", "precision", "recall", "f1", "support", "pred_count"]]
        .round(4)
        .astype(str)
        .values.tolist()
    )

    language_rows = (
        lang_delta[["split", "lang_group_final", "n_my", "macro_f1_my", "macro_f1_xlmr", "macro_f1_delta_my_minus_xlmr"]]
        .round(4)
        .astype(str)
        .values.tolist()
    )

    domain_rows = (
        domain_delta[["split", "domain", "n_my", "macro_f1_my", "macro_f1_xlmr", "macro_f1_delta_my_minus_xlmr"]]
        .round(4)
        .astype(str)
        .values.tolist()
    )

    best_cal = cal_summary[
        (cal_summary["strategy"] == "all_label_coordinate_macro_plus_rules")
        & (cal_summary["split"].isin(["val", "test", "natural_audit"]))
    ][["split", "macro_f1", "micro_f1", "samples_f1", "subset_accuracy", "hamming_loss"]].round(4)
    current_cal = cal_summary[
        (cal_summary["strategy"] == "current")
        & (cal_summary["split"].isin(["val", "test", "natural_audit"]))
    ][["split", "macro_f1", "micro_f1", "samples_f1", "subset_accuracy", "hamming_loss"]].round(4)
    cal_rows = []
    for split in ["val", "test", "natural_audit"]:
        cur = current_cal[current_cal["split"] == split].iloc[0]
        best = best_cal[best_cal["split"] == split].iloc[0]
        cal_rows.append(
            [
                split,
                fmt(float(cur["macro_f1"])),
                fmt(float(best["macro_f1"])),
                fmt(float(best["macro_f1"] - cur["macro_f1"])),
                fmt(float(cur["subset_accuracy"])),
                fmt(float(best["subset_accuracy"])),
            ]
        )

    likert_rows = likert.astype(str).values.tolist()
    task_score_rows = task_scores.astype(str).values.tolist()

    return {
        "test_rows": test_rows,
        "audit_rows": audit_rows,
        "weak_label_rows": weak_label_rows,
        "language_rows": language_rows,
        "domain_rows": domain_rows,
        "cal_rows": cal_rows,
        "likert_rows": likert_rows,
        "task_score_rows": task_score_rows,
        "user": user,
    }


def build_markdown(content: dict) -> str:
    user = content["user"]
    sections: list[str] = []
    sections.append("# P2 Draft: Round 9 Results, Discussion, and Future Work")
    sections.append(
        "This draft is prepared from the current local Round 9 artifacts. It is intended for P2 writing and supervisor review. It should be merged into the final thesis only after the supervisor confirms the final chapter structure."
    )

    sections.append("## Chapter 4 Results")
    sections.append("### 4.9 Round 5 to Round 9 Development")
    sections.append(
        "The complaint topic task was upgraded from a single-label setting to a multi-label setting because many tourism reviews contain more than one complaint issue. Earlier error analysis showed that true multi-label content was a major source of counted model errors. The P2 work therefore changed the task design rather than adding another domain gate. Round 5 introduced the multi-label model. Later rounds repaired targeted held-out labels and tested whether the model remained stronger than the direct XLM-R-ML baseline."
    )
    evolution_rows = [
        ["Round 5", "Initial multi-label extension", "Built MY-TourXLM-R-ML with sigmoid output over seven complaint topics."],
        ["Round 6-8", "Targeted repair and ablations", "Repaired weak held-out labels; tested threshold calibration and label-correlation variants."],
        ["Round 9", "Current main result", "Controlled test macro-F1 becomes statistically stronger than XLM-R-ML; audit macro-F1 remains tied but operational metrics improve."],
    ]
    sections.append(md_table(["Stage", "Role", "Key point"], evolution_rows))

    sections.append("### 4.10 Round 9 Main Test Results")
    sections.append(
        "Round 9 is the current main P2 result. On the controlled test split, MY-TourXLM-R-ML reaches 0.6877 macro-F1, compared with 0.6728 for XLM-R-ML. The paired bootstrap 95% confidence interval for the macro-F1 difference is [0.0030, 0.0263], and the proposed model wins in all five seeds. This is the main statistically secure model claim."
    )
    sections.append(md_table(["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"], content["test_rows"]))
    sections.append(
        "On the natural audit split, macro-F1 remains statistically tied. MY-TourXLM-R-ML reaches 0.6976 macro-F1, while XLM-R-ML reaches 0.6967. The confidence interval crosses zero. However, stricter multi-label operational metrics improve. Subset accuracy increases and hamming loss decreases, both with confidence intervals excluding zero. This means the model better matches complete label sets and makes fewer label-level errors, even though macro-F1 does not significantly increase."
    )
    sections.append(md_table(["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"], content["audit_rows"]))

    sections.append("### 4.11 Diagnostic Analysis")
    sections.append(
        "The audit macro-F1 tie is mainly explained by two labels. The `other` label remains weak because it is a broad residual category. The `location_access` label has very high recall but lower precision, which means the model tends to over-predict access complaints. These patterns are consistent with the earlier moderate inter-annotator agreement result, because the difficult cases often have unclear label boundaries."
    )
    sections.append(md_table(["Split", "Label", "Precision", "Recall", "F1", "Support", "Predicted count"], content["weak_label_rows"]))
    sections.append(
        "The language and domain breakdown also shows that not all improvements are uniform. English and Malay-related test rows improve relative to XLM-R-ML, while Chinese test rows remain weaker. Attraction test rows also remain weaker than restaurant rows. These results point to low-resource language and domain coverage as future work rather than a reason to reject the Round 9 model."
    )
    sections.append(md_table(["Split", "Language", "n", "MY macro-F1", "XLM-R macro-F1", "Delta"], content["language_rows"]))
    sections.append(md_table(["Split", "Domain", "n", "MY macro-F1", "XLM-R macro-F1", "Delta"], content["domain_rows"]))

    sections.append("### 4.12 Decision Rule Calibration Ablation")
    sections.append(
        "Decision-rule calibration was tested as a non-training ablation. Thresholds and rules were selected only on the validation split. The best five-seed mean strategy gives small gains on validation, controlled test, and natural audit. However, it is not deployed in the current Streamlit prototype because the deployed seed 42 checkpoint does not benefit from the calibrated rule. Therefore, calibration is reported as a useful ablation, not as the main result."
    )
    sections.append(md_table(["Split", "Current macro-F1", "Calibrated macro-F1", "Delta", "Current subset accuracy", "Calibrated subset accuracy"], content["cal_rows"]))

    sections.append("### 4.13 Prototype User Study")
    sections.append(
        f"A small prototype user study was conducted for the Round 9 Streamlit system. The consolidated responses include {user['questionnaire_responses']} valid questionnaire records and {user['task_judgements']} review-level task judgements. Because the returned files used different completion patterns, questionnaire records and task judgements are reported separately."
    )
    sections.append(md_table(["Question", "n", "Mean", "Std", "Min", "Max"], content["likert_rows"]))
    sections.append(md_table(["Task metric", "n", "Mean", "Std", "Min", "Max"], content["task_score_rows"]))
    sections.append(
        "Participants rated topic clarity at 4.41 out of 5 and multi-label usefulness at 4.71 out of 5. The willingness-to-use score is 4.53 out of 5. At the task level, the mean model reasonableness score is lower at 3.82 out of 5. This gap is informative. It shows that users value the multi-label prototype, but they still notice prediction errors in difficult cases. The comments mainly request clearer guidance for the `other` label, better no-complaint handling, confidence display, and a severity or sentiment-strength signal."
    )

    sections.append("## Chapter 5 Discussion")
    sections.append("### 5.1 Meaning of the Controlled Test Result")
    sections.append(
        "The controlled test result shows that the domain adapted encoder is useful in the multi-label setting. The gain is not large in absolute size, but it is statistically secure and appears in all five seeds. This matters because earlier single-label comparisons showed only a positive trend. Round 9 therefore strengthens the model claim by using a task formulation that better matches the data."
    )
    sections.append("### 5.2 Why Natural Audit Macro-F1 Remains Tied")
    sections.append(
        "The natural audit split is harder because it reflects a more natural distribution. The audit macro-F1 tie should not be hidden. It should be reported directly. The most likely causes are label boundary noise, low support for some labels, and distribution shift across language and domain. The `other` and `location_access` labels are the clearest examples. The model can improve complete label matching while still having class-level precision and recall imbalance."
    )
    sections.append("### 5.3 Why Operational Multi-label Metrics Matter")
    sections.append(
        "In a tourism management setting, exact complaint topic combinations are useful. A manager needs to know whether a review is only about food or about food and value at the same time. Subset accuracy and hamming loss therefore provide practical evidence that macro-F1 alone does not capture. Round 9 improves these metrics on both controlled test and natural audit. This supports the applied value of the prototype."
    )
    sections.append("### 5.4 User Study Interpretation")
    sections.append(
        "The user study supports the software engineering value of the system. Participants found the multi-label output useful and generally easy to understand. At the same time, their task-level scores show that the model still makes visible mistakes. This is a useful result for P2 because it connects model evaluation with prototype design. Future work should not only chase macro-F1. It should also improve label explanations, no-complaint handling, confidence display, and severity signals."
    )
    sections.append("### 5.5 Why Further Training Should Pause")
    sections.append(
        "Further training on the current audit set should not be done. The current audit split has already been used for final evaluation and diagnosis. Training or tuning directly on it would risk leakage. If stronger audit generalisation is needed, the correct next step is to collect a new independent audit-like sample from different businesses or a later time period."
    )

    sections.append("## Chapter 6 Conclusion and Future Work")
    sections.append("### 6.1 Conclusion")
    sections.append(
        "This P2 stage upgrades the thesis from a single-label complaint classifier to a multi-label tourism complaint analysis system. Round 9 provides the main model result. MY-TourXLM-R-ML significantly outperforms XLM-R-ML on controlled test macro-F1, and it improves operational multi-label quality on natural audit data. The prototype user study adds early evidence that users find the multi-label output useful for service monitoring."
    )
    sections.append("### 6.2 Contributions")
    contribution_rows = [
        ["Data", "Round 9 repairs targeted held-out weak labels and improves the multi-label evaluation benchmark."],
        ["Model", "MY-TourXLM-R-ML uses the Malaysian tourism adapted encoder with a sigmoid multi-label head."],
        ["Evaluation", "The study uses five seeds, paired bootstrap confidence intervals, diagnostics, calibration ablation, and user study evidence."],
        ["Prototype", "The Streamlit system is connected to the Round 9 model and evaluated with user feedback."],
    ]
    sections.append(md_table(["Area", "Contribution"], contribution_rows))
    sections.append("### 6.3 Future Work")
    future_rows = [
        ["New audit-like set", "Collect new independent reviews instead of reusing the current audit set for training."],
        ["Label refinement", "Split or clarify the `other` label and add stronger negative examples for `location_access`."],
        ["Low-resource coverage", "Collect more Chinese, Malay-related, attraction, and hotel examples."],
        ["Interface improvement", "Add confidence display, severity score, and clearer label explanations."],
        ["Larger user study", "Test the prototype with more tourism managers and service operators."],
    ]
    sections.append(md_table(["Direction", "Action"], future_rows))

    return "\n\n".join(sections) + "\n"


def build_docx(markdown_text: str, content: dict) -> None:
    document = Document()
    styles = document.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"].font.size = Pt(12)
    for style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[style_name].font.name = "Times New Roman"

    section = document.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    title = document.add_heading("P2 Draft: Round 9 Results, Discussion, and Future Work", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    document.add_paragraph("Generated from local Round 9 artifacts on 2026-05-16.")

    def h(text: str, level: int) -> None:
        document.add_heading(text, level=level)

    h("Chapter 4 Results", 1)
    h("4.9 Round 5 to Round 9 Development", 2)
    add_paragraphs(document, "The complaint topic task was upgraded from a single-label setting to a multi-label setting because many tourism reviews contain more than one complaint issue. Earlier error analysis showed that true multi-label content was a major source of counted model errors. The P2 work therefore changed the task design rather than adding another domain gate.")
    add_table(
        document,
        ["Stage", "Role", "Key point"],
        [
            ["Round 5", "Initial multi-label extension", "Built MY-TourXLM-R-ML with sigmoid output over seven complaint topics."],
            ["Round 6-8", "Targeted repair and ablations", "Repaired weak held-out labels; tested threshold calibration and label-correlation variants."],
            ["Round 9", "Current main result", "Controlled test macro-F1 becomes statistically stronger than XLM-R-ML; audit macro-F1 remains tied but operational metrics improve."],
        ],
    )
    h("4.10 Round 9 Main Test Results", 2)
    add_paragraphs(document, "Round 9 is the current main P2 result. On the controlled test split, MY-TourXLM-R-ML reaches 0.6877 macro-F1, compared with 0.6728 for XLM-R-ML. The paired bootstrap 95% confidence interval for the macro-F1 difference is [0.0030, 0.0263], and the proposed model wins in all five seeds.")
    add_table(document, ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"], content["test_rows"])
    add_paragraphs(document, "On the natural audit split, macro-F1 remains statistically tied. However, stricter multi-label operational metrics improve. Subset accuracy increases and hamming loss decreases, both with confidence intervals excluding zero.")
    add_table(document, ["Metric", "XLM-R-ML", "MY-TourXLM-R-ML", "Delta", "95% CI"], content["audit_rows"])
    h("4.11 Diagnostic Analysis", 2)
    add_paragraphs(document, "The audit macro-F1 tie is mainly explained by two labels. The `other` label remains weak because it is a broad residual category. The `location_access` label has very high recall but lower precision, which means the model tends to over-predict access complaints.")
    add_table(document, ["Split", "Label", "Precision", "Recall", "F1", "Support", "Predicted count"], content["weak_label_rows"])
    add_table(document, ["Split", "Language", "n", "MY macro-F1", "XLM-R macro-F1", "Delta"], content["language_rows"])
    add_table(document, ["Split", "Domain", "n", "MY macro-F1", "XLM-R macro-F1", "Delta"], content["domain_rows"])
    h("4.12 Decision Rule Calibration Ablation", 2)
    add_paragraphs(document, "Decision-rule calibration was tested as a non-training ablation. Thresholds and rules were selected only on the validation split. It is reported as an ablation, not as the deployed model.")
    add_table(document, ["Split", "Current macro-F1", "Calibrated macro-F1", "Delta", "Current subset accuracy", "Calibrated subset accuracy"], content["cal_rows"])
    h("4.13 Prototype User Study", 2)
    user = content["user"]
    add_paragraphs(document, f"A small prototype user study was conducted for the Round 9 Streamlit system. The consolidated responses include {user['questionnaire_responses']} valid questionnaire records and {user['task_judgements']} review-level task judgements. Because the returned files used different completion patterns, questionnaire records and task judgements are reported separately.")
    add_table(document, ["Question", "n", "Mean", "Std", "Min", "Max"], content["likert_rows"])
    add_table(document, ["Task metric", "n", "Mean", "Std", "Min", "Max"], content["task_score_rows"])
    add_paragraphs(document, "Participants rated topic clarity at 4.41 out of 5 and multi-label usefulness at 4.71 out of 5. The willingness-to-use score is 4.53 out of 5. At the task level, the mean model reasonableness score is lower at 3.82 out of 5.")

    h("Chapter 5 Discussion", 1)
    for title, body in [
        ("5.1 Meaning of the Controlled Test Result", "The controlled test result shows that the domain adapted encoder is useful in the multi-label setting. The gain is not large in absolute size, but it is statistically secure and appears in all five seeds."),
        ("5.2 Why Natural Audit Macro-F1 Remains Tied", "The natural audit split is harder because it reflects a more natural distribution. The audit macro-F1 tie should not be hidden. The most likely causes are label boundary noise, low support for some labels, and distribution shift across language and domain."),
        ("5.3 Why Operational Multi-label Metrics Matter", "In a tourism management setting, exact complaint topic combinations are useful. Subset accuracy and hamming loss provide practical evidence that macro-F1 alone does not capture."),
        ("5.4 User Study Interpretation", "The user study supports the software engineering value of the system. Participants found the multi-label output useful and generally easy to understand, but task-level scores show that difficult prediction cases remain visible."),
        ("5.5 Why Further Training Should Pause", "Further training on the current audit set should not be done. Training or tuning directly on it would risk leakage. If stronger audit generalisation is needed, the correct next step is to collect a new independent audit-like sample."),
    ]:
        h(title, 2)
        add_paragraphs(document, body)

    h("Chapter 6 Conclusion and Future Work", 1)
    h("6.1 Conclusion", 2)
    add_paragraphs(document, "This P2 stage upgrades the thesis from a single-label complaint classifier to a multi-label tourism complaint analysis system. Round 9 provides the main model result. MY-TourXLM-R-ML significantly outperforms XLM-R-ML on controlled test macro-F1, and it improves operational multi-label quality on natural audit data.")
    h("6.2 Contributions", 2)
    add_table(
        document,
        ["Area", "Contribution"],
        [
            ["Data", "Round 9 repairs targeted held-out weak labels and improves the multi-label evaluation benchmark."],
            ["Model", "MY-TourXLM-R-ML uses the Malaysian tourism adapted encoder with a sigmoid multi-label head."],
            ["Evaluation", "The study uses five seeds, paired bootstrap confidence intervals, diagnostics, calibration ablation, and user study evidence."],
            ["Prototype", "The Streamlit system is connected to the Round 9 model and evaluated with user feedback."],
        ],
    )
    h("6.3 Future Work", 2)
    add_table(
        document,
        ["Direction", "Action"],
        [
            ["New audit-like set", "Collect new independent reviews instead of reusing the current audit set for training."],
            ["Label refinement", "Split or clarify the `other` label and add stronger negative examples for `location_access`."],
            ["Low-resource coverage", "Collect more Chinese, Malay-related, attraction, and hotel examples."],
            ["Interface improvement", "Add confidence display, severity score, and clearer label explanations."],
            ["Larger user study", "Test the prototype with more tourism managers and service operators."],
        ],
    )

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUT_DOCX)


def main() -> None:
    content = build_content()
    markdown = build_markdown(content)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(markdown, encoding="utf-8")
    build_docx(markdown, content)
    print(f"created {OUT_MD}")
    print(f"created {OUT_DOCX}")


if __name__ == "__main__":
    main()
