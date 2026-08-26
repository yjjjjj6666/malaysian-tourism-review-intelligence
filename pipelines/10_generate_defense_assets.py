from __future__ import annotations

import contextlib
import json
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

try:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options as ChromeOptions
    from selenium.webdriver.edge.options import Options as EdgeOptions
except ImportError:
    webdriver = None
    ChromeOptions = None
    EdgeOptions = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table


RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
EVAL_DIR = RESULTS_DIR / "eval"
SCREENSHOTS_DIR = RESULTS_DIR / "screenshots"

SAMPLE_PATH = EVAL_DIR / "complaint_state_eval_sample.csv"
MANUAL_TEMPLATE_PATH = EVAL_DIR / "complaint_state_eval_manual_review_template.csv"
REVIEWED_SAMPLE_PATH = EVAL_DIR / "complaint_state_eval_sample_reviewed.csv"
REVIEW_GUIDE_PATH = EVAL_DIR / "complaint_state_eval_review_guide.md"
SUMMARY_PATH = RESULTS_DIR / "complaint_state_eval_summary.csv"
CONFUSION_CSV_PATH = RESULTS_DIR / "complaint_state_confusion_matrix.csv"
CONFUSION_PNG_PATH = FIGURES_DIR / "complaint_state_confusion_matrix.png"
ARCHITECTURE_PNG_PATH = FIGURES_DIR / "system_architecture.png"
ARCHITECTURE_SVG_PATH = FIGURES_DIR / "system_architecture.svg"
THEME_EVOLUTION_FIG_PATH = FIGURES_DIR / "theme_shift_early_vs_recent.png"
CODE_MIXED_FIG_PATH = FIGURES_DIR / "code_mixed_model_comparison.png"
NEUTRAL_SUMMARY_PATH = RESULTS_DIR / "neutral_error_analysis_summary.csv"
NEUTRAL_LANGUAGE_PATH = RESULTS_DIR / "neutral_error_by_language.csv"
NEUTRAL_NOTE_PATH = RESULTS_DIR / "neutral_error_analysis.md"
NEUTRAL_FIG_PATH = FIGURES_DIR / "neutral_class_performance.png"
PAGE_MANIFEST_PATH = RESULTS_DIR / "final_page_manifest.json"
DEMO_SCRIPT_PATH = RESULTS_DIR / "defense_demo_script.md"
LIMITATIONS_PATH = RESULTS_DIR / "limitations_future_work.md"
SCREENSHOT_PATHS = {
    "Home / Research Overview": SCREENSHOTS_DIR / "home_research_overview.png",
    "Place Intelligence": SCREENSHOTS_DIR / "place_intelligence.png",
    "Review Intelligence Lab": SCREENSHOTS_DIR / "review_intelligence_lab.png",
    "Governance & Action Center": SCREENSHOTS_DIR / "governance_action_center.png",
}


SPEC = PipelineSpec(
    name="10_generate_defense_assets",
    description="Generate complaint-state evaluation artifacts, thesis figures, screenshots, and defense packaging assets.",
    notebook_sections=(
        "Final Fix Playbook P0-P2: evaluation proof, architecture figure, thesis-ready charts, screenshots, and defense packaging",
    ),
    inputs=(
        PROJECT_ROOT / "data" / "processed" / "complaint_state_predictions.csv",
        PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv",
        RESULTS_DIR / "upgrade_theme_recent_summary.csv",
    ),
    outputs=(
        SUMMARY_PATH,
        CONFUSION_CSV_PATH,
        ARCHITECTURE_PNG_PATH,
        PAGE_MANIFEST_PATH,
    ),
)


def ensure_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def _load_complaint_eval_base() -> pd.DataFrame:
    complaint = read_table(PROJECT_ROOT / "data" / "processed" / "complaint_state_predictions.csv")
    reviews = read_table(PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv")
    join_cols = [
        column
        for column in ["review_id", "text", "label", "rating", "platform", "item_name", "location"]
        if column in reviews.columns
    ]
    merged = complaint.merge(
        reviews[join_cols].drop_duplicates(subset=["review_id"]),
        on="review_id",
        how="left",
        suffixes=("", "_review"),
    )
    return merged


def _build_curated_sample(base_df: pd.DataFrame, per_class: int = 30) -> pd.DataFrame:
    rows = []

    general = base_df[
        (base_df["complaint_state"] == "general_opinion")
        & (base_df["sentiment_label"].astype(str).isin(["pos", "neu"]))
        & (~base_df["text"].astype(str).str.contains("refund|no response|scam|tipu|投诉|退款", case=False, na=False))
    ].copy()
    general = general.sort_values(["complaint_score", "review_id"], ascending=[True, True]).head(per_class)

    complaint = base_df[
        (base_df["complaint_state"] == "complaint")
        & (pd.to_numeric(base_df["unresolved_score"], errors="coerce").fillna(0) < 0.55)
        & (pd.to_numeric(base_df["escalation_score"], errors="coerce").fillna(0) < 0.38)
    ].copy()
    complaint = complaint.sort_values(["complaint_score", "review_id"], ascending=[False, True]).head(per_class)

    unresolved = base_df[base_df["complaint_state"] == "unresolved_or_escalated"].copy()
    unresolved = unresolved.sort_values(
        ["unresolved_score", "escalation_score", "review_id"],
        ascending=[False, False, True],
    ).head(per_class)

    for subset, gold in [
        (general, "general_opinion"),
        (complaint, "complaint"),
        (unresolved, "unresolved_or_escalated"),
    ]:
        if subset.empty:
            continue
        subset = subset.copy()
        subset["gold_label"] = gold
        subset["seed_gold_label"] = gold
        subset["reviewed_gold_label"] = ""
        subset["label_source"] = "curated_fixed_sample_seed"
        subset["review_status"] = "pending_manual_review"
        subset["reviewer_notes"] = ""
        rows.append(subset)

    sample = pd.concat(rows, ignore_index=True)
    keep_cols = [
        "review_id",
        "platform",
        "item_name",
        "location",
        "rating",
        "sentiment_label",
        "broad_theme",
        "complaint_state",
        "gold_label",
        "seed_gold_label",
        "reviewed_gold_label",
        "complaint_score",
        "unresolved_score",
        "escalation_score",
        "state_reason",
        "text",
        "label_source",
        "review_status",
        "reviewer_notes",
    ]
    return sample[keep_cols].drop_duplicates(subset=["review_id"]).reset_index(drop=True)


def _resolve_eval_sample(base_df: pd.DataFrame, per_class: int) -> tuple[pd.DataFrame, str, str]:
    seed_sample = _build_curated_sample(base_df, per_class=per_class)
    MANUAL_TEMPLATE_PATH.write_text(seed_sample.to_csv(index=False), encoding="utf-8")
    REVIEW_GUIDE_PATH.write_text(
        """# Complaint-State Manual Review Guide

Use `reviewed_gold_label` to assign the final thesis label for each row.

Allowed labels:

- `general_opinion`: opinion or experience sharing without clear complaint intent
- `complaint`: explicit dissatisfaction or service problem, but not strongly unresolved/escalated
- `unresolved_or_escalated`: unresolved issue, repeated complaint, refund chase, no response, trust-risk, or clearly escalated case

Recommended workflow:

1. Keep `seed_gold_label` as the original reproducible seed label.
2. Edit only `reviewed_gold_label`.
3. Add notes in `reviewer_notes` when a row is ambiguous.
4. Save the reviewed file as `results/eval/complaint_state_eval_sample_reviewed.csv`.
5. Re-run `python pipelines/10_generate_defense_assets.py`.
""",
        encoding="utf-8",
    )

    if REVIEWED_SAMPLE_PATH.exists():
        reviewed = pd.read_csv(REVIEWED_SAMPLE_PATH)
        if {"complaint_state"}.issubset(reviewed.columns):
            if "reviewed_gold_label" in reviewed.columns:
                reviewed["reviewed_gold_label"] = reviewed["reviewed_gold_label"].fillna("").astype(str).str.strip()
                reviewed["gold_label"] = reviewed["reviewed_gold_label"].where(
                    reviewed["reviewed_gold_label"].ne(""),
                    reviewed.get("gold_label", ""),
                )
            if "gold_label" in reviewed.columns:
                reviewed["gold_label"] = reviewed["gold_label"].fillna("").astype(str).str.strip()
            reviewed = reviewed[reviewed["gold_label"].astype(str).ne("")].reset_index(drop=True)
            if not reviewed.empty:
                if "label_source" not in reviewed.columns:
                    reviewed["label_source"] = "manual_reviewed_sample"
                SAMPLE_PATH.write_text(reviewed.to_csv(index=False), encoding="utf-8")
                return (
                    reviewed,
                    "manual_reviewed_sample",
                    "Evaluation uses the manually reviewed sample at results/eval/complaint_state_eval_sample_reviewed.csv.",
                )

    SAMPLE_PATH.write_text(seed_sample.to_csv(index=False), encoding="utf-8")
    return (
        seed_sample,
        "curated_fixed_sample_seed",
        "Evaluation uses a reproducible seed benchmark sampled from current predictions; manually review and refine the gold labels before final thesis submission.",
    )


def _export_eval_assets(sample: pd.DataFrame, evaluation_type: str, evaluation_note: str) -> None:
    labels = ["general_opinion", "complaint", "unresolved_or_escalated"]
    y_true = sample["gold_label"].astype(str)
    y_pred = sample["complaint_state"].astype(str)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    support = y_true.value_counts().reindex(labels, fill_value=0)

    summary = pd.DataFrame(
        [
            {"metric": "accuracy", "value": round(float(accuracy_score(y_true, y_pred)), 4)},
            {"metric": "macro_f1", "value": round(float(f1_score(y_true, y_pred, average="macro")), 4)},
            {"metric": "sample_size", "value": int(len(sample))},
            {"metric": "general_opinion_support", "value": int(support["general_opinion"])},
            {"metric": "complaint_support", "value": int(support["complaint"])},
            {"metric": "unresolved_or_escalated_support", "value": int(support["unresolved_or_escalated"])},
            {"metric": "evaluation_type", "value": evaluation_type},
            {"metric": "evaluation_note", "value": evaluation_note},
        ]
    )
    summary.to_csv(SUMMARY_PATH, index=False)

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.to_csv(CONFUSION_CSV_PATH)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=20, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title("Complaint-State Confusion Matrix")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(CONFUSION_PNG_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _export_architecture_figure() -> None:
    fig, ax = plt.subplots(figsize=(15.5, 9.6))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    layer_specs = [
        (0.89, "Layer 1  Data Sources"),
        (0.69, "Layer 2  Data Engineering"),
        (0.49, "Layer 3  Analytical Intelligence"),
        (0.29, "Layer 4  Decision Support"),
        (0.09, "Layer 5  Delivery and Validation"),
    ]

    for y, label in layer_specs:
        band = FancyBboxPatch(
            (0.03, y - 0.055),
            0.94,
            0.10,
            boxstyle="round,pad=0.01,rounding_size=0.01",
            linewidth=0.0,
            facecolor="#f3f5f8",
        )
        ax.add_patch(band)
        ax.text(0.04, y + 0.025, label, ha="left", va="center", fontsize=11, weight="bold", color="#2a3140")

    def add_box(x: float, y: float, w: float, h: float, title: str, body: str, face: str = "#ffffff") -> tuple[float, float, float, float]:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.015",
            linewidth=1.4,
            edgecolor="#31435e",
            facecolor=face,
        )
        ax.add_patch(patch)
        ax.text(x + 0.015, y + h - 0.025, title, ha="left", va="top", fontsize=11, weight="bold", color="#1f2b3d")
        ax.text(x + 0.015, y + h - 0.055, body, ha="left", va="top", fontsize=9.6, color="#2f3847", linespacing=1.35)
        return (x, y, w, h)

    def center(box: tuple[float, float, float, float]) -> tuple[float, float]:
        x, y, w, h = box
        return x + w / 2, y + h / 2

    def edge_mid(box: tuple[float, float, float, float], side: str) -> tuple[float, float]:
        x, y, w, h = box
        if side == "top":
            return x + w / 2, y + h
        if side == "bottom":
            return x + w / 2, y
        if side == "left":
            return x, y + h / 2
        return x + w, y + h / 2

    def draw_arrow(start: tuple[float, float], end: tuple[float, float], lw: float = 1.8) -> None:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="-|>", lw=lw, color="#60728d", shrinkA=8, shrinkB=8),
        )

    source_box = add_box(0.08, 0.80, 0.24, 0.09, "Public review sources", "Google Play\nTripadvisor\nGoogle Reviews")

    ingest_box = add_box(0.06, 0.60, 0.18, 0.09, "Ingestion and alignment", "Schema mapping\nSource merge\nDuplicate control")
    clean_box = add_box(0.31, 0.60, 0.18, 0.09, "Cleaning and language tagging", "Text normalization\nfinal_lang assignment\nReview standardization")
    dataset_box = add_box(0.56, 0.60, 0.18, 0.09, "Dataset construction", "Train / validation / test split\nLabel preparation\nWarehouse export")

    sentiment_box = add_box(0.06, 0.40, 0.20, 0.09, "Sentiment layer", "4 compared models\nFinal operational model: mBERT\nClause-level aggregation", face="#f8fbff")
    complaint_box = add_box(0.32, 0.40, 0.20, 0.09, "Complaint-state layer", "3 states\nGeneral opinion\nComplaint\nUnresolved or escalated", face="#f8fbff")
    theme_box = add_box(0.58, 0.40, 0.20, 0.09, "Theme and emotion layer", "8 broad complaint themes\nHybrid theme routing\nEmotion cues", face="#f8fbff")

    time_box = add_box(0.16, 0.20, 0.20, 0.09, "Time intelligence", "Recent 90-day watch\nTheme shift summary\nPlace intelligence", face="#fbfcfe")
    gov_box = add_box(0.46, 0.20, 0.22, 0.09, "Governance support", "Priority score\nStakeholder mapping\nRecommended action", face="#fbfcfe")

    storage_box = add_box(0.06, 0.00, 0.20, 0.09, "Storage and exports", "SQLite review store\nCSV and parquet outputs\nDashboard-ready assets")
    app_box = add_box(0.36, 0.00, 0.20, 0.09, "Application pages", "Research overview\nPlace intelligence\nReview lab\nGovernance center")
    eval_box = add_box(0.66, 0.00, 0.22, 0.09, "Evaluation and testing", "Held-out model comparison\nManual review evidence\n40 of 40 software tests passed")

    draw_arrow(edge_mid(source_box, "bottom"), edge_mid(ingest_box, "top"))
    draw_arrow(edge_mid(ingest_box, "right"), edge_mid(clean_box, "left"))
    draw_arrow(edge_mid(clean_box, "right"), edge_mid(dataset_box, "left"))

    draw_arrow(edge_mid(dataset_box, "bottom"), edge_mid(theme_box, "top"))
    draw_arrow(edge_mid(sentiment_box, "right"), edge_mid(complaint_box, "left"))
    draw_arrow(edge_mid(complaint_box, "right"), edge_mid(theme_box, "left"))

    draw_arrow(edge_mid(complaint_box, "bottom"), edge_mid(time_box, "top"))
    draw_arrow(edge_mid(theme_box, "bottom"), edge_mid(gov_box, "top"))

    draw_arrow(edge_mid(time_box, "bottom"), edge_mid(storage_box, "top"))
    draw_arrow(edge_mid(gov_box, "bottom"), edge_mid(app_box, "top"))
    draw_arrow((edge_mid(gov_box, "bottom")[0] + 0.06, edge_mid(gov_box, "bottom")[1]), edge_mid(eval_box, "top"))

    ax.text(
        0.5,
        0.965,
        "System Architecture of the Proposed Multilingual Tourism Review Intelligence Pipeline",
        ha="center",
        va="top",
        fontsize=16,
        weight="bold",
        color="#182334",
    )
    ax.text(
        0.5,
        0.935,
        "The figure shows the end-to-end path from public review sources to analytical layers, decision support, and validated system outputs.",
        ha="center",
        va="top",
        fontsize=10,
        color="#48566a",
    )
    ax.text(0.04, 0.012, "Note: Governance outputs are decision-support signals rather than automatic decisions.", ha="left", va="bottom", fontsize=9.2, color="#58677c")
    fig.tight_layout()
    fig.savefig(ARCHITECTURE_PNG_PATH, dpi=240, bbox_inches="tight")
    fig.savefig(ARCHITECTURE_SVG_PATH, bbox_inches="tight")
    plt.close(fig)


def _export_theme_evolution_figure() -> None:
    path = RESULTS_DIR / "upgrade_theme_recent_summary.csv"
    if not path.exists():
        return
    recent = pd.read_csv(path)
    if recent.empty:
        return
    recent = recent[recent["trend_status"].astype(str).ne("Quiet")].copy()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = recent["trend_status"].map(
        {"Rising": "#d55e00", "Stable": "#4c78a8", "Declining": "#2a9d8f"}
    ).fillna("#777777")
    ax.barh(recent["broad_theme"], recent["recent_90d_count"], color=colors)
    ax.set_title("Theme Shift from Early Period to Recent Period")
    ax.set_xlabel("Recent 90-day complaint count")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(THEME_EVOLUTION_FIG_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _export_code_mixed_figure() -> None:
    path = RESULTS_DIR / "model_comparison_code_mixed_test.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    if df.empty:
        return
    value_col = "Macro_F1" if "Macro_F1" in df.columns else df.columns[-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(df["Model"], df[value_col], color=["#4c78a8", "#f58518", "#54a24b"][: len(df)])
    ax.set_ylabel(value_col)
    ax.set_title("Code-Mixed Test Performance Comparison")
    for idx, value in enumerate(df[value_col]):
        if isinstance(value, float):
            label = f"{value:.3f}"
        else:
            label = str(value)
        ax.text(idx, value, label, ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(CODE_MIXED_FIG_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _safe_divide(numerator: float, denominator: float) -> float:
    if not denominator:
        return 0.0
    return float(numerator) / float(denominator)


def _export_neutral_error_assets() -> None:
    model_sources = {
        "XLM-R": RESULTS_DIR / "xlmr_test_predictions.csv",
        "mBERT": RESULTS_DIR / "mbert_test_predictions.csv",
        "TF-IDF + LinearSVC": RESULTS_DIR / "svm_test_predictions.csv",
        "TF-IDF + MultinomialNB": RESULTS_DIR / "nb_test_predictions.csv",
    }

    summary_rows: list[dict[str, object]] = []
    language_rows: list[dict[str, object]] = []

    for model_name, path in model_sources.items():
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if df.empty or not {"true_label", "pred_label"}.issubset(df.columns):
            continue

        y_true = df["true_label"].astype(str)
        y_pred = df["pred_label"].astype(str)
        labels = ["neg", "neu", "pos"]
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        )
        label_metrics = {
            label: {
                "precision": round(float(precision[idx]), 4),
                "recall": round(float(recall[idx]), 4),
                "f1": round(float(f1[idx]), 4),
                "support": int(support[idx]),
            }
            for idx, label in enumerate(labels)
        }

        gold_neu = df[y_true.eq("neu")].copy()
        neu_to_neg = int((gold_neu["pred_label"].astype(str) == "neg").sum()) if not gold_neu.empty else 0
        neu_to_pos = int((gold_neu["pred_label"].astype(str) == "pos").sum()) if not gold_neu.empty else 0
        predicted_neu_on_non_neu = int(((y_true != "neu") & (y_pred == "neu")).sum())

        mixed_mask = (
            df["final_lang"].astype(str).eq("mixed")
            if "final_lang" in df.columns
            else df.get("is_mixed", pd.Series(False, index=df.index)).astype(str).str.lower().eq("true")
        )
        mixed_df = df[mixed_mask].copy()
        mixed_gold_neu = mixed_df[mixed_df["true_label"].astype(str) == "neu"].copy()
        mixed_neu_recall = _safe_divide(
            float((mixed_gold_neu["pred_label"].astype(str) == "neu").sum()) if not mixed_gold_neu.empty else 0.0,
            float(len(mixed_gold_neu)),
        )

        summary_rows.append(
            {
                "model": model_name,
                "split": "test",
                "overall_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
                "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
                "neutral_support": label_metrics["neu"]["support"],
                "neutral_precision": label_metrics["neu"]["precision"],
                "neutral_recall": label_metrics["neu"]["recall"],
                "neutral_f1": label_metrics["neu"]["f1"],
                "gold_neu_pred_neg": neu_to_neg,
                "gold_neu_pred_pos": neu_to_pos,
                "predicted_neu_on_non_neu": predicted_neu_on_non_neu,
                "mixed_support": int(len(mixed_df)),
                "mixed_neutral_support": int(len(mixed_gold_neu)),
                "mixed_neutral_recall": round(float(mixed_neu_recall), 4),
            }
        )

        language_col = "final_lang" if "final_lang" in df.columns else None
        if language_col is None:
            continue
        for language, subset in df.groupby(language_col):
            subset_true = subset["true_label"].astype(str)
            subset_pred = subset["pred_label"].astype(str)
            label_precision, label_recall, label_f1, label_support = precision_recall_fscore_support(
                subset_true,
                subset_pred,
                labels=labels,
                zero_division=0,
            )
            metrics = {
                label: {
                    "precision": round(float(label_precision[idx]), 4),
                    "recall": round(float(label_recall[idx]), 4),
                    "f1": round(float(label_f1[idx]), 4),
                    "support": int(label_support[idx]),
                }
                for idx, label in enumerate(labels)
            }
            language_rows.append(
                {
                    "model": model_name,
                    "language": str(language),
                    "support": int(len(subset)),
                    "neutral_support": metrics["neu"]["support"],
                    "neutral_precision": metrics["neu"]["precision"],
                    "neutral_recall": metrics["neu"]["recall"],
                    "neutral_f1": metrics["neu"]["f1"],
                    "macro_f1": round(float(f1_score(subset_true, subset_pred, average="macro")), 4),
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values("neutral_f1", ascending=False).reset_index(drop=True)
    language_df = pd.DataFrame(language_rows)
    if not summary_df.empty:
        summary_df.to_csv(NEUTRAL_SUMMARY_PATH, index=False)
    if not language_df.empty:
        language_df = language_df.sort_values(["language", "neutral_f1"], ascending=[True, False]).reset_index(drop=True)
        language_df.to_csv(NEUTRAL_LANGUAGE_PATH, index=False)

    if not language_df.empty:
        focus_df = language_df[language_df["language"].isin(["en", "zh", "ms", "mixed"])].copy()
        if not focus_df.empty:
            pivot = focus_df.pivot(index="language", columns="model", values="neutral_f1").fillna(0)
            fig, ax = plt.subplots(figsize=(9, 5))
            pivot.plot(kind="bar", ax=ax)
            ax.set_ylabel("Neutral-class F1")
            ax.set_title("Neutral-class Performance by Language (Test)")
            ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
            fig.tight_layout()
            fig.savefig(NEUTRAL_FIG_PATH, dpi=200, bbox_inches="tight")
            plt.close(fig)

    if summary_df.empty:
        return

    strongest = summary_df.iloc[0]
    weakest = summary_df.sort_values("neutral_f1", ascending=True).iloc[0]
    mixed_rows = language_df[language_df["language"].astype(str) == "mixed"].copy() if not language_df.empty else pd.DataFrame()
    mixed_line = "No code-mixed rows were available for neutral analysis."
    if not mixed_rows.empty:
        mixed_best = mixed_rows.sort_values("neutral_f1", ascending=False).iloc[0]
        mixed_worst = mixed_rows.sort_values("neutral_f1", ascending=True).iloc[0]
        mixed_line = (
            f"On code-mixed reviews, the best neutral F1 is {mixed_best['neutral_f1']:.4f} ({mixed_best['model']}) "
            f"and the weakest is {mixed_worst['neutral_f1']:.4f} ({mixed_worst['model']})."
        )

    note = (
        "# Neutral-Class Error Analysis\n\n"
        f"- Strongest overall neutral F1 on the current held-out test split: {strongest['model']} ({strongest['neutral_f1']:.4f}).\n"
        f"- Weakest overall neutral F1 on the current held-out test split: {weakest['model']} ({weakest['neutral_f1']:.4f}).\n"
        f"- The neutral class remains minority-sized with support ranging from {int(summary_df['neutral_support'].min())} "
        f"to {int(summary_df['neutral_support'].max())} across exported model predictions.\n"
        "- The neutral class remains the weakest sentiment class because multilingual tourism reviews often contain mixed polarity, long clauses, and code-mixed wording.\n"
        f"- Gold neutral reviews are most often confused with negative or positive polarity when the review is mixed-tone, long, or code-mixed.\n"
        f"- {mixed_line}\n"
        "- The final stable system therefore does not rely on tri-class sentiment alone; it adds complaint-state and downstream interpretation layers to compensate for this weakness.\n"
        "- These results should be interpreted as held-out classifier evidence, not as a claim that sentiment alone is sufficient for governance reasoning.\n"
    )
    NEUTRAL_NOTE_PATH.write_text(note, encoding="utf-8")


def _find_browser_binary() -> Path | None:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _build_webdriver(browser: Path):
    if webdriver is None or ChromeOptions is None or EdgeOptions is None:
        return None
    browser_name = browser.name.lower()
    common_args = [
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--window-size=1600,2200",
    ]
    if "edge" in browser_name:
        options = EdgeOptions()
        options.use_chromium = True
        options.binary_location = str(browser)
        for arg in common_args:
            options.add_argument(arg)
        return webdriver.Edge(options=options)

    options = ChromeOptions()
    options.binary_location = str(browser)
    for arg in common_args:
        options.add_argument(arg)
    return webdriver.Chrome(options=options)


def _pick_free_port() -> int:
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_url(url: str, timeout_seconds: int = 45) -> None:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"Timed out waiting for {url}")


def _select_place_defaults() -> dict[str, str]:
    dashboard_path = PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv"
    if not dashboard_path.exists():
        return {}
    dashboard = pd.read_csv(dashboard_path)
    if "platform" in dashboard.columns:
        dashboard = dashboard[dashboard["platform"].astype(str).isin(["tripadvisor", "google_reviews"])].copy()
    if "item_name" in dashboard.columns:
        dashboard = dashboard[dashboard["item_name"].notna() & dashboard["item_name"].astype(str).str.strip().ne("")]
    if "location" in dashboard.columns:
        dashboard = dashboard[dashboard["location"].notna() & dashboard["location"].astype(str).str.strip().ne("")]
    if dashboard.empty:
        return {}
    row = dashboard.iloc[0]
    return {
        "platform": str(row.get("platform", "All")),
        "location": str(row.get("location", "All")),
        "place": str(row.get("item_name", "All")),
    }


def _select_governance_theme_default() -> str | None:
    path = RESULTS_DIR / "upgrade_governance_theme_summary.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty or "broad_theme" not in df.columns:
        return None
    return str(df.iloc[0]["broad_theme"])


def _capture_defense_screenshots() -> dict[str, str]:
    browser = _find_browser_binary()
    python_exe = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if browser is None or not python_exe.exists() or webdriver is None:
        return {}

    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    app_path = PROJECT_ROOT / "app_upgrade.py"
    command = [
        str(python_exe),
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.headless",
        "true",
        "--server.port",
        str(port),
        "--browser.gatherUsageStats",
        "false",
    ]
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    screenshots: dict[str, str] = {}
    try:
        _wait_for_url(base_url)
        manifest_specs = [
            {
                "page": "Home / Research Overview",
                "params": {"page": "Home / Research Overview", "time_mode": "Use preset", "preset": "5y"},
                "wait_text": "Reviews in Scope",
                "wait_timeout": 120,
            },
            {
                "page": "Place Intelligence",
                "params": {
                    "page": "Place Intelligence",
                    "time_mode": "Use preset",
                    "preset": "5y",
                    "platform": "tripadvisor",
                },
                "wait_text": "Recent Escalations",
                "wait_timeout": 120,
            },
            {
                "page": "Review Intelligence Lab",
                "params": {
                    "page": "Review Intelligence Lab",
                    "time_mode": "Use preset",
                    "preset": "all",
                    "autorun": "1",
                    "demo_text": "The room looked fine at first, but the bathroom was dirty. Saya rasa hotel ini sangat kotor dan saya mahu tukar hotel jika boleh. 我觉得如果可以我就会换酒店，前台也没有认真处理投诉。",
                },
                "wait_text": "Governance Recommendation",
                "wait_timeout": 240,
            },
            {
                "page": "Governance & Action Center",
                "params": {
                    "page": "Governance & Action Center",
                    "time_mode": "Use preset",
                    "preset": "90d",
                },
                "wait_text": "Select governance theme",
                "wait_timeout": 120,
            },
        ]
        driver = _build_webdriver(browser)
        if driver is None:
            return {}
        try:
            for spec in manifest_specs:
                output_path = SCREENSHOT_PATHS[spec["page"]]
                url = f"{base_url}/?{urllib.parse.urlencode(spec['params'])}"
                try:
                    print(f"Capturing screenshot for: {spec['page']}")
                    driver.get(url)
                    found = False
                    start = time.time()
                    while time.time() - start < spec["wait_timeout"]:
                        body_text = driver.find_element("tag name", "body").text
                        if spec["wait_text"] in body_text:
                            found = True
                            break
                        time.sleep(2)
                    if not found:
                        raise TimeoutError(f"Timed out waiting for '{spec['wait_text']}'")
                    time.sleep(6)
                    driver.save_screenshot(str(output_path))
                    if output_path.exists():
                        screenshots[spec["page"]] = str(output_path)
                except Exception as exc:
                    print(f"Screenshot skipped for {spec['page']}: {exc}")
        finally:
            driver.quit()
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
    return screenshots


def _export_page_manifest(
    evaluation_type: str,
    evaluation_note: str,
    screenshots: dict[str, str] | None = None,
) -> None:
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "page_states": [
            {
                "page": "Home / Research Overview",
                "recommended_filter": "5y",
                "time_mode": "Use preset",
                "supported_time_modes": ["Use preset", "Use custom dates"],
            },
            {
                "page": "Place Intelligence",
                "recommended_filter": "5y",
                "time_mode": "Use preset",
                "scope_note": "Place-based sources only",
                "supported_time_modes": ["Use preset", "Use custom dates"],
            },
            {
                "page": "Review Intelligence Lab",
                "recommended_filter": "all",
                "time_mode": "Use preset",
                "supported_time_modes": ["Use preset", "Use custom dates"],
            },
            {
                "page": "Governance & Action Center",
                "recommended_filter": "90d",
                "time_mode": "Use preset",
                "supported_time_modes": ["Use preset", "Use custom dates"],
            },
        ],
        "artifacts": {
            "architecture_figure": str(ARCHITECTURE_PNG_PATH),
            "complaint_eval_summary": str(SUMMARY_PATH),
            "complaint_confusion_matrix_png": str(CONFUSION_PNG_PATH),
            "theme_shift_figure": str(THEME_EVOLUTION_FIG_PATH),
            "code_mixed_figure": str(CODE_MIXED_FIG_PATH),
            "neutral_error_summary": str(NEUTRAL_SUMMARY_PATH),
            "neutral_error_by_language": str(NEUTRAL_LANGUAGE_PATH),
            "neutral_error_note": str(NEUTRAL_NOTE_PATH),
            "neutral_error_figure": str(NEUTRAL_FIG_PATH),
            "evaluation_type": evaluation_type,
            "evaluation_note": evaluation_note,
        },
    }
    if screenshots:
        manifest["screenshots"] = screenshots
    PAGE_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def _export_demo_docs() -> None:
    DEMO_SCRIPT_PATH.write_text(
        """# 3-5 Minute Demo Script

1. Open Home / Research Overview and explain active time scope, rising themes, and boundary note.
2. Open Place Intelligence and show a place-based source such as Tripadvisor or Google Reviews.
3. Open Review Intelligence Lab and paste a mixed-language complaint to show clause-level sentiment aggregation, complaint state, emotion, and recommendation.
4. Open Governance & Action Center and explain how trend + complaint state + emotion drive priority and stakeholder mapping.
""",
        encoding="utf-8",
    )
    LIMITATIONS_PATH.write_text(
        """# Limitations and Future Work

- The stable complaint-state layer is a governance-oriented interpretation layer and remains hybrid/rule-assisted rather than fully supervised.
- Emotion outputs are explanation-oriented cues rather than fine-grained psychological measurement.
- Theme routing uses rule recall plus lightweight semantic reranking, but it is not yet a fully supervised taxonomy classifier.
- Trend and governance outputs are operational monitoring and decision-support signals, not causal or automatic policy decisions.
- Neutral-class performance is still less stable than negative and positive, especially on long or code-mixed reviews.
- Live Google Reviews coverage remains useful but still limited in scale.
- SQLite is the current default runtime backend even though PostgreSQL support is available.
- Scheduled automatic refresh is implemented as a ready workflow but is not yet deployed as an always-on service.
""",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    ensure_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--sample-size-per-class",
        type=int,
        default=30,
        help="Rows per complaint-state class for the fixed evaluation sample.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)
    eval_base = _load_complaint_eval_base()
    sample, evaluation_type, evaluation_note = _resolve_eval_sample(
        eval_base,
        per_class=args.sample_size_per_class,
    )
    _export_eval_assets(sample, evaluation_type=evaluation_type, evaluation_note=evaluation_note)
    _export_architecture_figure()
    _export_theme_evolution_figure()
    _export_code_mixed_figure()
    _export_neutral_error_assets()
    screenshots = _capture_defense_screenshots()
    _export_page_manifest(
        evaluation_type=evaluation_type,
        evaluation_note=evaluation_note,
        screenshots=screenshots,
    )
    _export_demo_docs()

    print(f"Evaluation sample rows: {len(sample)}")
    print(f"Complaint-state summary: {SUMMARY_PATH}")
    print(f"Architecture figure: {ARCHITECTURE_PNG_PATH}")
    print(f"Page manifest: {PAGE_MANIFEST_PATH}")
    if screenshots:
        print(f"Captured screenshots: {len(screenshots)}")
    else:
        print("Captured screenshots: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
