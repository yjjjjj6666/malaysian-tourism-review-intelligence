from pathlib import Path
import json
import textwrap
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "wqf7007_round11_ppt_charts_2026-06-13"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.dpi": 140,
        "savefig.dpi": 220,
        "axes.titlesize": 18,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
)

COLORS = {
    "navy": "#0f2d4a",
    "blue": "#2563eb",
    "sky": "#60a5fa",
    "teal": "#14b8a6",
    "teal_dark": "#0f766e",
    "amber": "#f59e0b",
    "orange": "#f97316",
    "green": "#22c55e",
    "slate": "#475569",
    "light": "#f8fafc",
}

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
LABEL_PRETTY = [
    "food",
    "service",
    "facility\ncondition",
    "cleanliness",
    "value",
    "location\naccess",
    "other",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


TOPIC_METRICS = load_json(
    ROOT / "models" / "round11_multilabel_my_tourxlm_r_ml_seed42" / "seed_42" / "metrics.json"
)
GATE_METRICS = load_json(
    ROOT / "models" / "round11_no_complaint_gate_my_tourxlm_r_seed42" / "seed_42" / "metrics.json"
)
ROUND11_REPORT = load_json(
    ROOT / "data" / "p2_round11_targeted_repair" / "round11_final_gold_report.json"
)
ROUND11_TRAIN_SUMMARY = load_json(
    ROOT
    / "data"
    / "complaint_multilabel_round11_train_extension"
    / "round11_multilabel_train_extension_summary.json"
)

DATA_DIR = ROOT / "data" / "complaint_multilabel_round11_train_extension"
TRAIN = pd.read_csv(DATA_DIR / "train.csv")
VAL = pd.read_csv(DATA_DIR / "val.csv")
TEST = pd.read_csv(DATA_DIR / "test.csv")
AUDIT = pd.read_csv(DATA_DIR / "natural_audit.csv")
ROUND11_GOLD = pd.read_csv(ROOT / "data" / "p2_round11_targeted_repair" / "round11_final_gold.csv")


def save(fig, filename: str) -> Path:
    path = OUT / filename
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def clean_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)


def title(ax, main: str, sub: str | None = None):
    ax.text(
        0.02,
        0.96,
        main,
        transform=ax.transAxes,
        fontsize=20,
        weight="bold",
        color=COLORS["navy"],
        va="top",
    )
    if sub:
        ax.text(
            0.02,
            0.90,
            sub,
            transform=ax.transAxes,
            fontsize=11.5,
            color=COLORS["slate"],
            va="top",
        )


def rounded_box(ax, x, y, w, h, heading, items, color="#e0f2fe", edge="#0f2d4a"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.4,
            edgecolor=edge,
            facecolor=color,
        )
    )
    ax.text(
        x + w / 2,
        y + h - 0.23,
        heading,
        ha="center",
        va="top",
        fontsize=10.1,
        weight="bold",
        color=COLORS["navy"],
    )
    yy = y + h - 0.62
    for item in items:
        for j, line in enumerate(textwrap.wrap(item, width=max(18, int(w * 12)))):
            ax.text(
                x + 0.16,
                yy,
                ("• " if j == 0 else "  ") + line,
                ha="left",
                va="top",
                fontsize=7.6,
                color="#0f172a",
            )
            yy -= 0.21


def arrow(ax, start, end, color="#334155"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.6,
            color=color,
            shrinkA=5,
            shrinkB=5,
        )
    )


def chart_01_architecture():
    fig, ax = plt.subplots(figsize=(14, 7.875))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")
    title(
        ax,
        "Round 11 NLP Application Architecture",
        "Gate model filters complaint reviews; topic model predicts one or more complaint topics.",
    )

    # Compact labels keep the diagram readable at slide scale.
    rounded_box(ax, 0.35, 3.15, 1.75, 1.65, "1. Data", ["Google Play", "Tripadvisor", "Google Reviews", "Round 11 gold"])
    rounded_box(ax, 2.55, 3.15, 1.75, 1.65, "2. Clean", ["normalize text", "deduplicate", "group language", "split data"])
    rounded_box(ax, 4.72, 3.35, 1.60, 1.25, "3. Encode", ["XLM-R tokenizer", "token IDs"])

    ax.add_patch(
        FancyBboxPatch(
            (6.75, 1.42),
            2.75,
            4.95,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            linewidth=1.3,
            edgecolor="#94a3b8",
            facecolor="#f8fafc",
            linestyle="--",
        )
    )
    ax.text(6.98, 6.18, "4. Transformer Models", fontsize=11, weight="bold", color=COLORS["navy"])
    rounded_box(
        ax,
        7.05,
        4.65,
        2.10,
        1.20,
        "Complaint Gate",
        ["binary gate", "complaint filter", "F1 = 0.9524"],
        color="#fff7ed",
        edge=COLORS["orange"],
    )
    rounded_box(
        ax,
        7.05,
        2.05,
        2.10,
        1.55,
        "Topic Model",
        ["MY-TourXLM-R-ML", "sigmoid topic head", "macro-F1 = 0.7021"],
        color="#ccfbf1",
        edge=COLORS["teal_dark"],
    )
    rounded_box(
        ax,
        10.05,
        2.55,
        1.65,
        2.55,
        "5. Labels",
        ["food", "service", "facility", "cleanliness", "value", "location", "other"],
        color="#eef2ff",
        edge=COLORS["blue"],
    )
    rounded_box(
        ax,
        12.15,
        3.05,
        1.50,
        1.80,
        "6. Evaluation",
        ["macro-F1", "micro-F1", "subset acc.", "hamming loss"],
    )
    rounded_box(
        ax,
        12.15,
        0.75,
        1.50,
        1.45,
        "7. Streamlit Demo",
        ["review input", "topics", "response"],
        color="#ecfeff",
        edge=COLORS["teal_dark"],
    )
    arrow(ax, (2.1, 3.98), (2.55, 3.98))
    arrow(ax, (4.3, 3.98), (4.72, 3.98))
    arrow(ax, (6.32, 3.98), (7.05, 5.2))
    arrow(ax, (6.32, 3.98), (7.05, 2.85))
    arrow(ax, (9.15, 5.2), (10.05, 4.35), COLORS["orange"])
    arrow(ax, (9.15, 2.85), (10.05, 3.45), COLORS["teal_dark"])
    arrow(ax, (11.70, 3.9), (12.15, 3.9))
    arrow(ax, (10.80, 2.55), (12.15, 1.55), COLORS["teal_dark"])
    ax.text(
        0.02,
        0.04,
        "Figure 1. Round 11 workflow used by the final WQF7007 demo.",
        transform=ax.transAxes,
        fontsize=10.5,
        color=COLORS["slate"],
    )
    save(fig, "01_round11_nlp_workflow_architecture.png")


def chart_02_dataset():
    fig, axs = plt.subplots(1, 2, figsize=(14, 7.875), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.suptitle(
        "Round 11 Dataset Assets and Experimental Splits",
        fontsize=20,
        weight="bold",
        color=COLORS["navy"],
        y=0.97,
    )
    assets = pd.DataFrame(
        {
            "Asset": [
                "Sentiment corpus",
                "Round 4 verified pool",
                "Round 11 final gold",
                "Round 11 complaint rows",
                "Round 11 train rows",
            ],
            "Rows": [
                21532,
                4787,
                ROUND11_REPORT["total_rows"],
                ROUND11_REPORT["complaint_rows"],
                len(TRAIN),
            ],
        }
    )
    axs[0].barh(
        assets["Asset"][::-1],
        assets["Rows"][::-1],
        color=[COLORS["teal"], COLORS["blue"], COLORS["amber"], COLORS["orange"], COLORS["sky"]][::-1],
    )
    axs[0].set_title("Data resources", loc="left", color=COLORS["navy"], weight="bold")
    axs[0].set_xlabel("Number of rows")
    clean_ax(axs[0])
    for i, v in enumerate(assets["Rows"][::-1]):
        axs[0].text(v + max(assets["Rows"]) * 0.015, i, f"{v:,}", va="center", fontsize=10)

    splits = pd.DataFrame(
        {"Split": ["Train", "Validation", "Test", "Natural audit"], "Rows": [len(TRAIN), len(VAL), len(TEST), len(AUDIT)]}
    )
    axs[1].bar(splits["Split"], splits["Rows"], color=[COLORS["blue"], COLORS["sky"], COLORS["teal"], COLORS["amber"]])
    axs[1].set_title("Final Round 11 split", loc="left", color=COLORS["navy"], weight="bold")
    axs[1].set_ylabel("Rows")
    clean_ax(axs[1])
    for i, v in enumerate(splits["Rows"]):
        axs[1].text(i, v + 35, f"{v:,}", ha="center", fontsize=10)
    fig.text(
        0.02,
        0.03,
        "Round 11 updates the training data only. Validation, test, and audit remain fixed for fair evaluation.",
        fontsize=10.5,
        color=COLORS["slate"],
    )
    save(fig, "02_round11_dataset_assets_and_splits.png")


def chart_03_annotation_profile():
    fig, axs = plt.subplots(2, 2, figsize=(14, 7.875))
    fig.suptitle(
        "Round 11 Annotation and Multi-label Profile",
        fontsize=20,
        weight="bold",
        color=COLORS["navy"],
        y=0.98,
    )
    profile = [
        (
            axs[0, 0],
            TRAIN["lang_group_final"].fillna("unknown").value_counts().reindex(["en", "zh", "ms_related"]).dropna(),
            "Training language distribution",
            COLORS["blue"],
        ),
        (
            axs[0, 1],
            TRAIN["domain"].fillna("unknown").value_counts().reindex(["restaurant", "hotel", "attraction"]).dropna(),
            "Training domain distribution",
            COLORS["teal"],
        ),
        (
            axs[1, 0],
            TRAIN["label_count"].value_counts().sort_index(),
            "Topic labels per train review",
            COLORS["orange"],
        ),
        (
            axs[1, 1],
            pd.Series(
                {
                    "no_complaint": ROUND11_REPORT["no_complaint_rows"],
                    "complaint": ROUND11_REPORT["complaint_rows"],
                    "multi_label": ROUND11_REPORT["multi_label_rows"],
                }
            ),
            "Round 11 final gold status",
            COLORS["amber"],
        ),
    ]
    for ax, series, heading, color in profile:
        vals = series.values
        names = [str(x) for x in series.index]
        ax.bar(names, vals, color=color, alpha=0.93)
        ax.set_title(heading, loc="left", color=COLORS["navy"], weight="bold")
        clean_ax(ax)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.035, str(int(v)), ha="center", fontsize=10)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.text(
        0.02,
        0.02,
        "This slide explains why the project moved from single-label classification to multi-label modelling.",
        fontsize=10.5,
        color=COLORS["slate"],
    )
    save(fig, "03_round11_annotation_multilabel_profile.png")


def chart_04_label_frequency():
    counts = {lab: int(TRAIN[f"ml_{lab}"].sum()) for lab in LABELS}
    fig, ax = plt.subplots(figsize=(14, 7.875))
    vals = [counts[x] for x in LABELS]
    colors = [COLORS["blue"], COLORS["teal"], COLORS["amber"], COLORS["green"], COLORS["orange"], COLORS["sky"], COLORS["slate"]]
    ax.bar(LABEL_PRETTY, vals, color=colors)
    ax.set_title(
        "Round 11 Training Label Frequency",
        loc="left",
        fontsize=20,
        weight="bold",
        color=COLORS["navy"],
    )
    ax.set_ylabel("Positive label count")
    ax.set_ylim(0, max(vals) * 1.22)
    clean_ax(ax)
    for i, v in enumerate(vals):
        ax.text(i, v + 10, str(v), ha="center", fontsize=11)
    ax.text(
        0.01,
        0.02,
        "Counts exceed the number of rows because one review may have more than one complaint topic.",
        transform=ax.transAxes,
        fontsize=10.5,
        color=COLORS["slate"],
    )
    save(fig, "04_round11_topic_label_frequency.png")


def chart_05_main_topic_result():
    val = TOPIC_METRICS["val"]["macro_f1"]
    test = TOPIC_METRICS["test"]["macro_f1"]
    audit = TOPIC_METRICS["natural_audit"]["macro_f1"]
    fig, ax = plt.subplots(figsize=(14, 7.875))
    xs = ["Validation", "Test", "Natural audit"]
    vals = [val, test, audit]
    ax.bar(xs, vals, color=[COLORS["sky"], COLORS["teal"], COLORS["amber"]], width=0.52)
    ax.set_ylim(0.55, 0.78)
    ax.set_ylabel("Macro-F1")
    ax.set_title(
        "Round 11 Topic Model Performance",
        loc="left",
        fontsize=20,
        weight="bold",
        color=COLORS["navy"],
    )
    clean_ax(ax)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.006, f"{v:.4f}", ha="center", fontsize=13, weight="bold")
    ax.text(
        0.01,
        0.02,
        "This is the main multi-label complaint-topic model used in the live demo.",
        transform=ax.transAxes,
        fontsize=10.5,
        color=COLORS["slate"],
    )
    save(fig, "05_round11_topic_model_macro_f1.png")


def chart_06_gate_result():
    fig, ax = plt.subplots(figsize=(14, 7.875))
    names = ["Validation", "Test", "Natural audit"]
    f1 = [GATE_METRICS[s]["f1"] for s in ["val", "test", "natural_audit"]]
    acc = [GATE_METRICS[s]["accuracy"] for s in ["val", "test", "natural_audit"]]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2, f1, w, label="F1", color=COLORS["teal"])
    b2 = ax.bar(x + w / 2, acc, w, label="Accuracy", color=COLORS["sky"])
    ax.set_ylim(0.45, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_title(
        "Complaint Gate Result: The 0.95 Score Belongs to Binary Gate F1",
        loc="left",
        fontsize=20,
        weight="bold",
        color=COLORS["navy"],
    )
    ax.legend(frameon=False, loc="upper right")
    clean_ax(ax)
    ax.bar_label(b1, fmt="%.3f", fontsize=9, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=9, padding=2)
    ax.text(
        0.01,
        0.02,
        "Use this slide to explain why a 0.95 score is valid but is not the seven-topic model macro-F1.",
        transform=ax.transAxes,
        fontsize=10.5,
        color=COLORS["slate"],
    )
    save(fig, "06_round11_complaint_gate_f1_accuracy.png")


def chart_07_topic_metrics_dashboard():
    metric_names = ["macro-F1", "micro-F1", "samples-F1", "subset acc.", "1 - hamming loss"]
    vals = [
        TOPIC_METRICS["test"]["macro_f1"],
        TOPIC_METRICS["test"]["micro_f1"],
        TOPIC_METRICS["test"]["samples_f1"],
        TOPIC_METRICS["test"]["subset_accuracy"],
        1 - TOPIC_METRICS["test"]["hamming_loss"],
    ]
    fig, ax = plt.subplots(figsize=(14, 7.875))
    ax.bar(metric_names, vals, color=[COLORS["teal"], COLORS["blue"], COLORS["sky"], COLORS["amber"], COLORS["green"]])
    ax.set_ylim(0.45, 0.95)
    ax.set_title(
        "Round 11 Topic Model Test Metrics",
        loc="left",
        fontsize=20,
        weight="bold",
        color=COLORS["navy"],
    )
    clean_ax(ax)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=11)
    ax.text(
        0.01,
        0.02,
        "Hamming loss is inverted here so that higher bars consistently mean better performance.",
        transform=ax.transAxes,
        fontsize=10.5,
        color=COLORS["slate"],
    )
    save(fig, "07_round11_topic_metric_dashboard.png")


def chart_08_per_label_f1():
    per_label = TOPIC_METRICS["test"]["per_label"]
    vals = [per_label[lab]["f1"] for lab in LABELS]
    fig, ax = plt.subplots(figsize=(14, 7.875))
    colors = [COLORS["blue"], COLORS["teal"], COLORS["amber"], COLORS["green"], COLORS["orange"], COLORS["sky"], COLORS["slate"]]
    ax.bar(LABEL_PRETTY, vals, color=colors)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("F1 score")
    ax.set_title(
        "Round 11 Per-label F1 on Test Set",
        loc="left",
        fontsize=20,
        weight="bold",
        color=COLORS["navy"],
    )
    clean_ax(ax)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.018, f"{v:.3f}", ha="center", fontsize=10.5)
    ax.text(
        0.01,
        0.02,
        "Location_access and other remain harder because they are broad, sparse, and context-dependent.",
        transform=ax.transAxes,
        fontsize=10.5,
        color=COLORS["slate"],
    )
    save(fig, "08_round11_per_label_f1.png")


def chart_09_preprocessing_flow():
    fig, ax = plt.subplots(figsize=(14, 7.875))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    title(
        ax,
        "Preprocessing and NLP Techniques Used in the Application",
        "This figure maps directly to Task III requirement 1.",
    )
    steps = [
        ("Raw reviews", "Google Play\nTripadvisor\nGoogle Reviews"),
        ("Cleaning", "empty text removal\ndeduplication\nUTF-8 CSV"),
        ("Grouping", "language group\ndomain group\ncomplaint labels"),
        ("Encoding", "XLM-R tokenizer\nmax length 256"),
        ("Transformers", "binary gate\nmulti-label topic model"),
        ("Post-process", "per-label thresholds\nmanagement response"),
    ]
    xs = np.linspace(0.55, 8.55, len(steps))
    y = 3.1
    for i, (head, body) in enumerate(steps):
        ax.add_patch(
            FancyBboxPatch(
                (xs[i], y),
                1.28,
                1.35,
                boxstyle="round,pad=.04,rounding_size=.08",
                facecolor="#f8fafc" if i < 4 else "#ccfbf1",
                edgecolor=COLORS["navy"],
                linewidth=1.2,
            )
        )
        ax.text(xs[i] + 0.64, y + 1.05, head, ha="center", va="center", fontsize=10.5, weight="bold", color=COLORS["navy"])
        ax.text(xs[i] + 0.64, y + 0.50, body, ha="center", va="center", fontsize=8.5, color="#0f172a")
        if i < len(steps) - 1:
            arrow(ax, (xs[i] + 1.28, y + 0.68), (xs[i + 1], y + 0.68))
    ax.text(
        0.02,
        0.10,
        "Technique type: rule-based preprocessing + deep-learning transformer models + deterministic threshold post-processing.",
        transform=ax.transAxes,
        fontsize=11,
        color=COLORS["slate"],
    )
    save(fig, "09_preprocessing_techniques_flow.png")


def chart_10_summary_table():
    fig, ax = plt.subplots(figsize=(14, 7.875))
    ax.axis("off")
    title(ax, "Round 11 Results Summary", "Use this as a compact backup slide for examiner questions.")
    rows = [
        ["Complaint gate", "Test F1", f"{GATE_METRICS['test']['f1']:.4f}", "binary complaint / no-complaint"],
        ["Complaint gate", "Test accuracy", f"{GATE_METRICS['test']['accuracy']:.4f}", "not topic classification"],
        ["Topic model", "Test macro-F1", f"{TOPIC_METRICS['test']['macro_f1']:.4f}", "main multi-label result"],
        ["Topic model", "Audit macro-F1", f"{TOPIC_METRICS['natural_audit']['macro_f1']:.4f}", "natural-distribution check"],
        ["Topic model", "Subset accuracy", f"{TOPIC_METRICS['test']['subset_accuracy']:.4f}", "strict exact-label metric"],
    ]
    table = ax.table(
        cellText=rows,
        colLabels=["Component", "Metric", "Score", "Interpretation"],
        cellLoc="left",
        colLoc="left",
        bbox=[0.04, 0.16, 0.92, 0.66],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (r, _c), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if r == 0:
            cell.set_facecolor(COLORS["navy"])
            cell.set_text_props(color="white", weight="bold")
        elif r in [1, 2]:
            cell.set_facecolor("#fff7ed")
        else:
            cell.set_facecolor("#ecfeff")
    ax.text(
        0.04,
        0.08,
        "Important: the 0.95 score is the gate F1. The seven-topic multi-label model is evaluated with macro-F1 and related multi-label metrics.",
        fontsize=12,
        color=COLORS["slate"],
    )
    save(fig, "10_round11_results_summary_table.png")


def chart_11_app_main_comparison():
    """Mirror the headline comparison shown in app_wqf7007_final_round11(3).py."""
    baseline = 0.6728
    proposed = 0.6877
    fig, ax = plt.subplots(figsize=(14, 7.875))
    ax.bar(
        ["Previous model\nbaseline", "Round 11\nproposed"],
        [baseline, proposed],
        color=[COLORS["sky"], COLORS["teal"]],
        width=0.45,
    )
    ax.set_ylim(0.63, 0.715)
    ax.set_ylabel("Macro-F1")
    ax.set_title(
        "Headline Model Comparison Used in the Round 11 Demo",
        loc="left",
        fontsize=20,
        weight="bold",
        color=COLORS["navy"],
    )
    clean_ax(ax)
    for i, v in enumerate([baseline, proposed]):
        ax.text(i, v + 0.004, f"{v:.4f}", ha="center", fontsize=13, weight="bold")
    ax.annotate(
        "Δ = +0.0150 macro-F1",
        xy=(0.5, proposed + 0.016),
        xycoords=("data", "data"),
        ha="center",
        fontsize=13,
        color=COLORS["navy"],
        bbox=dict(boxstyle="round,pad=.45", fc="#ecfeff", ec=COLORS["teal_dark"]),
    )
    fig.subplots_adjust(bottom=0.18)
    fig.text(
        0.08,
        0.045,
        "Source: Round 11 demo headline result in app_wqf7007_final_round11(3).py.",
        fontsize=10.2,
        color=COLORS["slate"],
    )
    save(fig, "11_round11_demo_headline_comparison.png")


def write_guide():
    guide = OUT / "SLIDE_PLACEMENT_GUIDE.md"
    guide.write_text(
        """# WQF7007 Task III Round 11 Chart Placement Guide

All PNG files are 16:9 and can be inserted directly into PowerPoint.

| File | Recommended slide | Purpose |
|---|---|---|
| 01_round11_nlp_workflow_architecture.png | Architecture / methodology | Full application architecture with gate + topic model. |
| 02_round11_dataset_assets_and_splits.png | Dataset development | Data assets and final Round 11 split. |
| 03_round11_annotation_multilabel_profile.png | Dataset / annotation | Shows why the task is multi-label. |
| 04_round11_topic_label_frequency.png | Label distribution | Shows topic imbalance and label coverage. |
| 05_round11_topic_model_macro_f1.png | Main topic result | Main topic model score: test macro-F1 = 0.7021. |
| 06_round11_complaint_gate_f1_accuracy.png | Gate result | Explains the valid 0.95 F1 score. |
| 07_round11_topic_metric_dashboard.png | Evaluation strategy | Shows multi-label metrics beyond accuracy. |
| 08_round11_per_label_f1.png | Per-label behavior | Shows which complaint topics are easier/harder. |
| 09_preprocessing_techniques_flow.png | Preprocessing techniques | Directly answers Task III technique requirement. |
| 10_round11_results_summary_table.png | Backup / Q&A | Compact result table. |
| 11_round11_demo_headline_comparison.png | Headline model comparison | Mirrors the 0.6877 vs 0.6728 result shown in the Round 11 demo code. |

Recommended deck order:
1. Problem and task definition
2. Data and annotation
3. Preprocessing flow
4. Architecture
5. Gate result
6. Topic model result
7. Multi-label metric dashboard
8. Per-label F1
9. Demo screenshots or live demo
10. Limitations and next steps

Do not claim that the seven-topic model has 0.95 accuracy. The 0.95 value belongs to the binary complaint gate F1.
""",
        encoding="utf-8",
    )
    return guide


def main():
    chart_01_architecture()
    chart_02_dataset()
    chart_03_annotation_profile()
    chart_04_label_frequency()
    chart_05_main_topic_result()
    chart_06_gate_result()
    chart_07_topic_metrics_dashboard()
    chart_08_per_label_f1()
    chart_09_preprocessing_flow()
    chart_10_summary_table()
    chart_11_app_main_comparison()
    guide = write_guide()

    zip_path = OUT / "wqf7007_round11_ppt_chart_pack_2026-06-13.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for file in OUT.glob("*"):
            if file != zip_path:
                z.write(file, file.name)

    print(f"Generated {len(list(OUT.glob('*.png')))} PNG charts")
    for file in sorted(OUT.glob("*.png")):
        print(file.name)
    print("Guide:", guide)
    print("Zip:", zip_path)


if __name__ == "__main__":
    main()
