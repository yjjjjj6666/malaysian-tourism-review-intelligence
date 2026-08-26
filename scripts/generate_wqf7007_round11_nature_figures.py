from pathlib import Path
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "wqf7007_round11_nature_figures_2026-06-13"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.dpi": 150,
        "savefig.dpi": 240,
        "axes.titlesize": 18,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
)

INK = "#111827"
MUTED = "#64748b"
GRID = "#e5e7eb"
BLUE = "#0072B2"
TEAL = "#009E73"
ORANGE = "#D55E00"
AMBER = "#E69F00"
GRAY = "#6b7280"
LIGHT = "#f8fafc"

LABELS = ["food", "service", "facility_condition", "cleanliness", "value", "location_access", "other"]
LABEL_SHORT = ["food", "service", "facility", "cleanliness", "value", "location", "other"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


topic_metrics = load_json(ROOT / "models" / "round11_multilabel_my_tourxlm_r_ml_seed42" / "seed_42" / "metrics.json")
gate_metrics = load_json(ROOT / "models" / "round11_no_complaint_gate_my_tourxlm_r_seed42" / "seed_42" / "metrics.json")
round11_report = load_json(ROOT / "data" / "p2_round11_targeted_repair" / "round11_final_gold_report.json")
train_summary = load_json(
    ROOT / "data" / "complaint_multilabel_round11_train_extension" / "round11_multilabel_train_extension_summary.json"
)

data_dir = ROOT / "data" / "complaint_multilabel_round11_train_extension"
train = pd.read_csv(data_dir / "train.csv")
val = pd.read_csv(data_dir / "val.csv")
test = pd.read_csv(data_dir / "test.csv")
audit = pd.read_csv(data_dir / "natural_audit.csv")


def save(fig, name: str):
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["bottom"].set_color("#9ca3af")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK)


def title(fig, main: str, sub: str | None = None):
    fig.text(0.055, 0.94, main, fontsize=20, fontweight="bold", color=INK, ha="left", va="top")
    if sub:
        fig.text(0.055, 0.895, sub, fontsize=11, color=MUTED, ha="left", va="top")


def panel_label(ax, label: str):
    ax.text(-0.08, 1.04, label, transform=ax.transAxes, fontsize=14, fontweight="bold", color=INK)


def box(ax, x, y, w, h, heading, body, fc="#ffffff", ec="#9ca3af", head_color=INK):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.25,
        )
    )
    ax.text(x + 0.12, y + h - 0.26, heading, ha="left", va="top", fontsize=10.5, fontweight="bold", color=head_color)
    for i, line in enumerate(body):
        ax.text(x + 0.16, y + h - 0.66 - i * 0.28, line, ha="left", va="top", fontsize=8.7, color=INK)


def arrow(ax, start, end, color=GRAY):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, lw=1.35, color=color, shrinkA=4, shrinkB=4))


def fig01_architecture():
    fig, ax = plt.subplots(figsize=(14, 7.875))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")
    title(fig, "Round 11 NLP application architecture", "Two-stage transformer pipeline for complaint filtering and multi-label topic prediction.")
    box(ax, 0.55, 3.35, 1.55, 1.35, "Data", ["3 platforms", "Round 11 gold"], fc="#f9fafb")
    box(ax, 2.65, 3.35, 1.55, 1.35, "Preprocess", ["clean text", "split data"], fc="#f9fafb")
    box(ax, 4.75, 3.35, 1.55, 1.35, "Encode", ["XLM-R tokens", "max length 256"], fc="#f9fafb")
    ax.add_patch(
        FancyBboxPatch((6.85, 1.75), 2.75, 4.45, boxstyle="round,pad=0.04,rounding_size=0.10", fc="#ffffff", ec="#cbd5e1", lw=1.2, linestyle="--")
    )
    ax.text(7.05, 5.95, "Transformer models", fontsize=11, fontweight="bold", color=INK)
    box(ax, 7.10, 4.55, 2.05, 1.00, "Complaint gate", ["binary filter", "F1 = 0.9524"], fc="#fff7ed", ec=ORANGE, head_color=ORANGE)
    box(ax, 7.10, 2.35, 2.05, 1.25, "Topic model", ["MY-TourXLM-R-ML", "macro-F1 = 0.7021"], fc="#ecfdf5", ec=TEAL, head_color=TEAL)
    box(ax, 10.25, 2.65, 1.55, 2.25, "Topic labels", ["food", "service", "facility", "cleanliness", "value", "location", "other"], fc="#eff6ff", ec=BLUE, head_color=BLUE)
    box(ax, 12.25, 3.45, 1.35, 1.40, "Evaluate", ["macro-F1", "micro-F1", "hamming loss"], fc="#f9fafb")
    box(ax, 12.25, 1.25, 1.35, 1.25, "Demo", ["input", "topics", "response"], fc="#ecfdf5", ec=TEAL, head_color=TEAL)
    arrow(ax, (2.10, 4.02), (2.65, 4.02))
    arrow(ax, (4.20, 4.02), (4.75, 4.02))
    arrow(ax, (6.30, 4.02), (7.10, 5.05))
    arrow(ax, (6.30, 4.02), (7.10, 2.95))
    arrow(ax, (9.15, 5.05), (10.25, 4.25), ORANGE)
    arrow(ax, (9.15, 2.95), (10.25, 3.35), TEAL)
    arrow(ax, (11.80, 3.75), (12.25, 4.05), BLUE)
    arrow(ax, (11.25, 2.65), (12.25, 1.88), TEAL)
    save(fig, "01_nature_architecture.png")


def fig02_data():
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.875), gridspec_kw={"width_ratios": [1.2, 1]})
    title(fig, "Data resources and final split", "Round 11 updates training labels while keeping validation, test, and audit fixed.")
    assets = pd.Series(
        {
            "Sentiment corpus": 21532,
            "Round 4 verified pool": 4787,
            "Round 11 train": len(train),
            "Round 11 final gold": round11_report["total_rows"],
            "Round 11 complaint rows": round11_report["complaint_rows"],
        }
    )
    axes[0].barh(assets.index[::-1], assets.values[::-1], color=[GRAY, BLUE, TEAL, AMBER, ORANGE][::-1])
    axes[0].set_xlabel("Rows")
    axes[0].set_title("Data assets", loc="left", fontsize=13, fontweight="bold")
    clean(axes[0])
    for i, v in enumerate(assets.values[::-1]):
        axes[0].text(v + max(assets.values) * 0.015, i, f"{v:,}", va="center", fontsize=10)
    splits = pd.Series({"Train": len(train), "Validation": len(val), "Test": len(test), "Natural audit": len(audit)})
    axes[1].bar(splits.index, splits.values, color=[TEAL, BLUE, AMBER, GRAY])
    axes[1].set_ylabel("Rows")
    axes[1].set_title("Experimental split", loc="left", fontsize=13, fontweight="bold")
    clean(axes[1])
    for i, v in enumerate(splits.values):
        axes[1].text(i, v + 35, f"{v:,}", ha="center", fontsize=10)
    save(fig, "02_nature_data_assets_splits.png")


def fig03_profile():
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.875))
    title(fig, "Round 11 annotation profile", "The data supports multi-label complaint modelling.")
    panels = [
        (train["lang_group_final"].value_counts().reindex(["en", "zh", "ms_related"]).dropna(), "Language", TEAL),
        (train["domain"].value_counts().reindex(["restaurant", "hotel", "attraction"]).dropna(), "Domain", BLUE),
        (train["label_count"].value_counts().sort_index(), "Labels per review", ORANGE),
        (pd.Series({"no complaint": round11_report["no_complaint_rows"], "complaint": round11_report["complaint_rows"], "multi-label": round11_report["multi_label_rows"]}), "Round 11 final gold", AMBER),
    ]
    for ax, (series, heading, color), lab in zip(axes.ravel(), panels, ["a", "b", "c", "d"]):
        ax.bar([str(x) for x in series.index], series.values, color=color)
        ax.set_title(heading, loc="left", fontsize=13, fontweight="bold")
        clean(ax)
        panel_label(ax, lab)
        for i, v in enumerate(series.values):
            ax.text(i, v + max(series.values) * 0.035, f"{int(v)}", ha="center", fontsize=9.5)
    save(fig, "03_nature_round11_annotation_profile.png")


def fig04_label_frequency():
    counts = pd.Series({lab: int(train[f"ml_{lab}"].sum()) for lab in LABELS})
    fig, ax = plt.subplots(figsize=(14, 7.875))
    title(fig, "Round 11 training label frequency", "One review can contain more than one positive topic label.")
    ax.bar(LABEL_SHORT, counts.values, color=[BLUE, TEAL, AMBER, ORANGE, GRAY, "#56B4E9", "#999999"])
    ax.set_ylabel("Positive labels")
    clean(ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 12, f"{int(v)}", ha="center", fontsize=10)
    save(fig, "04_nature_topic_label_frequency.png")


def fig05_topic_performance():
    vals = pd.Series(
        {
            "Validation": topic_metrics["val"]["macro_f1"],
            "Test": topic_metrics["test"]["macro_f1"],
            "Natural audit": topic_metrics["natural_audit"]["macro_f1"],
        }
    )
    fig, ax = plt.subplots(figsize=(14, 7.875))
    title(fig, "Topic model macro-F1", "MY-TourXLM-R-ML is the deployed Round 11 multi-label topic model.")
    ax.bar(vals.index, vals.values, color=[BLUE, TEAL, AMBER], width=0.55)
    ax.set_ylim(0.56, 0.78)
    ax.set_ylabel("Macro-F1")
    clean(ax)
    for i, v in enumerate(vals.values):
        ax.text(i, v + 0.006, f"{v:.4f}", ha="center", fontsize=12, fontweight="bold")
    save(fig, "05_nature_topic_macro_f1.png")


def fig06_gate():
    names = ["Validation", "Test", "Natural audit"]
    f1 = [gate_metrics[s]["f1"] for s in ["val", "test", "natural_audit"]]
    acc = [gate_metrics[s]["accuracy"] for s in ["val", "test", "natural_audit"]]
    fig, ax = plt.subplots(figsize=(14, 7.875))
    title(fig, "Binary complaint gate", "The 0.95 score refers to gate F1, not seven-topic macro-F1.")
    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2, f1, w, label="F1", color=TEAL)
    b2 = ax.bar(x + w / 2, acc, w, label="Accuracy", color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.45, 1.02)
    ax.legend(frameon=False, loc="upper right")
    clean(ax)
    ax.bar_label(b1, fmt="%.3f", fontsize=9, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=9, padding=2)
    save(fig, "06_nature_gate_f1_accuracy.png")


def fig07_metrics():
    vals = pd.Series(
        {
            "macro-F1": topic_metrics["test"]["macro_f1"],
            "micro-F1": topic_metrics["test"]["micro_f1"],
            "samples-F1": topic_metrics["test"]["samples_f1"],
            "subset acc.": topic_metrics["test"]["subset_accuracy"],
            "1-hamming": 1 - topic_metrics["test"]["hamming_loss"],
        }
    )
    fig, ax = plt.subplots(figsize=(14, 7.875))
    title(fig, "Multi-label topic model metrics", "Different metrics are needed because each review may have several labels.")
    ax.bar(vals.index, vals.values, color=[TEAL, BLUE, "#56B4E9", AMBER, GRAY])
    ax.set_ylim(0.45, 0.95)
    clean(ax)
    for i, v in enumerate(vals.values):
        ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=10)
    save(fig, "07_nature_topic_metric_dashboard.png")


def fig08_per_label():
    per_label = topic_metrics["test"]["per_label"]
    vals = pd.Series({lab: per_label[lab]["f1"] for lab in LABELS})
    fig, ax = plt.subplots(figsize=(14, 7.875))
    title(fig, "Per-label F1", "Sparse and broad categories remain harder than concrete service-quality topics.")
    ax.bar(LABEL_SHORT, vals.values, color=[BLUE, TEAL, AMBER, ORANGE, GRAY, "#56B4E9", "#999999"])
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("F1")
    clean(ax)
    for i, v in enumerate(vals.values):
        ax.text(i, v + 0.018, f"{v:.3f}", ha="center", fontsize=10)
    save(fig, "08_nature_per_label_f1.png")


def fig09_preprocess():
    fig, ax = plt.subplots(figsize=(14, 7.875))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    title(fig, "Preprocessing and modelling techniques", "Rule-based cleaning is followed by transformer-based inference and threshold post-processing.")
    steps = [
        ("Raw reviews", "public\nplatforms"),
        ("Clean", "deduplicate\nnormalize"),
        ("Group", "language\ndomain"),
        ("Encode", "XLM-R\ntokens"),
        ("Infer", "gate + topic\ntransformers"),
        ("Route", "teams +\nresponse"),
    ]
    xs = np.linspace(0.6, 9.8, len(steps))
    for i, (head, body) in enumerate(steps):
        box(ax, xs[i], 2.70, 1.35, 1.25, head, body.split("\n"), fc="#ffffff", ec=TEAL if i >= 4 else "#9ca3af", head_color=TEAL if i >= 4 else INK)
        if i < len(steps) - 1:
            arrow(ax, (xs[i] + 1.35, 3.33), (xs[i + 1], 3.33))
    save(fig, "09_nature_preprocessing_flow.png")


def fig10_summary():
    rows = [
        ["Gate", "Test F1", f"{gate_metrics['test']['f1']:.4f}", "binary filter"],
        ["Gate", "Test accuracy", f"{gate_metrics['test']['accuracy']:.4f}", "not topic F1"],
        ["Topic", "Test macro-F1", f"{topic_metrics['test']['macro_f1']:.4f}", "main topic result"],
        ["Topic", "Audit macro-F1", f"{topic_metrics['natural_audit']['macro_f1']:.4f}", "robustness check"],
        ["Topic", "Subset accuracy", f"{topic_metrics['test']['subset_accuracy']:.4f}", "strict metric"],
    ]
    fig, ax = plt.subplots(figsize=(14, 7.875))
    ax.axis("off")
    title(fig, "Round 11 result summary", "Use this slide for quick Q&A.")
    table = ax.table(
        cellText=rows,
        colLabels=["Component", "Metric", "Score", "Meaning"],
        cellLoc="left",
        colLoc="left",
        bbox=[0.07, 0.18, 0.86, 0.58],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (r, _c), cell in table.get_celld().items():
        cell.set_edgecolor("#d1d5db")
        if r == 0:
            cell.set_facecolor(INK)
            cell.set_text_props(color="white", weight="bold")
        elif r in (1, 2):
            cell.set_facecolor("#fff7ed")
        else:
            cell.set_facecolor("#ecfdf5")
    save(fig, "10_nature_results_summary_table.png")


def fig11_headline():
    baseline, proposed = 0.6728, 0.6877
    fig, ax = plt.subplots(figsize=(14, 7.875))
    title(fig, "Headline comparison in the demo", "Round 11 shows a +0.0150 macro-F1 improvement in the demo summary.")
    ax.bar(["Previous model", "Round 11"], [baseline, proposed], color=[BLUE, TEAL], width=0.48)
    ax.set_ylim(0.64, 0.705)
    ax.set_ylabel("Macro-F1")
    clean(ax)
    for i, v in enumerate([baseline, proposed]):
        ax.text(i, v + 0.003, f"{v:.4f}", ha="center", fontsize=12, fontweight="bold")
    ax.text(0.5, 0.700, "Delta = +0.0150", ha="center", fontsize=13, color=INK, bbox=dict(boxstyle="round,pad=.35", fc="#ecfdf5", ec=TEAL))
    save(fig, "11_nature_headline_comparison.png")


def main():
    fig01_architecture()
    fig02_data()
    fig03_profile()
    fig04_label_frequency()
    fig05_topic_performance()
    fig06_gate()
    fig07_metrics()
    fig08_per_label()
    fig09_preprocess()
    fig10_summary()
    fig11_headline()
    zip_path = OUT / "wqf7007_round11_nature_figures_2026-06-13.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(OUT.glob("*.png")):
            z.write(file, file.name)
    print(f"Generated {len(list(OUT.glob('*.png')))} Nature-style PNG figures")
    print(zip_path)


if __name__ == "__main__":
    main()
