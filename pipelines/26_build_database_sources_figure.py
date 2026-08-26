from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_JSON = ROOT / "results" / "final_frozen_snapshot.json"
OUTPUT_PNG = ROOT / "results" / "figures" / "database_sources_overview.png"

FONT_REGULAR = "C:/Windows/Fonts/segoeui.ttf"
FONT_SEMIBOLD = "C:/Windows/Fonts/seguisb.ttf"


def format_k(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def add_card(ax, x, y, w, h, accent, title, big, subtitle, small=None):
    shadow = FancyBboxPatch(
        (x + 0.008, y - 0.008),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        linewidth=0,
        facecolor="#d6dee8",
        alpha=0.45,
        zorder=1,
    )
    ax.add_patch(shadow)

    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        linewidth=0.8,
        edgecolor="#d4dde8",
        facecolor="#ffffff",
        zorder=2,
    )
    ax.add_patch(card)

    ax.add_patch(
        FancyBboxPatch(
            (x + 0.012, y + 0.03),
            0.012,
            h - 0.06,
            boxstyle="round,pad=0,rounding_size=0.006",
            linewidth=0,
            facecolor=accent,
            zorder=3,
        )
    )

    ax.text(x + 0.04, y + h * 0.78, title, fontsize=16, color="#314a67", weight="bold", zorder=4)
    ax.text(x + 0.04, y + h * 0.52, big, fontsize=28, color="#071c3b", weight="bold", zorder=4)
    ax.text(x + 0.04, y + h * 0.22, subtitle, fontsize=12.5, color="#4f6279", zorder=4)
    if small:
        ax.text(x + 0.04, y + h * 0.10, small, fontsize=10.5, color="#7a8798", zorder=4)


def main():
    snapshot = json.loads(SNAPSHOT_JSON.read_text(encoding="utf-8"))
    data = snapshot["data_snapshot"]
    platforms = data["platform_counts"]
    languages = data["language_counts"]

    total_reviews = int(data["dashboard_rows"])
    total_sources = len(platforms)

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial"]

    fig = plt.figure(figsize=(12.5, 10.5), dpi=150, facecolor="#eef2f6")
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)
    canvas.axis("off")

    canvas.text(0.05, 0.955, "Database & Review Sources", fontsize=28, color="#0a2342", weight="bold")
    canvas.text(
        0.05,
        0.918,
        "Current frozen review warehouse for the Malaysian Tourism Review Intelligence System",
        fontsize=13,
        color="#5a6a7d",
    )

    add_card(
        canvas,
        x=0.05,
        y=0.73,
        w=0.40,
        h=0.16,
        accent="#118a87",
        title="Review warehouse",
        big=format_k(total_reviews),
        subtitle="Multilingual tourism reviews in the current dashboard snapshot",
        small=f"Frozen snapshot: {snapshot['frozen_snapshot_date']}",
    )

    add_card(
        canvas,
        x=0.50,
        y=0.73,
        w=0.33,
        h=0.16,
        accent="#d4af63",
        title="Platforms",
        big=str(total_sources),
        subtitle="Google Play, Tripadvisor, and Google Reviews",
        small="Final operational snapshot aligned to mBERT",
    )

    lang_line = "English 16.8K | Chinese 2.4K | Malay 1.3K | Mixed 936"
    add_card(
        canvas,
        x=0.05,
        y=0.53,
        w=0.78,
        h=0.15,
        accent="#118a87",
        title="Language coverage",
        big="EN + ZH + MS + Mixed",
        subtitle=lang_line,
        small=f"Unknown/other: {languages.get('unk', 0)}",
    )

    chart_ax = fig.add_axes([0.08, 0.12, 0.74, 0.30], facecolor="#ffffff")
    for spine in chart_ax.spines.values():
        spine.set_visible(False)
    chart_ax.set_axisbelow(True)
    chart_ax.grid(axis="x", color="#e5ebf2", linewidth=1)

    order = ["google_play", "tripadvisor", "google_reviews"]
    labels = ["Google Play app reviews", "Tripadvisor reviews", "Google Reviews"]
    values = [int(platforms.get(key, 0)) for key in order]
    colors = ["#118a87", "#1fa39f", "#78c9c5"]

    bars = chart_ax.barh(labels, values, color=colors, edgecolor="none", height=0.58)
    chart_ax.invert_yaxis()
    chart_ax.set_title("Most active review sources in the dataset", fontsize=16, color="#25364d", pad=14)
    chart_ax.tick_params(axis="y", labelsize=12, colors="#5b6d82", length=0)
    chart_ax.tick_params(axis="x", labelsize=11, colors="#7a8798")
    chart_ax.set_xlabel("Review count", fontsize=12, color="#66778c")

    max_value = max(values) if values else 1
    chart_ax.set_xlim(0, max_value * 1.18)
    for bar, value in zip(bars, values):
        chart_ax.text(
            value + max_value * 0.015,
            bar.get_y() + bar.get_height() / 2,
            format_k(value),
            va="center",
            ha="left",
            fontsize=12,
            color="#2d4059",
            weight="bold",
        )

    canvas.text(
        0.05,
        0.06,
        "Suggested use: replace the old bullet-list data-source block in methodology slides with this card-based overview.",
        fontsize=11.5,
        color="#6a7889",
    )

    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
