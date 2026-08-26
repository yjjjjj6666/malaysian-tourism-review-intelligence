from __future__ import annotations

from pathlib import Path
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "P2" / "software_engineering_materials" / "v2_final_20260814" / "figures"

FONT_REGULAR = Path("C:/Windows/Fonts/arial.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/arialbd.ttf")
FONT_CJK = Path("C:/Windows/Fonts/msyh.ttc")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT_REGULAR), size)


def cjk_font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_CJK), size)


def text_lines(draw: ImageDraw.ImageDraw, text: str, width: int, size: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=font(size)) <= width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    body: list[str],
    *,
    fill: str = "#F8FAFC",
    outline: str = "#334155",
    title_size: int = 26,
    body_size: int = 21,
) -> None:
    x1, y1, x2, y2 = box
    draw.rounded_rectangle(box, radius=16, fill=fill, outline=outline, width=3)
    draw.text(((x1 + x2) / 2, y1 + 20), title, anchor="ma", font=font(title_size, True), fill="#0F172A")
    draw.line((x1 + 22, y1 + 63, x2 - 22, y1 + 63), fill="#94A3B8", width=2)
    y = y1 + 80
    for item in body:
        for line_index, line in enumerate(text_lines(draw, item, x2 - x1 - 58, body_size)):
            prefix = "• " if line_index == 0 else "  "
            draw.text((x1 + 24, y), prefix + line, font=font(body_size), fill="#1E293B")
            y += body_size + 8
        y += 4


def arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    fill: str = "#334155",
    width: int = 4,
) -> None:
    draw.line((*start, *end), fill=fill, width=width)
    x2, y2 = end
    x1, y1 = start
    if abs(x2 - x1) >= abs(y2 - y1):
        direction = 1 if x2 > x1 else -1
        points = [(x2, y2), (x2 - 14 * direction, y2 - 9), (x2 - 14 * direction, y2 + 9)]
    else:
        direction = 1 if y2 > y1 else -1
        points = [(x2, y2), (x2 - 9, y2 - 14 * direction), (x2 + 9, y2 - 14 * direction)]
    draw.polygon(points, fill=fill)


def build_comparison() -> Path:
    image = Image.new("RGB", (2000, 1166), "white")
    draw = ImageDraw.Draw(image)
    draw.text((1000, 28), "Final v2 Controlled Multi-label Comparison", anchor="mt", font=font(42, True), fill="#0F172A")
    draw.text(
        (1000, 84),
        "The supervised task, split, tokenizer, head, training protocol, and validation-tuned thresholds are matched.",
        anchor="mt",
        font=font(24),
        fill="#475569",
    )

    top_y1, top_y2 = 170, 350
    boxes = [
        (90, top_y1, 580, top_y2),
        (755, top_y1, 1245, top_y2),
        (1420, top_y1, 1910, top_y2),
    ]
    draw_box(draw, boxes[0], "Expanded v2 Benchmark", ["Path A adjudicated data", "Path B locked public held-out", "Native Malay expansion"], fill="#F8FAFC")
    draw_box(draw, boxes[1], "Grouped Supervised Split", ["Topic: 2,583 / 476 / 475", "Gate: 2,987 / 537 / 536", "Cross-split text overlap: zero"], fill="#F8FAFC")
    draw_box(draw, boxes[2], "Matched Decision Rule", ["XLM-R tokenizer", "Same sigmoid multi-label head", "Thresholds selected on validation only"], fill="#F8FAFC")
    arrow(draw, (580, 260), (755, 260))
    arrow(draw, (1245, 260), (1420, 260))

    draw.text((480, 423), "Baseline branch", anchor="ma", font=font(28, True), fill="#334155")
    draw.text((1520, 423), "Proposed branch", anchor="ma", font=font(28, True), fill="#0F766E")
    left = (170, 470, 900, 735)
    right = (1100, 470, 1830, 735)
    draw_box(
        draw,
        left,
        "XLM-R-ML",
        ["Encoder: xlm-roberta-base", "Direct supervised fine-tuning", "Seven-label sigmoid classifier"],
        fill="#EFF6FF",
        outline="#2563EB",
        title_size=31,
        body_size=25,
    )
    draw_box(
        draw,
        right,
        "MY-TourXLM-R-ML v2",
        ["Encoder: MY-TourXLM-R", "30,000-step tourism-domain TAPT", "Same seven-label sigmoid classifier"],
        fill="#ECFDF5",
        outline="#059669",
        title_size=31,
        body_size=25,
    )
    arrow(draw, (1665, 350), (1665, 470))
    draw.line((1665, 390, 535, 390, 535, 470), fill="#334155", width=4)
    draw.polygon([(535, 470), (526, 452), (544, 452)], fill="#334155")

    result = (410, 835, 1590, 1035)
    draw_box(
        draw,
        result,
        "Five-seed Controlled Result",
        [
            "XLM-R-ML: macro-F1 0.6924",
            "MY-TourXLM-R-ML v2: macro-F1 0.7122",
            "Delta +0.0198; paired bootstrap 95% CI [0.0074, 0.0322]; 5/5 seed wins",
        ],
        fill="#FFF7ED",
        outline="#EA580C",
        title_size=31,
        body_size=25,
    )
    draw.line((535, 735, 535, 790, 1000, 790), fill="#334155", width=4)
    draw.line((1465, 735, 1465, 790, 1000, 790), fill="#334155", width=4)
    arrow(draw, (1000, 790), (1000, 835))
    draw.text(
        (1000, 1090),
        "Controlled claim: domain-adapted encoder weights improve the matched supervised v2 comparison.",
        anchor="ma",
        font=font(22),
        fill="#334155",
    )
    draw.text(
        (1000, 1125),
        "Historical unlabelled-text exposure and sensitivity checks are reported separately; no new transformer block is claimed.",
        anchor="ma",
        font=font(20),
        fill="#334155",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "v2_controlled_model_comparison.png"
    image.save(path, quality=95)
    return path


def build_architecture() -> Path:
    image = Image.new("RGB", (1500, 900), "white")
    draw = ImageDraw.Draw(image)
    draw.text((750, 22), "Final v2 Research and Deployment Architecture", anchor="mt", font=font(36, True), fill="#0F172A")
    draw.text(
        (750, 72),
        "The final v2 generation supports both the exposure-qualified controlled claim and the deployed two-stage pipeline.",
        anchor="mt",
        font=font(19),
        fill="#475569",
    )

    draw_box(draw, (45, 135, 285, 350), "1. Sources", ["Google Play", "Tripadvisor", "Google Reviews", "Public restaurant data"], title_size=22, body_size=16)
    draw_box(draw, (335, 135, 590, 350), "2. Benchmark", ["Path A: 2,086", "Path B: 789 locked", "Native Malay: 697", "Cross-split overlap: 0"], title_size=22, body_size=16)
    draw_box(draw, (640, 135, 895, 350), "3. Data Store", ["SQLite reviews.db", "Model evidence", "User study", "Deployment status"], title_size=22, body_size=16)
    arrow(draw, (285, 230), (335, 230))
    arrow(draw, (590, 230), (640, 230))

    draw_box(
        draw,
        (955, 115, 1205, 365),
        "4A. Controlled Claim",
        ["v2 MY-TourXLM-R-ML", "vs v2 XLM-R-ML", "+0.0198 macro-F1", "CI excludes zero", "5/5 seed wins"],
        fill="#FFF7ED",
        outline="#EA580C",
        title_size=22,
        body_size=16,
    )
    arrow(draw, (895, 230), (955, 230))

    draw_box(
        draw,
        (930, 405, 1190, 655),
        "4B. v2 Gate",
        ["Complaint probability", "Threshold 0.625", "No-complaint route", "Path B F1 0.8733"],
        fill="#ECFDF5",
        outline="#059669",
        title_size=22,
        body_size=17,
    )
    draw_box(
        draw,
        (1240, 405, 1470, 655),
        "5. v2 Topic",
        ["Seven labels", "Per-label scores", "Multi-label output", "Management evidence"],
        fill="#ECFEFF",
        outline="#0891B2",
        title_size=22,
        body_size=17,
    )
    draw.line((765, 350, 765, 530, 930, 530), fill="#334155", width=4)
    draw.polygon([(930, 535), (914, 526), (914, 544)], fill="#334155")
    arrow(draw, (1190, 535), (1240, 535))

    draw_box(draw, (45, 690, 315, 875), "6. Robustness", ["Path B public held-out", "Native Malay held-out", "Round 10 domain shift"], title_size=22, body_size=16)
    draw_box(draw, (365, 690, 635, 875), "7. Human Evidence", ["34 questionnaire records", "160 task judgements", "Usability and errors"], title_size=22, body_size=16)
    draw_box(draw, (685, 690, 955, 875), "8. Software Evidence", ["44/44 checks passed", "UTF-8 multilingual cases", "Database and HTTP checks"], title_size=22, body_size=16)
    draw_box(draw, (1005, 690, 1470, 875), "9. Streamlit Interface", ["English, Chinese, Malay and mixed input", "Gate decision, topic scores, and management response"], fill="#EFF6FF", outline="#2563EB", title_size=22, body_size=16)
    arrow(draw, (1355, 655), (1355, 690))
    draw.line((1005, 780, 955, 780), fill="#64748B", width=3)
    draw.line((685, 780, 635, 780), fill="#64748B", width=3)
    draw.line((365, 780, 315, 780), fill="#64748B", width=3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "v2_final_deployment_architecture.png"
    image.save(path, quality=95)
    return path


def build_representative_output() -> Path:
    image = Image.new("RGB", (1440, 1600), "#F8FAFC")
    draw = ImageDraw.Draw(image)
    sidebar_width = 300
    draw.rectangle((0, 0, sidebar_width, 1600), fill="#E2E8F0")
    draw.text((32, 55), "Navigation", font=font(30, True), fill="#0F172A")
    nav_items = ["Home / Research Overview", "Place Intelligence", "Review Intelligence Lab", "Governance & Action Center"]
    for index, item in enumerate(nav_items):
        y = 125 + index * 54
        selected = item == "Review Intelligence Lab"
        if selected:
            draw.rounded_rectangle((24, y - 9, 278, y + 34), radius=11, fill="#DBEAFE")
        draw.ellipse((36, y, 54, y + 18), fill="#2563EB" if selected else "white", outline="#64748B", width=2)
        draw.text((68, y - 2), item, font=font(17, selected), fill="#0F172A")
    draw.text((32, 390), "Deployment", font=font(25, True), fill="#0F172A")
    draw.rounded_rectangle((24, 435, 276, 560), radius=14, fill="white", outline="#94A3B8", width=2)
    draw.text((44, 455), "Complete v2 pipeline", font=font(18, True), fill="#047857")
    draw.text((44, 492), "Gate: MY-TourXLM-R", font=font(16), fill="#334155")
    draw.text((44, 522), "Topic: MY-TourXLM-R-ML", font=font(16), fill="#334155")
    draw.text((32, 620), "Evidence", font=font(25, True), fill="#0F172A")
    draw.text((44, 665), "44 / 44 checks passed", font=font(18, True), fill="#0F766E")
    draw.text((44, 705), "SQLite status: v2 active", font=font(17), fill="#334155")

    x = 350
    draw.text((x, 55), "Malaysian Tourism Review Intelligence System", font=font(38, True), fill="#0F172A")
    draw.text((x, 112), "Final v2 Review Intelligence Lab", font=font(27, True), fill="#1D4ED8")
    draw.text((x, 154), "Supervisor-approved complete gate and topic pipeline", font=font(19), fill="#475569")

    cards = [
        ("Controlled macro-F1", "0.7122"),
        ("95% confidence interval", "[0.0074, 0.0322]"),
        ("Seed wins", "5 / 5"),
    ]
    for index, (label, value) in enumerate(cards):
        left = x + index * 335
        draw.rounded_rectangle((left, 205, left + 305, 320), radius=15, fill="white", outline="#CBD5E1", width=2)
        draw.text((left + 20, 225), label, font=font(17), fill="#64748B")
        draw.text((left + 20, 265), value, font=font(27, True), fill="#0F172A")

    draw.text((x, 375), "Input review", font=font(24, True), fill="#0F172A")
    draw.rounded_rectangle((x, 420, 1375, 565), radius=14, fill="white", outline="#94A3B8", width=2)
    review = "The breakfast was cold，服务很慢，parking susah，dan tandas tidak bersih."
    draw.multiline_text((x + 24, 458), review, font=cjk_font(22), fill="#1E293B", spacing=10)
    draw.rounded_rectangle((x, 595, x + 180, 650), radius=12, fill="#2563EB")
    draw.text((x + 90, 623), "Run Analysis", anchor="mm", font=font(19, True), fill="white")

    draw.text((x, 715), "Stage 1: no-complaint gate", font=font(25, True), fill="#0F172A")
    draw.rounded_rectangle((x, 760, 1375, 900), radius=15, fill="#ECFDF5", outline="#059669", width=2)
    draw.text((x + 25, 785), "Route: COMPLAINT", font=font(24, True), fill="#047857")
    draw.text((x + 25, 830), "Complaint probability: 0.9980", font=font(20), fill="#334155")
    draw.text((x + 420, 830), "Frozen threshold: 0.625", font=font(20), fill="#334155")

    draw.text((x, 960), "Stage 2: multi-label complaint topics", font=font(25, True), fill="#0F172A")
    labels = ["food", "service", "cleanliness", "location_access"]
    chip_x = x
    for label in labels:
        chip_width = int(draw.textlength(label, font=font(20, True))) + 48
        draw.rounded_rectangle((chip_x, 1010, chip_x + chip_width, 1068), radius=15, fill="#DBEAFE", outline="#2563EB", width=2)
        draw.text((chip_x + 24, 1027), label, font=font(20, True), fill="#1E40AF")
        chip_x += chip_width + 18

    draw.rounded_rectangle((x, 1115, 1375, 1340), radius=15, fill="white", outline="#CBD5E1", width=2)
    draw.text((x + 25, 1140), "Management response", font=font(23, True), fill="#0F172A")
    actions = [
        "Check breakfast temperature and holding time.",
        "Review staff response time and service recovery.",
        "Inspect restroom cleaning and verification records.",
        "Improve parking directions and access information.",
    ]
    action_y = 1190
    for action in actions:
        draw.text((x + 30, action_y), "• " + action, font=font(19), fill="#334155")
        action_y += 36

    draw.rounded_rectangle((x, 1390, 1375, 1525), radius=15, fill="#FFF7ED", outline="#EA580C", width=2)
    draw.text((x + 25, 1415), "Evidence note", font=font(21, True), fill="#9A3412")
    note = (
        "Representative output from deterministic regression case EN_ZH_MS_01. "
        "This verifies routing and output format; it is not an accuracy estimate."
    )
    for line_index, line in enumerate(text_lines(draw, note, 960, 18)):
        draw.text((x + 25, 1455 + line_index * 28), line, font=font(18), fill="#7C2D12")

    path = OUT_DIR.parent / "screenshots" / "v2_review_intelligence_lab.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=95)
    return path


def main() -> None:
    print(build_comparison())
    print(build_architecture())
    print("Use scripts/capture_final_v2_thesis_screenshot_20260814.cjs for the live application figure.")


if __name__ == "__main__":
    main()
