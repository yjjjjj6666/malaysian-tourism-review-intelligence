from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSV = ROOT / "data" / "complaint_gold_round4" / "complaint_gold_all_round4.csv"
OUT_DIR = ROOT / "data" / "round5_multilabel_annotation"

RANDOM_SEED = 20260509
TARGET_COUNTS = {
    "zh": 240,
    "ms_related": 160,
    "en": 100,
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

SENTIMENT_LABELS = ["negative", "neutral", "positive", "unclear"]
TOPIC_LABELS_WITH_EMPTY = LABELS + ["no_secondary"]
YES_NO = ["yes", "no", "unclear"]
CONFIDENCE = ["high", "medium", "low"]


CUE_LEXICON = {
    "food": [
        "food",
        "dish",
        "meal",
        "taste",
        "tasteless",
        "cold food",
        "menu",
        "drink",
        "coffee",
        "nasi",
        "makanan",
        "sedap",
        "tak sedap",
        "rasa",
        "食物",
        "菜",
        "味道",
        "难吃",
        "不好吃",
        "餐",
        "饮料",
    ],
    "service": [
        "service",
        "staff",
        "waiter",
        "waitress",
        "rude",
        "slow",
        "queue",
        "waiting",
        "wait",
        "attitude",
        "communication",
        "服务",
        "员工",
        "态度",
        "排队",
        "等待",
        "服务员",
        "staf",
        "layanan",
        "tunggu",
        "beratur",
        "kurang sopan",
    ],
    "facility_condition": [
        "facility",
        "room",
        "broken",
        "old",
        "toilet",
        "aircond",
        "air conditioner",
        "lift",
        "equipment",
        "renovation",
        "smell",
        "smoke",
        "设施",
        "房间",
        "设备",
        "坏",
        "旧",
        "厕所",
        "电梯",
        "kerosakan",
        "rosak",
        "bilik",
        "tandas",
        "lif",
    ],
    "cleanliness": [
        "clean",
        "dirty",
        "dust",
        "stain",
        "smelly",
        "mold",
        "cockroach",
        "bug",
        "hygiene",
        "卫生",
        "脏",
        "干净",
        "灰尘",
        "污渍",
        "蟑螂",
        "霉",
        "kotor",
        "bersih",
        "habuk",
        "lipas",
        "kulat",
    ],
    "value": [
        "price",
        "expensive",
        "overpriced",
        "worth",
        "money",
        "fee",
        "charge",
        "cost",
        "value",
        "贵",
        "价格",
        "不值",
        "值得",
        "收费",
        "性价比",
        "mahal",
        "harga",
        "berbaloi",
        "bayaran",
    ],
    "location_access": [
        "location",
        "parking",
        "transport",
        "traffic",
        "far",
        "hard to find",
        "access",
        "noise",
        "near",
        "远",
        "位置",
        "停车",
        "交通",
        "难找",
        "吵",
        "lokasi",
        "parkir",
        "parking",
        "jauh",
        "sukar cari",
        "bising",
    ],
    "other": [
        "booking",
        "reservation",
        "ticket",
        "refund",
        "photo",
        "dress code",
        "covid",
        "rule",
        "订票",
        "预订",
        "退款",
        "照片",
        "规则",
        "tempahan",
        "tiket",
        "bayar balik",
        "peraturan",
    ],
}


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def detect_cues(text: str) -> tuple[list[str], int]:
    low = text.lower()
    found: list[str] = []
    for label, phrases in CUE_LEXICON.items():
        if any(p.lower() in low for p in phrases):
            found.append(label)
    return found, len(found)


def has_value(row: pd.Series, col: str) -> bool:
    if col not in row:
        return False
    value = row[col]
    if pd.isna(value):
        return False
    return str(value).strip() not in {"", "nan", "None"}


def build_sampling_reason(row: pd.Series) -> str:
    reasons: list[str] = []
    lang = row.get("lang_group_final", "")
    if lang in {"zh", "ms_related"}:
        reasons.append("low_resource_language")
    else:
        reasons.append("english_ambiguous_reference")
    if row.get("cue_label_count", 0) >= 2:
        reasons.append("multiple_topic_cues")
    if bool(row.get("has_old_secondary", False)):
        reasons.append("existing_secondary_topic")
    if row.get("text_len", 0) >= 180:
        reasons.append("long_review")
    if row.get("verified_sentiment", "") == "neu":
        reasons.append("neutral_boundary_case")
    return ";".join(reasons)


def balanced_top_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()

    strata_cols = ["domain", "verified_complaint_topic"]
    groups = list(df.groupby(strata_cols, dropna=False))
    allocations: dict[tuple[object, ...], int] = {}

    for key, group in groups:
        share = len(group) / len(df)
        allocations[key if isinstance(key, tuple) else (key,)] = max(1, int(round(n * share)))

    while sum(allocations.values()) > n:
        largest_key = max(allocations, key=lambda k: allocations[k])
        if allocations[largest_key] > 1:
            allocations[largest_key] -= 1
        else:
            break

    selected_parts: list[pd.DataFrame] = []
    for key, group in groups:
        norm_key = key if isinstance(key, tuple) else (key,)
        take = min(allocations.get(norm_key, 0), len(group))
        if take <= 0:
            continue
        ranked = group.sort_values(
            ["sampling_score", "cue_label_count", "text_len", "row_num"],
            ascending=[False, False, False, True],
        )
        # Take from a strong candidate pool instead of pure top-k so the sample is not too repetitive.
        candidate_pool = ranked.head(max(take * 3, take))
        selected_parts.append(candidate_pool.sample(n=take, random_state=seed))

    selected = pd.concat(selected_parts, ignore_index=False) if selected_parts else df.head(0)
    selected_ids = set(selected.index)

    if len(selected) < n:
        remainder = df.loc[~df.index.isin(selected_ids)].sort_values(
            ["sampling_score", "cue_label_count", "text_len", "row_num"],
            ascending=[False, False, False, True],
        )
        selected = pd.concat([selected, remainder.head(n - len(selected))], ignore_index=False)
    elif len(selected) > n:
        selected = selected.sort_values(
            ["sampling_score", "cue_label_count", "text_len", "row_num"],
            ascending=[False, False, False, True],
        ).head(n)

    return selected.copy()


def build_pack() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SOURCE_CSV)
    df["text"] = df["text"].map(normalize_text)
    df = df[df["text"].str.len() > 0].copy()
    df = df[df["lang_group_final"].isin(TARGET_COUNTS)].copy()
    df = df[df["verified_sentiment"].isin(["neg", "neu"])].copy()

    cue_info = df["text"].map(detect_cues)
    df["cue_labels_detected"] = cue_info.map(lambda x: ";".join(x[0]))
    df["cue_label_count"] = cue_info.map(lambda x: x[1])
    df["has_old_secondary"] = df.apply(lambda r: has_value(r, "secondary_topic_optional"), axis=1)
    df["text_len"] = df["text"].str.len()
    df["sampling_score"] = (
        df["cue_label_count"] * 4
        + df["has_old_secondary"].astype(int) * 8
        + (df["text_len"] >= 180).astype(int) * 2
        + (df["verified_sentiment"] == "neu").astype(int)
    )

    selected_parts: list[pd.DataFrame] = []
    for lang, target_n in TARGET_COUNTS.items():
        lang_df = df[df["lang_group_final"] == lang].copy()
        if lang == "en":
            # English is abundant, so use it mainly for high-risk multi-label / ambiguity cases.
            lang_df = lang_df[
                (lang_df["cue_label_count"] >= 2)
                | (lang_df["has_old_secondary"])
                | (lang_df["text_len"] >= 220)
            ].copy()
        part = balanced_top_sample(lang_df, target_n, RANDOM_SEED + len(selected_parts))
        if lang == "zh":
            part["sampling_bucket"] = "zh_targeted"
        elif lang == "ms_related":
            part["sampling_bucket"] = "ms_related_targeted"
        else:
            part["sampling_bucket"] = "en_multilabel_ambiguous"
        selected_parts.append(part)

    selected = pd.concat(selected_parts, ignore_index=True)
    selected = selected.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    selected.insert(0, "round5_id", [f"R5-{i:04d}" for i in range(1, len(selected) + 1)])
    selected["sampling_reason"] = selected.apply(build_sampling_reason, axis=1)

    worksheet_cols = [
        "round5_id",
        "sampling_bucket",
        "text",
        "lang_group_final",
        "domain",
        "rating",
        "source",
        "item_name",
        "city",
        "sampling_reason",
        "cue_label_count",
        "cue_labels_detected",
    ]
    worksheet = selected[worksheet_cols].copy()
    for col in [
        "round5_sentiment",
        "round5_primary_topic",
        "round5_secondary_topic_optional",
        "round5_third_topic_optional",
        "is_multi_label",
        "annotation_confidence",
        "needs_adjudication",
        "annotator_notes",
    ]:
        worksheet[col] = ""

    key_cols = [
        "round5_id",
        "row_num",
        "verified_lang",
        "verified_sentiment",
        "verified_complaint_topic",
        "secondary_topic_optional",
        "annotation_confidence",
        "candidate_topic",
        "candidate_reason",
        "source_pack",
        "source_pool",
        "review_date",
        "page_url",
        "resolved_url",
        "text_key",
        "round4_sheet",
        "round4_local_id",
        "gold_round",
        "notes",
        "text",
    ]
    existing_key_cols = [c for c in key_cols if c in selected.columns]
    keys = selected[existing_key_cols].copy()

    summary = {
        "created_for": "Round 5 targeted multi-label complaint-topic annotation",
        "source_csv": str(SOURCE_CSV.relative_to(ROOT)),
        "sampling_seed": RANDOM_SEED,
        "n_rows": int(len(worksheet)),
        "target_counts": TARGET_COUNTS,
        "actual_counts_by_language": worksheet["lang_group_final"].value_counts().sort_index().to_dict(),
        "actual_counts_by_domain": worksheet["domain"].value_counts().sort_index().to_dict(),
        "actual_counts_by_bucket": worksheet["sampling_bucket"].value_counts().sort_index().to_dict(),
        "cue_label_count_distribution": worksheet["cue_label_count"].value_counts().sort_index().to_dict(),
        "old_label_distribution_hidden_in_keys_only": {
            "verified_sentiment": keys["verified_sentiment"].value_counts(dropna=False).sort_index().to_dict()
            if "verified_sentiment" in keys
            else {},
            "verified_complaint_topic": keys["verified_complaint_topic"].value_counts(dropna=False).sort_index().to_dict()
            if "verified_complaint_topic" in keys
            else {},
        },
        "important_warning": "The worksheet intentionally excludes old gold labels. Use the keys file only after first-pass annotation.",
    }

    worksheet_csv = OUT_DIR / "round5_multilabel_annotation_worksheet.csv"
    keys_csv = OUT_DIR / "round5_multilabel_annotation_keys.csv"
    summary_json = OUT_DIR / "round5_multilabel_annotation_summary.json"
    xlsx_path = OUT_DIR / "round5_multilabel_annotation_pack.xlsx"
    instructions_md = OUT_DIR / "ROUND5_ANNOTATION_INSTRUCTIONS.md"

    worksheet.to_csv(worksheet_csv, index=False, encoding="utf-8-sig")
    keys.to_csv(keys_csv, index=False, encoding="utf-8-sig")
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    write_instructions(instructions_md)
    write_excel_pack(xlsx_path, worksheet, keys, summary)

    return {
        "worksheet_csv": str(worksheet_csv),
        "keys_csv": str(keys_csv),
        "summary_json": str(summary_json),
        "xlsx_path": str(xlsx_path),
        "instructions_md": str(instructions_md),
        "summary": summary,
    }


def write_instructions(path: Path) -> None:
    text = """# Round 5 Multi-label Annotation Instructions

This worksheet is for manual multi-label complaint-topic annotation.

## What to fill

Fill only these columns:

1. `round5_sentiment`
2. `round5_primary_topic`
3. `round5_secondary_topic_optional`
4. `round5_third_topic_optional`
5. `is_multi_label`
6. `annotation_confidence`
7. `needs_adjudication`
8. `annotator_notes`

Do not edit `text`, `lang_group_final`, `domain`, `source`, or other metadata columns.

## Sentiment labels

- `negative`: the review clearly complains or expresses dissatisfaction.
- `neutral`: the review is factual, mixed, or weakly negative without a clear emotional complaint.
- `positive`: the review clearly praises the service or experience.
- `unclear`: use only when the sentiment cannot be judged from the text.

## Complaint topic labels

- `food`: food quality, taste, menu, drinks, dish freshness.
- `service`: staff attitude, waiting time, queue, communication, complaint handling.
- `facility_condition`: room, building, equipment, broken items, old furniture, smell, lift, toilet condition.
- `cleanliness`: dirt, stains, pests, mold, hygiene problems.
- `value`: price, expensive, hidden fee, value for money.
- `location_access`: location, parking, transport, hard to find, access, outside noise.
- `other`: booking, ticketing, refund, photo mismatch, rules, or anything that does not fit above.

## Multi-label rule

If a review contains more than one real complaint, assign more than one topic.

Example: "Food was cold, staff were rude, and the room was dirty."

- primary topic: `food`
- secondary topic: `service`
- third topic: `cleanliness`
- is_multi_label: `yes`

If the review has only one topic:

- fill `round5_primary_topic`
- set secondary and third topic to `no_secondary`
- set `is_multi_label` to `no`

## Confidence and adjudication

- `annotation_confidence = high`: the label is clear.
- `annotation_confidence = medium`: the label is mostly clear, but another label is possible.
- `annotation_confidence = low`: the label is uncertain.
- `needs_adjudication = yes`: use this when another person should review the row.

## Important

The old gold labels are not shown in the worksheet. This is intentional. Do not open the keys file until the first-pass annotation is finished.
"""
    path.write_text(text, encoding="utf-8")


def write_excel_pack(path: Path, worksheet: pd.DataFrame, keys: pd.DataFrame, summary: dict) -> None:
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        worksheet.to_excel(writer, sheet_name="Worksheet", index=False)

        codebook_rows = [
            ["Sentiment", "negative", "clear complaint or dissatisfaction"],
            ["Sentiment", "neutral", "factual, mixed, or no clear positive/negative tone"],
            ["Sentiment", "positive", "clear praise or satisfaction"],
            ["Sentiment", "unclear", "sentiment cannot be judged"],
            ["Topic", "food", "food quality, taste, menu, drinks, dish freshness"],
            ["Topic", "service", "staff attitude, waiting time, queue, communication, complaint handling"],
            ["Topic", "facility_condition", "room, building, equipment, broken items, old furniture, smell, lift, toilet condition"],
            ["Topic", "cleanliness", "dirt, stains, pests, mold, hygiene problems"],
            ["Topic", "value", "price, expensive, hidden fee, value for money"],
            ["Topic", "location_access", "location, parking, transport, hard to find, access, outside noise"],
            ["Topic", "other", "booking, ticketing, refund, photo mismatch, rules, or anything else"],
            ["Topic", "no_secondary", "use only in secondary/third topic columns when no extra topic exists"],
        ]
        pd.DataFrame(codebook_rows, columns=["Type", "Label", "Meaning"]).to_excel(
            writer, sheet_name="Codebook", index=False
        )

        summary_rows = [
            ["n_rows", summary["n_rows"]],
            ["sampling_seed", summary["sampling_seed"]],
            ["warning", summary["important_warning"]],
        ]
        for key, counts in [
            ("language", summary["actual_counts_by_language"]),
            ("domain", summary["actual_counts_by_domain"]),
            ("bucket", summary["actual_counts_by_bucket"]),
            ("cue_label_count", summary["cue_label_count_distribution"]),
        ]:
            for label, value in counts.items():
                summary_rows.append([f"{key}:{label}", value])
        pd.DataFrame(summary_rows, columns=["Item", "Value"]).to_excel(writer, sheet_name="Summary", index=False)

        keys.to_excel(writer, sheet_name="Keys_Metadata", index=False)

        workbook = writer.book
        ws = writer.sheets["Worksheet"]
        codebook_ws = writer.sheets["Codebook"]
        summary_ws = writer.sheets["Summary"]
        keys_ws = writer.sheets["Keys_Metadata"]

        header_fmt = workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1})
        fill_fmt = workbook.add_format({"bg_color": "#FFF2CC", "border": 1})
        text_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})
        meta_fmt = workbook.add_format({"bg_color": "#EAF4F4", "border": 1})

        for col_idx, col_name in enumerate(worksheet.columns):
            ws.write(0, col_idx, col_name, header_fmt)
            if col_name == "text":
                ws.set_column(col_idx, col_idx, 60, text_fmt)
            elif col_name in {
                "round5_sentiment",
                "round5_primary_topic",
                "round5_secondary_topic_optional",
                "round5_third_topic_optional",
                "is_multi_label",
                "annotation_confidence",
                "needs_adjudication",
                "annotator_notes",
            }:
                ws.set_column(col_idx, col_idx, 24, fill_fmt)
            else:
                ws.set_column(col_idx, col_idx, 18, meta_fmt)

        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, len(worksheet), len(worksheet.columns) - 1)

        col_index = {name: i for i, name in enumerate(worksheet.columns)}
        add_list_validation(ws, col_index["round5_sentiment"], SENTIMENT_LABELS, len(worksheet))
        add_list_validation(ws, col_index["round5_primary_topic"], LABELS, len(worksheet))
        add_list_validation(ws, col_index["round5_secondary_topic_optional"], TOPIC_LABELS_WITH_EMPTY, len(worksheet))
        add_list_validation(ws, col_index["round5_third_topic_optional"], TOPIC_LABELS_WITH_EMPTY, len(worksheet))
        add_list_validation(ws, col_index["is_multi_label"], YES_NO, len(worksheet))
        add_list_validation(ws, col_index["annotation_confidence"], CONFIDENCE, len(worksheet))
        add_list_validation(ws, col_index["needs_adjudication"], YES_NO, len(worksheet))

        for sheet in [codebook_ws, summary_ws, keys_ws]:
            sheet.freeze_panes(1, 0)
            sheet.autofilter(0, 0, 1, 1)
            sheet.set_column(0, 0, 28)
            sheet.set_column(1, 3, 60)

        keys_ws.hide()


def add_list_validation(ws, col: int, values: list[str], n_rows: int) -> None:
    ws.data_validation(
        1,
        col,
        n_rows,
        col,
        {
            "validate": "list",
            "source": values,
            "input_title": "Choose a value",
            "input_message": ", ".join(values),
        },
    )


def main() -> None:
    outputs = build_pack()
    print(json.dumps(outputs["summary"], ensure_ascii=False, indent=2))
    print("Wrote:")
    for key in ["xlsx_path", "worksheet_csv", "keys_csv", "summary_json", "instructions_md"]:
        print(f"- {outputs[key]}")


if __name__ == "__main__":
    main()
