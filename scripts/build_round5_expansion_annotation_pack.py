from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSV = ROOT / "data" / "complaint_gold_round4" / "complaint_gold_all_round4.csv"
VAL_CSV = ROOT / "data" / "complaint_gold_round4" / "complaint_gold_neg_only_val.csv"
TEST_CSV = ROOT / "data" / "complaint_gold_round4" / "complaint_gold_neg_only_test.csv"
AUDIT_CSV = ROOT / "data" / "complaint_gold_round4" / "complaint_gold_natural_audit_neg_only.csv"
ROUND5_FINAL_CSV = ROOT / "data" / "round5_multilabel_annotation" / "final_gold_2026-05-12" / "round5_multilabel_final_gold_500.csv"
OUT_DIR = ROOT / "data" / "round5_multilabel_annotation" / "expansion_2026-05-13"

RANDOM_SEED = 20260513
TARGET_TOTAL = 1000
TARGET_BY_LANG = {
    "zh": 400,
    "ms_related": 300,
    "en": 300,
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
        "food", "dish", "meal", "taste", "tasteless", "cold food", "menu", "drink", "coffee",
        "makanan", "sedap", "tak sedap", "rasa", "minuman",
        "食物", "菜", "味道", "难吃", "不好吃", "饮料", "早餐",
    ],
    "service": [
        "service", "staff", "waiter", "waitress", "rude", "slow", "queue", "waiting", "wait",
        "attitude", "communication", "staf", "layanan", "tunggu", "beratur", "kurang sopan",
        "服务", "员工", "态度", "排队", "等待", "前台", "客服",
    ],
    "facility_condition": [
        "facility", "room", "broken", "old", "toilet", "aircond", "air conditioner", "lift",
        "equipment", "renovation", "smell", "smoke", "rosak", "bilik", "tandas", "lif",
        "设施", "房间", "设备", "坏", "旧", "厕所", "电梯", "空调", "味道",
    ],
    "cleanliness": [
        "clean", "dirty", "dust", "stain", "smelly", "mold", "cockroach", "bug", "hygiene",
        "kotor", "bersih", "habuk", "lipas", "kulat",
        "卫生", "脏", "干净", "灰尘", "污渍", "蟑螂", "霉",
    ],
    "value": [
        "price", "expensive", "overpriced", "worth", "money", "fee", "charge", "cost", "value",
        "mahal", "harga", "berbaloi", "bayaran",
        "贵", "价格", "不值", "值得", "收费", "性价比",
    ],
    "location_access": [
        "location", "parking", "transport", "traffic", "far", "hard to find", "access", "noise",
        "lokasi", "parkir", "jauh", "sukar cari", "bising",
        "远", "位置", "停车", "交通", "难找", "吵", "入口",
    ],
    "other": [
        "booking", "reservation", "ticket", "refund", "photo", "dress code", "covid", "rule",
        "tempahan", "tiket", "bayar balik", "peraturan",
        "订票", "预订", "退款", "照片", "规则", "门票",
    ],
}


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def stable_row_key(df: pd.DataFrame) -> pd.Series:
    if "text_key" in df.columns:
        return df["text_key"].astype(str)
    if "row_num" in df.columns:
        return df["row_num"].astype(str)
    return df["text"].map(normalize_text).str.lower()


def detect_cues(text: str) -> tuple[list[str], int]:
    low = text.lower()
    found: list[str] = []
    for label, phrases in CUE_LEXICON.items():
        if any(phrase.lower() in low for phrase in phrases):
            found.append(label)
    return found, len(found)


def read_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if "text" not in df.columns:
        return set()
    return set(stable_row_key(df))


def has_value(row: pd.Series, col: str) -> bool:
    if col not in row:
        return False
    value = row[col]
    if pd.isna(value):
        return False
    return str(value).strip() not in {"", "nan", "None", "no_secondary"}


def sampling_reason(row: pd.Series) -> str:
    reasons: list[str] = []
    lang = str(row.get("lang_group_final", ""))
    if lang in {"zh", "ms_related"}:
        reasons.append("low_resource_language")
    if int(row.get("cue_label_count", 0)) >= 2:
        reasons.append("multiple_topic_cues")
    if bool(row.get("has_old_secondary", False)):
        reasons.append("existing_secondary_hint")
    if int(row.get("text_len", 0)) >= 180:
        reasons.append("long_review")
    if str(row.get("verified_sentiment", "")) == "neu":
        reasons.append("neutral_boundary_case")
    if not reasons:
        reasons.append("standard_training_candidate")
    return ";".join(reasons)


def select_balanced(candidates: pd.DataFrame) -> pd.DataFrame:
    selected_parts: list[pd.DataFrame] = []
    used_index: set[int] = set()

    for lang, target in TARGET_BY_LANG.items():
        lang_df = candidates[candidates["lang_group_final"].astype(str).eq(lang)].copy()
        if lang_df.empty:
            continue
        ranked = lang_df.sort_values(
            ["sampling_score", "cue_label_count", "text_len", "row_num"],
            ascending=[False, False, False, True],
        )
        take = min(target, len(ranked))
        pool = ranked.head(max(take * 2, take))
        part = pool.sample(n=take, random_state=RANDOM_SEED + len(selected_parts))
        selected_parts.append(part)
        used_index.update(part.index.tolist())

    selected = pd.concat(selected_parts, ignore_index=False) if selected_parts else candidates.head(0)
    if len(selected) < TARGET_TOTAL:
        remainder = candidates.loc[~candidates.index.isin(used_index)].sort_values(
            ["sampling_score", "cue_label_count", "text_len", "row_num"],
            ascending=[False, False, False, True],
        )
        selected = pd.concat([selected, remainder.head(TARGET_TOTAL - len(selected))], ignore_index=False)

    if len(selected) > TARGET_TOTAL:
        selected = selected.sort_values(
            ["sampling_score", "cue_label_count", "text_len", "row_num"],
            ascending=[False, False, False, True],
        ).head(TARGET_TOTAL)
    return selected.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)


def build_pack() -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(SOURCE_CSV)
    source["text"] = source["text"].map(normalize_text)
    source = source[source["text"].str.len() > 0].copy()
    source["_row_key"] = stable_row_key(source)

    excluded_keys = set()
    for path in [ROUND5_FINAL_CSV, VAL_CSV, TEST_CSV, AUDIT_CSV]:
        excluded_keys.update(read_keys(path))

    candidates = source[
        source["lang_group_final"].isin(TARGET_BY_LANG)
        & source["verified_sentiment"].isin(["neg", "neu"])
        & ~source["_row_key"].isin(excluded_keys)
    ].copy()

    cue_info = candidates["text"].map(detect_cues)
    candidates["cue_labels_detected"] = cue_info.map(lambda item: ";".join(item[0]))
    candidates["cue_label_count"] = cue_info.map(lambda item: item[1])
    candidates["has_old_secondary"] = candidates.apply(lambda row: has_value(row, "secondary_topic_optional"), axis=1)
    candidates["text_len"] = candidates["text"].str.len()
    candidates["sampling_score"] = (
        candidates["cue_label_count"] * 4
        + candidates["has_old_secondary"].astype(int) * 8
        + (candidates["text_len"] >= 180).astype(int) * 2
        + (candidates["verified_sentiment"] == "neu").astype(int)
        + candidates["lang_group_final"].astype(str).isin(["zh", "ms_related"]).astype(int) * 2
    )
    candidates["sampling_reason"] = candidates.apply(sampling_reason, axis=1)
    candidates["sampling_bucket"] = candidates["lang_group_final"].map(
        {
            "zh": "zh_expansion",
            "ms_related": "ms_related_expansion",
            "en": "en_multilabel_candidate",
        }
    )

    selected = select_balanced(candidates)
    selected.insert(0, "round5_expansion_id", [f"R5E-{i:04d}" for i in range(1, len(selected) + 1)])

    worksheet_cols = [
        "round5_expansion_id",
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
        "text_len",
    ]
    worksheet_cols = [col for col in worksheet_cols if col in selected.columns]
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
        "round5_expansion_id",
        "row_num",
        "text_key",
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
        "round4_sheet",
        "round4_local_id",
        "gold_round",
        "notes",
        "text",
    ]
    keys = selected[[col for col in key_cols if col in selected.columns]].copy()

    summary = {
        "created_for": "Round 5 expansion multi-label annotation",
        "source_csv": str(SOURCE_CSV.relative_to(ROOT)),
        "sampling_seed": RANDOM_SEED,
        "target_total": TARGET_TOTAL,
        "n_candidates_after_exclusion": int(len(candidates)),
        "n_rows": int(len(worksheet)),
        "excluded_sources": {
            "round5_final_gold_500": str(ROUND5_FINAL_CSV.relative_to(ROOT)),
            "round4_val": str(VAL_CSV.relative_to(ROOT)),
            "round4_test": str(TEST_CSV.relative_to(ROOT)),
            "round4_natural_audit": str(AUDIT_CSV.relative_to(ROOT)),
        },
        "target_by_language": TARGET_BY_LANG,
        "actual_counts_by_language": worksheet["lang_group_final"].value_counts().sort_index().to_dict(),
        "actual_counts_by_domain": worksheet["domain"].value_counts().sort_index().to_dict() if "domain" in worksheet else {},
        "actual_counts_by_bucket": worksheet["sampling_bucket"].value_counts().sort_index().to_dict(),
        "cue_label_count_distribution": worksheet["cue_label_count"].value_counts().sort_index().to_dict(),
        "important_warning": "Give only the worksheet or xlsx pack to annotators. Do not give the keys CSV because it contains old labels.",
    }

    worksheet_csv = OUT_DIR / "round5_expansion_annotation_worksheet_1000.csv"
    keys_csv = OUT_DIR / "round5_expansion_annotation_keys_do_not_share.csv"
    summary_json = OUT_DIR / "round5_expansion_annotation_summary.json"
    xlsx_path = OUT_DIR / "round5_expansion_annotation_pack_1000_with_keys_internal.xlsx"
    annotator_xlsx_path = OUT_DIR / "round5_expansion_annotation_for_annotators_1000.xlsx"
    instructions_md = OUT_DIR / "ROUND5_EXPANSION_ANNOTATOR_INSTRUCTIONS_CN.md"

    worksheet.to_csv(worksheet_csv, index=False, encoding="utf-8-sig")
    keys.to_csv(keys_csv, index=False, encoding="utf-8-sig")
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_instructions(instructions_md)
    write_excel_pack(xlsx_path, worksheet, keys, summary, include_keys=True)
    write_excel_pack(annotator_xlsx_path, worksheet, keys, summary, include_keys=False)

    return {
        "xlsx_path": str(xlsx_path),
        "annotator_xlsx_path": str(annotator_xlsx_path),
        "worksheet_csv": str(worksheet_csv),
        "keys_csv": str(keys_csv),
        "summary_json": str(summary_json),
        "instructions_md": str(instructions_md),
        "summary": summary,
    }


def write_instructions(path: Path) -> None:
    text = """# Round 5 Expansion 多标签标注说明

你只需要看 `Worksheet` 表，不要看 keys 文件。

## 你需要填写的列

1. `round5_sentiment`
2. `round5_primary_topic`
3. `round5_secondary_topic_optional`
4. `round5_third_topic_optional`
5. `is_multi_label`
6. `annotation_confidence`
7. `needs_adjudication`
8. `annotator_notes`

不要改 `text`、`lang_group_final`、`domain`、`source`、`item_name` 等原始列。

## Sentiment 怎么填

- `negative`: 明显不满意、抱怨、差评。
- `neutral`: 主要是事实描述，或语气混合，没有明显好评或差评。
- `positive`: 明显满意、夸奖、好评。
- `unclear`: 真的看不出来才用。

## Topic 怎么填

- `food`: 食物、味道、菜单、饮料、菜品新鲜度。
- `service`: 员工态度、等待时间、排队、沟通、客服处理。
- `facility_condition`: 房间、建筑、设备、空调、电梯、厕所、设施旧/坏/有味道。
- `cleanliness`: 卫生、脏、污渍、虫子、霉、灰尘。
- `value`: 价格、贵、不值、隐藏收费、性价比。
- `location_access`: 位置、停车、交通、难找、入口、外部噪音。
- `other`: 订票、预订、退款、照片不符、规则、其他不适合以上类别的问题。

## 多标签规则

如果一条评论里有多个真实问题，就标多个 topic。

例子：
`Food was cold, staff were rude, and the room was dirty.`

- primary topic: `food`
- secondary topic: `service`
- third topic: `cleanliness`
- is_multi_label: `yes`

如果只有一个问题：

- primary topic 填对应类别
- secondary topic 填 `no_secondary`
- third topic 填 `no_secondary`
- is_multi_label 填 `no`

如果是好评但没有投诉：

- sentiment 填 `positive`
- primary topic 选择评论最接近讨论的方面。如果完全没有具体方面，填 `other`
- secondary / third 填 `no_secondary`
- is_multi_label 填 `no`
- annotator_notes 写 `positive/no complaint`

## Confidence 和 adjudication

- `annotation_confidence = high`: 很确定。
- `annotation_confidence = medium`: 基本确定，但另一个标签也有可能。
- `annotation_confidence = low`: 不确定。
- `needs_adjudication = yes`: 希望之后再人工复核。
- `needs_adjudication = no`: 不需要复核。
"""
    path.write_text(text, encoding="utf-8")


def add_list_validation(ws, col: int, values: list[str], n_rows: int) -> None:
    ws.data_validation(
        1,
        col,
        n_rows,
        col,
        {
            "validate": "list",
            "source": values,
            "input_title": "Choose one value",
            "input_message": ", ".join(values),
        },
    )


def write_excel_pack(path: Path, worksheet: pd.DataFrame, keys: pd.DataFrame, summary: dict[str, object], include_keys: bool) -> None:
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        worksheet.to_excel(writer, sheet_name="Worksheet", index=False)
        codebook_rows = [
            ["Sentiment", "negative", "明显不满意、抱怨、差评"],
            ["Sentiment", "neutral", "事实描述、混合语气、没有明显好评或差评"],
            ["Sentiment", "positive", "明显满意、夸奖、好评"],
            ["Sentiment", "unclear", "无法判断"],
            ["Topic", "food", "食物、味道、菜单、饮料、菜品新鲜度"],
            ["Topic", "service", "员工态度、等待时间、排队、沟通、客服处理"],
            ["Topic", "facility_condition", "房间、建筑、设备、空调、电梯、厕所、设施旧/坏/有味道"],
            ["Topic", "cleanliness", "卫生、脏、污渍、虫子、霉、灰尘"],
            ["Topic", "value", "价格、贵、不值、隐藏收费、性价比"],
            ["Topic", "location_access", "位置、停车、交通、难找、入口、外部噪音"],
            ["Topic", "other", "订票、预订、退款、照片不符、规则、其他"],
            ["Topic", "no_secondary", "只用于第二/第三主题，表示没有额外主题"],
        ]
        pd.DataFrame(codebook_rows, columns=["Type", "Label", "Meaning"]).to_excel(writer, sheet_name="Codebook", index=False)

        instruction_rows = [
            ["Step", "Instruction"],
            ["1", "Read the text column carefully."],
            ["2", "Fill sentiment, primary topic, optional secondary/third topics, multi-label flag, confidence, and adjudication flag."],
            ["3", "Use no_secondary when there is no second or third topic."],
            ["4", "Do not edit metadata columns."],
            ["5", "Do not open the hidden Keys_Metadata sheet during first-pass annotation."],
        ]
        pd.DataFrame(instruction_rows[1:], columns=instruction_rows[0]).to_excel(writer, sheet_name="Instructions", index=False)

        summary_rows = [["Item", "Value"], ["n_rows", summary["n_rows"]], ["sampling_seed", summary["sampling_seed"]]]
        for key, counts in [
            ("language", summary["actual_counts_by_language"]),
            ("domain", summary["actual_counts_by_domain"]),
            ("bucket", summary["actual_counts_by_bucket"]),
            ("cue_label_count", summary["cue_label_count_distribution"]),
        ]:
            for label, value in counts.items():
                summary_rows.append([f"{key}:{label}", value])
        pd.DataFrame(summary_rows[1:], columns=summary_rows[0]).to_excel(writer, sheet_name="Summary", index=False)
        if include_keys:
            keys.to_excel(writer, sheet_name="Keys_Metadata", index=False)

        workbook = writer.book
        ws = writer.sheets["Worksheet"]
        header_fmt = workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1})
        fill_fmt = workbook.add_format({"bg_color": "#FFF2CC", "border": 1, "text_wrap": True, "valign": "top"})
        text_fmt = workbook.add_format({"text_wrap": True, "valign": "top"})
        meta_fmt = workbook.add_format({"bg_color": "#EAF4F4", "border": 1, "text_wrap": True, "valign": "top"})

        fill_cols = {
            "round5_sentiment",
            "round5_primary_topic",
            "round5_secondary_topic_optional",
            "round5_third_topic_optional",
            "is_multi_label",
            "annotation_confidence",
            "needs_adjudication",
            "annotator_notes",
        }
        for col_idx, col_name in enumerate(worksheet.columns):
            ws.write(0, col_idx, col_name, header_fmt)
            if col_name == "text":
                ws.set_column(col_idx, col_idx, 70, text_fmt)
            elif col_name in fill_cols:
                ws.set_column(col_idx, col_idx, 24, fill_fmt)
            else:
                ws.set_column(col_idx, col_idx, 18, meta_fmt)

        ws.freeze_panes(1, 0)
        ws.autofilter(0, 0, len(worksheet), len(worksheet.columns) - 1)

        col_index = {name: idx for idx, name in enumerate(worksheet.columns)}
        add_list_validation(ws, col_index["round5_sentiment"], SENTIMENT_LABELS, len(worksheet))
        add_list_validation(ws, col_index["round5_primary_topic"], LABELS, len(worksheet))
        add_list_validation(ws, col_index["round5_secondary_topic_optional"], TOPIC_LABELS_WITH_EMPTY, len(worksheet))
        add_list_validation(ws, col_index["round5_third_topic_optional"], TOPIC_LABELS_WITH_EMPTY, len(worksheet))
        add_list_validation(ws, col_index["is_multi_label"], YES_NO, len(worksheet))
        add_list_validation(ws, col_index["annotation_confidence"], CONFIDENCE, len(worksheet))
        add_list_validation(ws, col_index["needs_adjudication"], YES_NO, len(worksheet))

        sheet_names = ["Codebook", "Instructions", "Summary"]
        if include_keys:
            sheet_names.append("Keys_Metadata")
        for sheet_name in sheet_names:
            sheet = writer.sheets[sheet_name]
            sheet.freeze_panes(1, 0)
            sheet.autofilter(0, 0, 1, 1)
            sheet.set_column(0, 0, 28)
            sheet.set_column(1, 3, 70)
        if include_keys:
            writer.sheets["Keys_Metadata"].hide()


def main() -> None:
    outputs = build_pack()
    print(json.dumps(outputs["summary"], ensure_ascii=False, indent=2))
    print("Wrote:")
    for key in ["annotator_xlsx_path", "xlsx_path", "worksheet_csv", "keys_csv", "summary_json", "instructions_md"]:
        print(f"- {outputs[key]}")


if __name__ == "__main__":
    main()
