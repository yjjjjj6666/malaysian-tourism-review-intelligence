"""Build Round 11 targeted annotation worksheet.

Round 11 targets the user-study and Round 10 weaknesses:
- no_complaint gate examples;
- `other` subtype refinement;
- `location_access` hard negatives;
- cleanliness and facility_condition support;
- low-resource language rows;
- place-based Google Reviews / Tripadvisor examples.

The pack avoids using Round 9 test/audit or Round 10 final gold as training
inputs. It uses unannotated new-audit candidates plus Round 9 train rows only.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "p2_round11_targeted_repair"

NEW_CANDIDATE_FILES = [
    ROOT / "data" / "new_audit_like_2026" / "candidates" / "google_play_new_audit_like_candidates.csv",
    ROOT / "data" / "new_audit_like_2026" / "candidates" / "google_reviews_new_audit_like_candidates.csv",
    ROOT / "data" / "new_audit_like_2026" / "candidates" / "tripadvisor_new_audit_like_candidates.csv",
]
ROUND10_USED = ROOT / "data" / "new_audit_like_2026" / "annotation" / "round10_new_audit_like_gold.csv"
ROUND9_TRAIN = ROOT / "data" / "complaint_multilabel_round9_targeted_eval" / "train.csv"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
PRIMARY_LABEL_CHOICES = LABELS + ["no_complaint", "unclear"]
SECONDARY_CHOICES = LABELS + ["no_secondary", "unclear"]
OTHER_SUBTYPES = [
    "no_other",
    "booking_issue",
    "refund_or_payment_issue",
    "policy_or_rule_issue",
    "app_or_platform_issue",
    "safety_or_trust_issue",
    "photo_or_listing_mismatch",
    "crowd_or_queue_issue",
    "weather_or_external_issue",
    "mixed_unclear_issue",
    "true_other",
]
YES_NO_UNCLEAR = ["yes", "no", "unclear"]
LOCATION_CHOICES = ["yes", "no", "not_applicable", "unclear"]
CONFIDENCE_CHOICES = ["high", "medium", "low"]


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def normalize_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text: str) -> str:
    return hashlib.sha1(normalize_text(text).lower().encode("utf-8")).hexdigest()


def contains_any(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(term in low for term in terms)


def parse_labels(value: object) -> set[str]:
    if pd.isna(value):
        return set()
    return {part.strip() for part in str(value).split(";") if part.strip()}


def build_new_candidate_pool() -> pd.DataFrame:
    frames = []
    for path in NEW_CANDIDATE_FILES:
        df = read_csv(path)
        if df.empty:
            continue
        frames.append(df)
    if not frames:
        return pd.DataFrame()

    pool = pd.concat(frames, ignore_index=True, sort=False)
    pool["review_text"] = pool.get("review_text", pool.get("text", "")).apply(normalize_text)
    pool = pool[pool["review_text"].ne("")].copy()
    pool["text_key"] = pool["review_text"].apply(text_hash)

    if ROUND10_USED.exists():
        used = read_csv(ROUND10_USED)
        used_text = used.get("text", used.get("review_text", pd.Series(dtype=str))).apply(normalize_text).apply(text_hash)
        used_ids = set(used.get("source_candidate_id", pd.Series(dtype=str)).dropna().astype(str))
        used_ids.update(used.get("new_audit_candidate_id", pd.Series(dtype=str)).dropna().astype(str))
        pool = pool[
            (~pool["text_key"].isin(set(used_text)))
            & (~pool.get("new_audit_candidate_id", pd.Series("", index=pool.index)).astype(str).isin(used_ids))
        ].copy()

    pool["source_split"] = "new_unannotated_candidate"
    pool["source_pool"] = pool.get("candidate_source", pool.get("platform", "new_candidate")).fillna("new_candidate").astype(str)
    pool["existing_primary_label"] = ""
    pool["existing_multi_label_set"] = ""
    pool["source_row_id"] = pool.get("new_audit_candidate_id", pool.index.astype(str)).astype(str)
    return pool


def build_train_focus_pool() -> pd.DataFrame:
    train = read_csv(ROUND9_TRAIN)
    if train.empty:
        return pd.DataFrame()
    train["review_text"] = train["text"].apply(normalize_text)
    train = train[train["review_text"].ne("")].copy()
    train["text_key"] = train["review_text"].apply(text_hash)
    train["source_split"] = "round9_train_existing_gold"
    train["source_pool"] = "round9_train"
    train["source_row_id"] = train["row_num"].astype(str)
    train["existing_primary_label"] = train.get("primary_label", "").fillna("").astype(str)
    train["existing_multi_label_set"] = train.get("multi_label_set", "").fillna("").astype(str)
    return train


def add_focus_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    text = df["review_text"].fillna("").astype(str)
    rating = pd.to_numeric(df.get("rating", pd.Series([None] * len(df))), errors="coerce")
    label = df.get("label", pd.Series([""] * len(df))).fillna("").astype(str).str.lower()
    multi = df.get("existing_multi_label_set", pd.Series([""] * len(df))).fillna("").astype(str)

    location_terms = [
        "parking", "location", "access", "entrance", "route", "road", "way", "transport", "station",
        "walk", "queue", "near", "far", "find", "signage", "traffic", "grab", "taxi",
        "停车", "位置", "交通", "入口", "排队", "路线", "找", "jauh", "dekat", "parkir", "akses", "laluan",
    ]
    clean_terms = [
        "dirty", "clean", "unclean", "smell", "toilet", "bathroom", "stain", "dust", "hygiene", "mould",
        "pest", "cockroach", "卫生", "厕所", "脏", "臭", "kotor", "bersih", "tandas", "bau",
    ]
    facility_terms = [
        "broken", "old", "aircond", "aircon", "air conditioning", "lift", "elevator", "room", "bed",
        "equipment", "facility", "maintenance", "noise", "leak", "shower", "坏", "旧", "设施", "房间",
        "rosak", "bilik", "kemudahan",
    ]
    other_terms = [
        "booking", "reservation", "refund", "payment", "policy", "rule", "app", "voucher", "ticket",
        "photo", "misleading", "cancel", "safety", "scam", "charge", "押金", "退款", "预订", "规则",
        "bayaran", "tempahan", "polisi", "batal",
    ]
    no_complaint_terms = [
        "good", "great", "excellent", "nice", "recommend", "love", "friendly", "best", "amazing",
        "不错", "很好", "推荐", "喜欢", "bagus", "baik", "terbaik", "suka",
    ]

    is_new_candidate = df.get("source_split", pd.Series([""] * len(df))).fillna("").astype(str).eq("new_unannotated_candidate")
    df["flag_no_complaint_candidate"] = is_new_candidate & (
        (rating >= 4) | label.eq("pos") | text.apply(lambda t: contains_any(t, no_complaint_terms))
    )
    df["flag_location_access_hard_negative"] = text.apply(lambda t: contains_any(t, location_terms)) & ~multi.apply(lambda m: "location_access" in parse_labels(m))
    df["flag_other_refinement"] = text.apply(lambda t: contains_any(t, other_terms)) | multi.apply(lambda m: "other" in parse_labels(m))
    df["flag_cleanliness_support"] = text.apply(lambda t: contains_any(t, clean_terms)) | multi.apply(lambda m: "cleanliness" in parse_labels(m))
    df["flag_facility_support"] = text.apply(lambda t: contains_any(t, facility_terms)) | multi.apply(lambda m: "facility_condition" in parse_labels(m))
    lang = df.get("final_lang", df.get("lang_group_final", df.get("lang_group_simple", ""))).fillna("").astype(str).str.lower()
    if "lang_group_final" in df.columns:
        lang = df["lang_group_final"].fillna("").astype(str).str.lower()
    df["flag_low_resource_language"] = lang.isin(["zh", "ms", "ms_related", "mixed", "unknown"])
    platform = df.get("platform", pd.Series([""] * len(df))).fillna("").astype(str).str.lower()
    df["flag_place_platform"] = platform.isin(["google_reviews", "tripadvisor"])

    reasons = []
    for _, row in df.iterrows():
        row_reasons = []
        for col, reason in [
            ("flag_no_complaint_candidate", "no_complaint_gate"),
            ("flag_location_access_hard_negative", "location_access_hard_negative"),
            ("flag_other_refinement", "other_subtype_refinement"),
            ("flag_cleanliness_support", "cleanliness_support"),
            ("flag_facility_support", "facility_condition_support"),
            ("flag_low_resource_language", "low_resource_language"),
            ("flag_place_platform", "place_based_platform"),
        ]:
            if bool(row.get(col, False)):
                row_reasons.append(reason)
        reasons.append(";".join(row_reasons) or "general_round11_candidate")
    df["focus_reason"] = reasons
    df["priority_score"] = (
        df["flag_no_complaint_candidate"].astype(int) * 3
        + df["flag_location_access_hard_negative"].astype(int) * 4
        + df["flag_other_refinement"].astype(int) * 4
        + df["flag_cleanliness_support"].astype(int) * 5
        + df["flag_facility_support"].astype(int) * 4
        + df["flag_low_resource_language"].astype(int) * 3
        + df["flag_place_platform"].astype(int) * 3
    )
    return df


def select_candidates(pool: pd.DataFrame, max_rows: int = 420) -> pd.DataFrame:
    pool = pool.sort_values(["priority_score", "review_text"], ascending=[False, True]).copy()
    selected_parts: list[pd.DataFrame] = []
    used_keys: set[str] = set()

    quotas = [
        ("new_unannotated_candidate", "flag_place_platform", 70),
        ("new_unannotated_candidate", "flag_no_complaint_candidate", 90),
        ("new_unannotated_candidate", "flag_location_access_hard_negative", 70),
        ("new_unannotated_candidate", "flag_other_refinement", 70),
        ("new_unannotated_candidate", "flag_cleanliness_support", 45),
        ("new_unannotated_candidate", "flag_facility_support", 45),
        ("new_unannotated_candidate", "flag_low_resource_language", 70),
        ("round9_train_existing_gold", "flag_other_refinement", 60),
        ("round9_train_existing_gold", "flag_location_access_hard_negative", 40),
        ("round9_train_existing_gold", "flag_cleanliness_support", 45),
        ("round9_train_existing_gold", "flag_facility_support", 45),
        ("round9_train_existing_gold", "flag_low_resource_language", 50),
    ]

    for split, flag, quota in quotas:
        sub = pool[(pool["source_split"].eq(split)) & (pool[flag].astype(bool))].copy()
        sub = sub[~sub["text_key"].isin(used_keys)].head(quota)
        if not sub.empty:
            selected_parts.append(sub)
            used_keys.update(sub["text_key"].tolist())

    selected = pd.concat(selected_parts, ignore_index=True, sort=False) if selected_parts else pd.DataFrame()
    if len(selected) < max_rows:
        fill = pool[~pool["text_key"].isin(used_keys)].head(max_rows - len(selected))
        selected = pd.concat([selected, fill], ignore_index=True, sort=False)

    selected = selected.drop_duplicates("text_key").head(max_rows).copy()
    selected.insert(0, "round11_id", [f"R11-{i:04d}" for i in range(1, len(selected) + 1)])
    return selected


def build_annotation_frame(selected: pd.DataFrame) -> pd.DataFrame:
    def col(name: str, default: str = "") -> pd.Series:
        if name in selected.columns:
            return selected[name].fillna(default).astype(str)
        return pd.Series([default] * len(selected))

    out = pd.DataFrame(
        {
            "round11_id": selected["round11_id"],
            "source_split": col("source_split"),
            "source_pool": col("source_pool"),
            "source_row_id": col("source_row_id"),
            "platform": col("platform"),
            "source_item": col("source_item", "").where(col("source_item", "").ne(""), col("item_name", "")),
            "rating": selected.get("rating", pd.Series([""] * len(selected))),
            "lang_group_final": col("lang_group_final").where(col("lang_group_final").ne(""), col("final_lang")),
            "domain": col("domain"),
            "focus_reason": col("focus_reason"),
            "review_text": selected["review_text"],
            "existing_primary_label": col("existing_primary_label"),
            "existing_multi_label_set": col("existing_multi_label_set"),
            "is_complaint": "",
            "round11_primary_label": "",
            "round11_secondary_label": "no_secondary",
            "round11_third_label": "no_secondary",
            "round11_multi_label_set": "",
            "other_subtype": "no_other",
            "location_access_is_real_complaint": "not_applicable",
            "cleanliness_present": "",
            "facility_condition_present": "",
            "annotation_confidence": "medium",
            "annotator_notes": "",
        }
    )
    return out


def write_instructions(path: Path, n_rows: int) -> None:
    text = f"""# Round 11 Targeted Annotation Instructions / 第 11 轮定向标注说明

## 中文说明

你需要标注 {n_rows} 条马来西亚旅游评论。请不要只看已有标签。请以评论原文为准。

### 你要填什么

1. `is_complaint`
   - 如果评论有真实投诉，填 `yes`。
   - 如果评论是好评、中性描述、没有明确投诉，填 `no`。
   - 如果看不清楚，填 `unclear`，并在 notes 写原因。

2. `round11_primary_label`
   - 如果 `is_complaint = no`，填 `no_complaint`。
   - 如果有投诉，从下面 7 类里选最主要的一类：
     `food`, `service`, `facility_condition`, `cleanliness`, `value`, `location_access`, `other`

3. `round11_secondary_label` 和 `round11_third_label`
   - 如果还有第二个或第三个清楚的投诉点，就填对应标签。
   - 如果没有，填 `no_secondary`。
   - 不要为了凑多标签乱填。只有文本明确提到才填。

4. `round11_multi_label_set`
   - 把所有有效标签用英文分号连接。
   - 例子：`service;value`
   - 如果没有投诉，填 `no_complaint`。

5. `other_subtype`
   - 只有用了 `other` 时才需要认真填。
   - 如果没有用 `other`，填 `no_other`。
   - 如果用了 `other`，从这些选项里选最接近的：
     `booking_issue`, `refund_or_payment_issue`, `policy_or_rule_issue`, `app_or_platform_issue`,
     `safety_or_trust_issue`, `photo_or_listing_mismatch`, `crowd_or_queue_issue`,
     `weather_or_external_issue`, `mixed_unclear_issue`, `true_other`

6. `location_access_is_real_complaint`
   - 如果评论真的在抱怨停车、入口、交通、路线、找不到地方、排队进入困难，填 `yes`。
   - 如果只是说“位置很好”“靠近车站”“容易找到”，不是投诉，填 `no`。
   - 如果文本和 location/access 无关，填 `not_applicable`。

7. `cleanliness_present` 和 `facility_condition_present`
   - 如果文本明确提到卫生问题，`cleanliness_present = yes`。
   - 如果文本明确提到设施/房间/设备/维护问题，`facility_condition_present = yes`。
   - 没有就填 `no`，不确定填 `unclear`。

8. `annotation_confidence`
   - 很确定填 `high`。
   - 有一点不确定填 `medium`。
   - 很难判断填 `low`，并写 notes。

### 特别注意

- 不要把所有正面评论都硬标成投诉。
- 不要看到 location/near/parking 就一定标 `location_access`。必须是“投诉”才算。
- 不要滥用 `other`。能归到具体六类时，不要用 `other`。
- 如果一句评论同时说服务差、价格贵、环境脏，可以多标签。
- 如果评论只是描述体验，没有负面问题，就标 `no_complaint`。

---

## English Quick Guide

You are annotating {n_rows} targeted rows for Malaysian tourism complaint analysis.

## Main task

For each row, decide whether the review contains a real complaint.

- If there is no real complaint, set `is_complaint = no`, set `round11_primary_label = no_complaint`, and set `round11_multi_label_set = no_complaint`.
- If there is a complaint, set `is_complaint = yes`, choose one primary topic, and add secondary or third topics only when they are clearly present.
- If the row is too unclear, use `unclear` and explain why in `annotator_notes`.

## Allowed complaint labels

food; service; facility_condition; cleanliness; value; location_access; other

## Important Round 11 focus

1. `other` should not be used too quickly. Use it only when the issue does not clearly fit the six specific labels.
2. If `other` is used, fill `other_subtype`.
3. `location_access` must be a real access complaint. A positive sentence such as "near the station" is not a location_access complaint.
4. Mark `cleanliness_present` and `facility_condition_present` even when they are secondary issues.
5. Positive reviews are allowed. They should be marked as `no_complaint`.

## other_subtype options

no_other; booking_issue; refund_or_payment_issue; policy_or_rule_issue; app_or_platform_issue; safety_or_trust_issue; photo_or_listing_mismatch; crowd_or_queue_issue; weather_or_external_issue; mixed_unclear_issue; true_other

## Example

Text: "The hotel was near the station and easy to find. Staff were friendly."

- is_complaint: no
- primary_label: no_complaint
- multi_label_set: no_complaint
- location_access_is_real_complaint: no

Text: "The hotel is far from everything, parking was full, and staff ignored us."

- is_complaint: yes
- primary_label: location_access
- secondary_label: service
- multi_label_set: location_access;service
- location_access_is_real_complaint: yes
"""
    path.write_text(text, encoding="utf-8")


def write_workbook(annotation_df: pd.DataFrame, path: Path) -> None:
    codebook = pd.DataFrame(
        [
            ["food", "Food, drink, taste, menu, portion, freshness, or dining quality."],
            ["service", "Staff attitude, waiting time, response speed, communication, support, or complaint handling."],
            ["facility_condition", "Broken, old, noisy, unsafe, missing, or poorly maintained room/equipment/facility."],
            ["cleanliness", "Dirty area, smell, pests, stains, toilet/room/table hygiene, or poor cleaning."],
            ["value", "Price, overcharge, refund, hidden fee, value for money, or paid expectation not met."],
            ["location_access", "Parking, entrance, transport, route, signage, hard-to-find place, or access difficulty."],
            ["other", "Real complaint that does not clearly fit the six specific labels. Must fill other_subtype."],
            ["no_complaint", "Positive, neutral, or descriptive review with no clear complaint."],
        ],
        columns=["label", "definition"],
    )
    subtype = pd.DataFrame({"other_subtype": OTHER_SUBTYPES})

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        annotation_df.to_excel(writer, sheet_name="round11_annotation", index=False)
        codebook.to_excel(writer, sheet_name="codebook", index=False)
        subtype.to_excel(writer, sheet_name="other_subtypes", index=False)

    wb = load_workbook(path)
    ws = wb["round11_annotation"]
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    fill_cols = {
        "is_complaint",
        "round11_primary_label",
        "round11_secondary_label",
        "round11_third_label",
        "round11_multi_label_set",
        "other_subtype",
        "location_access_is_real_complaint",
        "cleanliness_present",
        "facility_condition_present",
        "annotation_confidence",
        "annotator_notes",
    }
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    header_map = {cell.value: cell.column_letter for cell in ws[1]}
    for name in fill_cols:
        if name in header_map:
            col_letter = header_map[name]
            for row in range(2, ws.max_row + 1):
                ws[f"{col_letter}{row}"].fill = PatternFill("solid", fgColor="FFF2CC")
    validations = {
        "is_complaint": YES_NO_UNCLEAR,
        "round11_primary_label": PRIMARY_LABEL_CHOICES,
        "round11_secondary_label": SECONDARY_CHOICES,
        "round11_third_label": SECONDARY_CHOICES,
        "other_subtype": OTHER_SUBTYPES,
        "location_access_is_real_complaint": LOCATION_CHOICES,
        "cleanliness_present": YES_NO_UNCLEAR,
        "facility_condition_present": YES_NO_UNCLEAR,
        "annotation_confidence": CONFIDENCE_CHOICES,
    }
    for col_name, choices in validations.items():
        if col_name not in header_map:
            continue
        dv = DataValidation(type="list", formula1=f'"{",".join(choices)}"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{header_map[col_name]}2:{header_map[col_name]}{ws.max_row}")
    widths = {
        "A": 12,
        "B": 24,
        "C": 18,
        "D": 16,
        "E": 16,
        "F": 22,
        "G": 10,
        "H": 14,
        "I": 14,
        "J": 34,
        "K": 70,
        "L": 18,
        "M": 24,
        "N": 14,
        "O": 20,
        "P": 20,
        "Q": 18,
        "R": 26,
        "S": 24,
        "T": 28,
        "U": 20,
        "V": 24,
        "W": 20,
        "X": 38,
    }
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    for row in range(2, ws.max_row + 1):
        ws.row_dimensions[row].height = 72
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    new_pool = build_new_candidate_pool()
    train_pool = build_train_focus_pool()
    pool = pd.concat([new_pool, train_pool], ignore_index=True, sort=False)
    pool = add_focus_flags(pool)
    selected = select_candidates(pool, max_rows=420)
    annotation = build_annotation_frame(selected)

    annotation_csv = OUT_DIR / "round11_targeted_annotation_for_annotators.csv"
    annotation_xlsx = OUT_DIR / "round11_targeted_annotation_for_annotators.xlsx"
    internal_csv = OUT_DIR / "round11_targeted_annotation_internal_keys.csv"
    instructions_md = OUT_DIR / "ROUND11_ANNOTATOR_INSTRUCTIONS_ZH_EN.md"
    metadata_json = OUT_DIR / "round11_targeted_annotation_metadata.json"
    zip_path = OUT_DIR / "round11_targeted_annotation_send_pack.zip"

    annotation.to_csv(annotation_csv, index=False, encoding="utf-8-sig")
    selected.to_csv(internal_csv, index=False, encoding="utf-8-sig")
    write_workbook(annotation, annotation_xlsx)
    write_instructions(instructions_md, len(annotation))

    metadata = {
        "row_count": int(len(annotation)),
        "source_split_counts": annotation["source_split"].value_counts(dropna=False).to_dict(),
        "platform_counts": annotation["platform"].fillna("").astype(str).value_counts(dropna=False).to_dict(),
        "language_counts": annotation["lang_group_final"].fillna("").astype(str).value_counts(dropna=False).to_dict(),
        "focus_reason_top": annotation["focus_reason"].fillna("").astype(str).value_counts(dropna=False).head(30).to_dict(),
        "note": "Round 11 uses unannotated new candidates and Round 9 train rows only. It avoids Round 9 test/audit and Round 10 final gold as training inputs.",
    }
    metadata_json.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in [annotation_xlsx, annotation_csv, instructions_md]:
            zf.write(path, arcname=path.name)

    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(annotation_xlsx)
    print(zip_path)


if __name__ == "__main__":
    main()
