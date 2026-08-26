"""
Build thesis complaint gold round 4 from the FINAL reviewed workbook.

Main gold additions:
- ROUND3_TARGETED
- MS_RELATED_REMAINING
- EN_ATTR_MANUAL_INTAKE

Supplementary robustness / audit set:
- NATURAL_AUDIT_SUPP

Why keep NATURAL_AUDIT_SUPP separate?
- It is valuable as a natural-distribution audit set.
- Keeping it outside the main train/val/test benchmark preserves its use as a
  supplementary robustness check for the thesis / journal paper.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import random
import zipfile
import xml.etree.ElementTree as ET

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
ROUND3_ALL = ROOT / "data" / "complaint_gold_round3" / "complaint_gold_all_round3.csv"
FINAL_XLSX = ROOT / "round3_annotation_pack_FINAL_reviewed_complete.xlsx"
OUT = ROOT / "data" / "complaint_gold_round4"
OUT.mkdir(parents=True, exist_ok=True)

VALID_SENTIMENTS = {"neg", "neu", "pos", "irrelevant"}
VALID_TOPICS = {
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
}
VALID_LANGS = {"en", "zh", "ms_related", "other", "unclear"}

MAIN_SHEETS = ["ROUND3_TARGETED", "MS_RELATED_REMAINING", "EN_ATTR_MANUAL_INTAKE"]
SUPP_SHEETS = ["NATURAL_AUDIT_SUPP"]
SHEET_PURPOSE = {
    "ROUND3_TARGETED": "main_gold",
    "MS_RELATED_REMAINING": "main_gold",
    "EN_ATTR_MANUAL_INTAKE": "main_gold",
    "NATURAL_AUDIT_SUPP": "supplementary_audit",
}

NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "pkgrel": "http://schemas.openxmlformats.org/package/2006/relationships",
}


def clean_str(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()


def normalize_lang(s: str) -> str:
    s = (s or "").strip()
    if s == "unclear":
        return "other"
    return s or "other"


def build_dedup_key(df: pd.DataFrame) -> pd.Series:
    review_id = clean_str(df.get("review_id", pd.Series(index=df.index, dtype="object")))
    source = clean_str(df.get("source", pd.Series(index=df.index, dtype="object")))
    item_name = clean_str(df.get("item_name", pd.Series(index=df.index, dtype="object")))
    text = clean_str(df.get("text", pd.Series(index=df.index, dtype="object")))
    has_review_id = review_id.ne("")
    return pd.Series(
        [
            f"rid::{src}::{rid}" if use_rid else f"txt::{src}::{item}::{txt}"
            for src, rid, item, txt, use_rid in zip(source, review_id, item_name, text, has_review_id)
        ],
        index=df.index,
    )


def choose_strata(df: pd.DataFrame) -> pd.Series:
    lang = clean_str(df["lang_group_final"])
    topic = clean_str(df["verified_complaint_topic"])
    domain = clean_str(df["domain"])

    c1 = lang + "__" + domain + "__" + topic
    c2 = lang + "__" + topic
    c3 = domain + "__" + topic
    c4 = topic
    c5 = lang

    n1 = c1.value_counts()
    n2 = c2.value_counts()
    n3 = c3.value_counts()
    n4 = c4.value_counts()
    n5 = c5.value_counts()

    chosen = []
    for a, b, c, d, e in zip(c1, c2, c3, c4, c5):
        if n1[a] >= 2:
            chosen.append(a)
        elif n2[b] >= 2:
            chosen.append(b)
        elif n3[c] >= 2:
            chosen.append(c)
        elif n4[d] >= 2:
            chosen.append(d)
        else:
            chosen.append(e)
    return pd.Series(chosen, index=df.index)


def safe_stratified_split(
    df: pd.DataFrame,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    strata = choose_strata(df)
    counts = strata.value_counts()
    rare_mask = strata.map(counts).lt(2)

    common = df[~rare_mask].copy()
    rare = df[rare_mask].copy()

    if len(common) == 0:
        idxs = list(df.index)
        rng = random.Random(random_state)
        rng.shuffle(idxs)
        n_right = int(round(len(idxs) * test_size))
        right = df.loc[idxs[:n_right]].copy()
        left = df.loc[idxs[n_right:]].copy()
        return left.reset_index(drop=True), right.reset_index(drop=True)

    common_strata = strata.loc[common.index]

    grouped: dict[str, list[int]] = {}
    for idx, label in zip(common.index.tolist(), common_strata.tolist()):
        grouped.setdefault(str(label), []).append(idx)

    rng = random.Random(random_state)
    left_idx: list[int] = []
    right_idx: list[int] = []
    for label in sorted(grouped):
        idxs = grouped[label][:]
        rng.shuffle(idxs)
        n = len(idxs)
        n_right = int(round(n * test_size))
        if n >= 2:
            n_right = max(1, min(n - 1, n_right))
        else:
            n_right = min(n, max(0, n_right))
        right_idx.extend(idxs[:n_right])
        left_idx.extend(idxs[n_right:])

    left = common.loc[left_idx].copy()
    right = common.loc[right_idx].copy()

    if len(rare):
        rare = rare.sample(frac=1, random_state=random_state)
        left = pd.concat([left, rare.iloc[::2]], ignore_index=True)
        right = pd.concat([right, rare.iloc[1::2]], ignore_index=True)

    return left.reset_index(drop=True), right.reset_index(drop=True)


def text_key(value: object) -> str:
    text = "" if pd.isna(value) else str(value).strip().lower()
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def col_to_idx(col: str) -> int:
    n = 0
    for ch in col:
        if ch.isalpha():
            n = n * 26 + (ord(ch.upper()) - ord("A") + 1)
    return n - 1


def open_workbook_zip(xlsx_path: Path) -> tuple[zipfile.ZipFile, list[str], ET.Element, dict[str, str]]:
    zf = zipfile.ZipFile(xlsx_path)
    shared_strings: list[str] = []
    if "xl/sharedStrings.xml" in zf.namelist():
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        for si in root.findall("main:si", NS):
            shared_strings.append("".join(t.text or "" for t in si.iterfind(".//main:t", NS)))

    workbook = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels.findall("pkgrel:Relationship", NS)}
    return zf, shared_strings, workbook, rel_map


def cell_value(c: ET.Element, shared_strings: list[str]) -> str:
    t = c.attrib.get("t")
    v = c.find("main:v", NS)
    if t == "s" and v is not None:
        return shared_strings[int(v.text)]
    if t == "inlineStr":
        is_el = c.find("main:is", NS)
        if is_el is not None:
            return "".join(t_el.text or "" for t_el in is_el.iterfind(".//main:t", NS))
        return ""
    if v is not None:
        return v.text or ""
    return ""


def read_sheet(
    zf: zipfile.ZipFile,
    shared_strings: list[str],
    workbook: ET.Element,
    rel_map: dict[str, str],
    sheet_name: str,
) -> pd.DataFrame:
    target = None
    for s in workbook.find("main:sheets", NS):
        if s.attrib["name"] == sheet_name:
            rid = s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            target = rel_map[rid].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            break
    if target is None:
        raise KeyError(f"Sheet not found: {sheet_name}")

    root = ET.fromstring(zf.read(target))
    rows = root.findall(".//main:sheetData/main:row", NS)
    temp: list[list[str]] = []
    max_idx = -1
    for row in rows:
        vals: dict[int, str] = {}
        for c in row.findall("main:c", NS):
            ref = c.attrib.get("r", "")
            idx = col_to_idx("".join(ch for ch in ref if ch.isalpha()))
            max_idx = max(max_idx, idx)
            vals[idx] = cell_value(c, shared_strings)
        temp.append([vals.get(i, "") for i in range(max_idx + 1)])

    if not temp:
        return pd.DataFrame()
    return pd.DataFrame(temp[1:], columns=temp[0])


def validate_sheet(df: pd.DataFrame, sheet_name: str) -> dict:
    for col in [
        "verified_lang",
        "verified_sentiment",
        "verified_complaint_topic",
        "secondary_topic_optional",
        "annotation_confidence",
        "notes",
    ]:
        if col in df.columns:
            df[col] = clean_str(df[col])

    invalid_lang = sorted(set(df["verified_lang"]) - VALID_LANGS) if "verified_lang" in df.columns else []
    invalid_sent = (
        sorted(set(df["verified_sentiment"]) - VALID_SENTIMENTS) if "verified_sentiment" in df.columns else []
    )
    invalid_topic = (
        sorted(set(x for x in df["verified_complaint_topic"] if x) - VALID_TOPICS)
        if "verified_complaint_topic" in df.columns
        else []
    )
    if invalid_lang or invalid_sent or invalid_topic:
        raise SystemExit(
            f"Invalid labels in {sheet_name}: lang={invalid_lang}, sent={invalid_sent}, topic={invalid_topic}"
        )

    core_missing = df[
        df["verified_lang"].eq("")
        | df["verified_sentiment"].eq("")
        | df["annotation_confidence"].eq("")
    ]
    if len(core_missing):
        raise SystemExit(f"{sheet_name} contains blank core labels: {len(core_missing)} rows")

    missing_neg_topic = df[df["verified_sentiment"].eq("neg") & df["verified_complaint_topic"].eq("")]
    if len(missing_neg_topic):
        raise SystemExit(f"{sheet_name} contains neg rows without topic: {len(missing_neg_topic)} rows")

    return {
        "sheet_name": sheet_name,
        "rows_total": int(len(df)),
        "rows_irrelevant": int(df["verified_sentiment"].eq("irrelevant").sum()),
        "rows_neg": int(df["verified_sentiment"].eq("neg").sum()),
    }


def convert_pack_sheet(df: pd.DataFrame, sheet_name: str, source_pack: str) -> pd.DataFrame:
    normalized_lang = df["verified_lang"].map(normalize_lang)

    out = pd.DataFrame()
    out["row_num"] = pd.NA
    out["complaint_lang_group"] = normalized_lang
    out["detected_lang_v2"] = clean_str(df.get("detected_lang_v2", normalized_lang))
    out["weak_sent"] = clean_str(df.get("weak_sent", pd.Series([""] * len(df))))
    out["verified_lang"] = df["verified_lang"]
    out["verified_sentiment"] = df["verified_sentiment"]
    out["verified_complaint_topic"] = df["verified_complaint_topic"].replace("", pd.NA)
    out["notes"] = df["notes"].replace("", pd.NA)
    out["text"] = df["text"]
    out["rating"] = df.get("rating", pd.Series([pd.NA] * len(df)))
    out["source"] = clean_str(df.get("source", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["domain"] = clean_str(df.get("domain", pd.Series([""] * len(df))))
    out["item_name"] = clean_str(df.get("item_name", pd.Series([""] * len(df))))
    out["city"] = clean_str(df.get("city", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["lang_hint"] = normalized_lang
    out["country"] = clean_str(df.get("country", pd.Series(["Malaysia"] * len(df)))).replace("", "Malaysia")
    out["detected_lang"] = normalized_lang
    out["lang_confidence"] = pd.NA
    out["rating_norm"] = df.get("rating_norm", pd.Series([pd.NA] * len(df)))
    out["source_pack"] = source_pack
    out["lang_group_final"] = normalized_lang
    out["verified_theme"] = pd.NA
    out["page_url"] = pd.NA
    out["resolved_url"] = pd.NA
    out["internal_poi_id"] = pd.NA
    out["review_id"] = clean_str(df.get("review_id", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["address"] = pd.NA
    out["gold_round"] = "round4"
    out["round3_id"] = pd.NA
    out["priority_phase"] = clean_str(
        df.get("priority_phase", df.get("priority", pd.Series([""] * len(df))))
    ).replace("", pd.NA)
    out["secondary_topic_optional"] = df["secondary_topic_optional"].replace("", pd.NA)
    out["annotation_confidence"] = df["annotation_confidence"]
    out["candidate_topic"] = clean_str(
        df.get("candidate_topic", df.get("weak_topic", pd.Series([""] * len(df))))
    ).replace("", pd.NA)
    out["candidate_reason"] = clean_str(df.get("candidate_reason", pd.Series([""] * len(df)))).replace(
        "", pd.NA
    )
    out["keyword_hits"] = clean_str(df.get("keyword_hits", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["keyword_hit_count"] = df.get(
        "keyword_hit_count", df.get("rule_hit_count", pd.Series([pd.NA] * len(df)))
    )
    out["source_pool"] = clean_str(
        df.get("source_pool", df.get("source_bucket", pd.Series([""] * len(df))))
    ).replace("", pd.NA)
    out["text_key"] = clean_str(df.get("text_key", df.get("text_hash", pd.Series([""] * len(df))))).replace(
        "", pd.NA
    )
    out["round4_sheet"] = sheet_name
    out["round4_local_id"] = clean_str(
        df.get(
            "candidate_id",
            df.get(
                "pack_id",
                pd.Series([""] * len(df)),
            ),
        )
    ).replace("", pd.NA)
    return out


def convert_en_attr_sheet(df: pd.DataFrame, sheet_name: str) -> tuple[pd.DataFrame, dict]:
    normalized_lang = df["verified_lang"].map(normalize_lang)
    item_name = clean_str(df.get("poi_ename", pd.Series([""] * len(df))))
    item_name = item_name.where(item_name.ne(""), clean_str(df.get("poi_name", pd.Series([""] * len(df)))))

    out = pd.DataFrame()
    out["row_num"] = pd.NA
    out["complaint_lang_group"] = normalized_lang
    out["detected_lang_v2"] = normalized_lang
    out["weak_sent"] = ""
    out["verified_lang"] = df["verified_lang"]
    out["verified_sentiment"] = df["verified_sentiment"]
    out["verified_complaint_topic"] = df["verified_complaint_topic"].replace("", pd.NA)
    out["notes"] = df["notes"].replace("", pd.NA)
    out["text"] = df["text"]
    out["rating"] = df.get("rating", pd.Series([pd.NA] * len(df)))
    out["source"] = clean_str(df.get("platform", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["domain"] = "attraction"
    out["item_name"] = item_name
    out["city"] = clean_str(df.get("district_name", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["lang_hint"] = normalized_lang
    out["country"] = "Malaysia"
    out["detected_lang"] = normalized_lang
    out["lang_confidence"] = pd.NA
    out["rating_norm"] = pd.to_numeric(df.get("rating", pd.Series([pd.NA] * len(df))), errors="coerce")
    out["source_pack"] = "complaint_topic_round4_en_attraction_manual"
    out["lang_group_final"] = normalized_lang
    out["verified_theme"] = pd.NA
    out["page_url"] = clean_str(df.get("review_url", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["resolved_url"] = clean_str(df.get("review_url", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["internal_poi_id"] = pd.NA
    out["review_id"] = clean_str(df.get("review_id", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["address"] = pd.NA
    out["gold_round"] = "round4"
    out["round3_id"] = pd.NA
    out["priority_phase"] = clean_str(df.get("priority", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["secondary_topic_optional"] = df["secondary_topic_optional"].replace("", pd.NA)
    out["annotation_confidence"] = df["annotation_confidence"]
    out["candidate_topic"] = pd.NA
    out["candidate_reason"] = "manual English attraction intake"
    out["keyword_hits"] = pd.NA
    out["keyword_hit_count"] = pd.NA
    out["source_pool"] = "en_attraction_manual_intake"
    out["text_key"] = df["text"].map(text_key)
    out["round4_sheet"] = sheet_name
    out["round4_local_id"] = clean_str(df.get("collect_id", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["review_date"] = clean_str(df.get("review_date", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["poi_name"] = clean_str(df.get("poi_name", pd.Series([""] * len(df)))).replace("", pd.NA)
    out["poi_ename"] = clean_str(df.get("poi_ename", pd.Series([""] * len(df)))).replace("", pd.NA)

    audit = {
        "en_attr_rows_total": int(len(df)),
        "en_attr_rows_missing_review_url": int(clean_str(df.get("review_url", pd.Series([""] * len(df)))).eq("").sum()),
        "en_attr_rows_missing_review_date": int(clean_str(df.get("review_date", pd.Series([""] * len(df)))).eq("").sum()),
    }
    return out, audit


def load_round3() -> pd.DataFrame:
    return pd.read_csv(ROUND3_ALL, encoding="utf-8-sig")


def load_round4_from_workbook() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    zf, shared_strings, workbook, rel_map = open_workbook_zip(FINAL_XLSX)
    audit: dict[str, object] = {"source_workbook": str(FINAL_XLSX)}

    main_parts: list[pd.DataFrame] = []
    supp_parts: list[pd.DataFrame] = []

    for sheet_name in [*MAIN_SHEETS, *SUPP_SHEETS]:
        raw = read_sheet(zf, shared_strings, workbook, rel_map, sheet_name)
        sheet_audit = validate_sheet(raw, sheet_name)
        audit[sheet_name] = sheet_audit

        kept = raw[raw["verified_sentiment"].ne("irrelevant")].copy().reset_index(drop=True)
        audit[sheet_name]["rows_kept_after_irrelevant_drop"] = int(len(kept))

        if sheet_name == "ROUND3_TARGETED":
            part = convert_pack_sheet(kept, sheet_name, "complaint_topic_round4_targeted_manual")
            main_parts.append(part)
        elif sheet_name == "MS_RELATED_REMAINING":
            part = convert_pack_sheet(kept, sheet_name, "complaint_topic_round4_ms_remaining_manual")
            main_parts.append(part)
        elif sheet_name == "EN_ATTR_MANUAL_INTAKE":
            part, en_audit = convert_en_attr_sheet(kept, sheet_name)
            audit.update(en_audit)
            main_parts.append(part)
        elif sheet_name == "NATURAL_AUDIT_SUPP":
            part = convert_pack_sheet(kept, sheet_name, "complaint_topic_round4_natural_audit_manual")
            supp_parts.append(part)

    zf.close()
    main_df = pd.concat(main_parts, ignore_index=True) if main_parts else pd.DataFrame()
    supp_df = pd.concat(supp_parts, ignore_index=True) if supp_parts else pd.DataFrame()
    return main_df, supp_df, audit


def make_summary(
    *,
    base_all: pd.DataFrame,
    new_main: pd.DataFrame,
    merged_all: pd.DataFrame,
    neg_only: pd.DataFrame,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    supp_all: pd.DataFrame,
    supp_neg: pd.DataFrame,
    audit: dict,
) -> str:
    split_lang = (
        pd.DataFrame(
            {
                "train": train["lang_group_final"].value_counts(),
                "val": val["lang_group_final"].value_counts(),
                "test": test["lang_group_final"].value_counts(),
            }
        )
        .fillna(0)
        .astype(int)
    )
    split_domain = (
        pd.DataFrame(
            {
                "train": train["domain"].value_counts(),
                "val": val["domain"].value_counts(),
                "test": test["domain"].value_counts(),
            }
        )
        .fillna(0)
        .astype(int)
    )

    md = [
        "# Complaint Gold Round 4 Summary",
        "",
        "## Merge audit",
        f"- round3 base source: `{ROUND3_ALL}`",
        f"- round4 workbook source: `{FINAL_XLSX}`",
        f"- main gold candidate rows from workbook: {len(new_main):,}",
        f"- supplementary natural-audit rows from workbook: {len(supp_all):,}",
        f"- duplicates dropped while merging main gold: {audit['main_dedup_dropped_after_concat']:,}",
        f"- main workbook rows added after dedup: {audit['main_rows_added_after_dedup']:,}",
        "",
        "## Main benchmark dataset sizes",
        f"- all manually verified rows: {len(merged_all):,}",
        f"- negative complaint rows: {len(neg_only):,}",
        f"- train split: {len(train):,}",
        f"- validation split: {len(val):,}",
        f"- test split: {len(test):,}",
        "",
        "## Supplementary natural audit sizes",
        f"- supplementary all rows: {len(supp_all):,}",
        f"- supplementary negative rows: {len(supp_neg):,}",
        "",
        "## All Gold: Sentiment",
        "```",
        merged_all["verified_sentiment"].value_counts().to_string(),
        "```",
        "",
        "## All Gold: Source Pack",
        "```",
        merged_all["source_pack"].value_counts().to_string(),
        "```",
        "",
        "## Negative Complaints: Language",
        "```",
        neg_only["lang_group_final"].value_counts().to_string(),
        "```",
        "",
        "## Negative Complaints: Domain",
        "```",
        neg_only["domain"].value_counts().to_string(),
        "```",
        "",
        "## Negative Complaints: Topic",
        "```",
        neg_only["verified_complaint_topic"].value_counts().to_string(),
        "```",
        "",
        "## Negative Complaints: Language x Domain",
        "```",
        pd.crosstab(neg_only["lang_group_final"], neg_only["domain"]).to_string(),
        "```",
        "",
        "## Negative Complaints: Language x Topic",
        "```",
        pd.crosstab(neg_only["lang_group_final"], neg_only["verified_complaint_topic"]).to_string(),
        "```",
        "",
        "## Split x Language",
        "```",
        split_lang.to_string(),
        "```",
        "",
        "## Split x Domain",
        "```",
        split_domain.to_string(),
        "```",
        "",
        "## Supplementary Natural Audit: Negative Topic",
        "```",
        supp_neg["verified_complaint_topic"].value_counts().to_string() if len(supp_neg) else "(empty)",
        "```",
    ]
    return "\n".join(md)


def main() -> None:
    base_all = load_round3()
    new_main, supp_all, audit = load_round4_from_workbook()

    # Save extracted additions for auditability.
    extracted_main = OUT / "round4_extracted_main_additions.csv"
    extracted_supp = OUT / "round4_extracted_natural_audit.csv"
    new_main.to_csv(extracted_main, index=False, encoding="utf-8-sig")
    supp_all.to_csv(extracted_supp, index=False, encoding="utf-8-sig")

    all_cols = list(dict.fromkeys([*base_all.columns.tolist(), *new_main.columns.tolist(), *supp_all.columns.tolist()]))
    base_all = base_all.reindex(columns=all_cols)
    new_main = new_main.reindex(columns=all_cols)
    supp_all = supp_all.reindex(columns=all_cols)

    base_all["_dedup_key"] = build_dedup_key(base_all)
    new_main["_dedup_key"] = build_dedup_key(new_main)
    supp_all["_dedup_key"] = build_dedup_key(supp_all)

    before_concat = len(base_all) + len(new_main)
    merged_all = pd.concat([base_all, new_main], ignore_index=True)
    merged_all = merged_all.drop_duplicates(subset=["_dedup_key"], keep="first").reset_index(drop=True)
    dedup_dropped = before_concat - len(merged_all)
    audit["main_dedup_dropped_after_concat"] = int(dedup_dropped)
    audit["main_rows_added_after_dedup"] = int(
        merged_all["source_pack"].isin(
            [
                "complaint_topic_round4_targeted_manual",
                "complaint_topic_round4_ms_remaining_manual",
                "complaint_topic_round4_en_attraction_manual",
            ]
        ).sum()
    )

    # Remove any supplementary row that duplicates main gold.
    main_keys = set(merged_all["_dedup_key"])
    supp_all = supp_all[~supp_all["_dedup_key"].isin(main_keys)].copy().reset_index(drop=True)
    audit["supp_rows_after_dedup_against_main"] = int(len(supp_all))

    merged_all = merged_all.drop(columns=["_dedup_key"])
    supp_all = supp_all.drop(columns=["_dedup_key"])

    merged_all["row_num"] = range(1, len(merged_all) + 1)
    supp_all["row_num"] = range(1, len(supp_all) + 1)

    neg_only = merged_all[
        merged_all["verified_sentiment"].eq("neg") & merged_all["verified_complaint_topic"].notna()
    ].copy().reset_index(drop=True)
    supp_neg = supp_all[
        supp_all["verified_sentiment"].eq("neg") & supp_all["verified_complaint_topic"].notna()
    ].copy().reset_index(drop=True)

    train, holdout = safe_stratified_split(neg_only, test_size=0.4, random_state=42)
    val, test = safe_stratified_split(holdout, test_size=0.5, random_state=43)

    paths = {
        "all": OUT / "complaint_gold_all_round4.csv",
        "neg": OUT / "complaint_gold_neg_only_round4.csv",
        "train": OUT / "complaint_gold_neg_only_train.csv",
        "val": OUT / "complaint_gold_neg_only_val.csv",
        "test": OUT / "complaint_gold_neg_only_test.csv",
        "supp_all": OUT / "complaint_gold_natural_audit_all.csv",
        "supp_neg": OUT / "complaint_gold_natural_audit_neg_only.csv",
        "audit": OUT / "MERGE_AUDIT.json",
        "summary": OUT / "SUMMARY.md",
    }

    merged_all.to_csv(paths["all"], index=False, encoding="utf-8-sig")
    neg_only.to_csv(paths["neg"], index=False, encoding="utf-8-sig")
    train.to_csv(paths["train"], index=False, encoding="utf-8-sig")
    val.to_csv(paths["val"], index=False, encoding="utf-8-sig")
    test.to_csv(paths["test"], index=False, encoding="utf-8-sig")
    supp_all.to_csv(paths["supp_all"], index=False, encoding="utf-8-sig")
    supp_neg.to_csv(paths["supp_neg"], index=False, encoding="utf-8-sig")
    paths["audit"].write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8-sig")
    paths["summary"].write_text(
        make_summary(
            base_all=base_all.drop(columns=["_dedup_key"]),
            new_main=new_main.drop(columns=["_dedup_key"]),
            merged_all=merged_all,
            neg_only=neg_only,
            train=train,
            val=val,
            test=test,
            supp_all=supp_all,
            supp_neg=supp_neg,
            audit=audit,
        ),
        encoding="utf-8-sig",
    )

    for label, path in paths.items():
        print(f"[save:{label}] {path}")
    print("\n=== Round 4 negative language distribution ===")
    print(neg_only["lang_group_final"].value_counts().to_string())
    print("\n=== Round 4 negative topic distribution ===")
    print(neg_only["verified_complaint_topic"].value_counts().to_string())
    print("\n=== Supplementary natural audit negative topic distribution ===")
    print(supp_neg["verified_complaint_topic"].value_counts().to_string() if len(supp_neg) else "(empty)")


if __name__ == "__main__":
    main()
