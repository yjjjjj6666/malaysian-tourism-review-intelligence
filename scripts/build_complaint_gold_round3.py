"""
Merge complaint-topic gold round 2 with the fully annotated round 3 pack.

Round 2 is the current manually verified gold benchmark.
Round 3 adds 3,000 newly annotated rows from clean Malaysia-local candidate pools.
"""
from __future__ import annotations

from pathlib import Path
import json
import random

from openpyxl import load_workbook
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ROUND2_ALL = ROOT / "data" / "complaint_gold_round2" / "complaint_gold_all_round2.csv"
ROUND3_XLSX = (
    ROOT
    / "results"
    / "annotation_packs"
    / "complaint_topic_round3_2026-04-23"
    / "round3_annotation_pack.xlsx"
)
OUT = ROOT / "data" / "complaint_gold_round3"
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


def load_round2() -> pd.DataFrame:
    return pd.read_csv(ROUND2_ALL, encoding="utf-8-sig")


def load_round3() -> tuple[pd.DataFrame, dict]:
    wb = load_workbook(ROUND3_XLSX, data_only=False, read_only=True)
    ws = wb["ANNOTATION_PACK"]
    rows = list(ws.values)
    headers = list(rows[0])
    df = pd.DataFrame(rows[1:], columns=headers)
    for col in [
        "verified_lang",
        "verified_sentiment",
        "verified_complaint_topic",
        "secondary_topic_optional",
        "annotation_confidence",
        "notes",
        "text",
        "candidate_topic",
        "candidate_reason",
        "source_pool",
        "source",
        "domain",
        "item_name",
        "city",
        "country",
        "review_id",
        "priority_phase",
        "text_key",
    ]:
        if col in df.columns:
            df[col] = clean_str(df[col])

    invalid_lang = sorted(set(df["verified_lang"]) - VALID_LANGS)
    invalid_sent = sorted(set(df["verified_sentiment"]) - VALID_SENTIMENTS)
    invalid_topic = sorted(set(x for x in df["verified_complaint_topic"] if x) - VALID_TOPICS)
    if invalid_lang or invalid_sent or invalid_topic:
        raise SystemExit(
            f"Invalid round3 labels: lang={invalid_lang}, sent={invalid_sent}, topic={invalid_topic}"
        )

    core_missing = df[
        df["verified_lang"].eq("") | df["verified_sentiment"].eq("") | df["annotation_confidence"].eq("")
    ]
    if len(core_missing):
        raise SystemExit(f"Round3 contains blank core labels: {len(core_missing)} rows")

    missing_neg_topic = df[df["verified_sentiment"].eq("neg") & df["verified_complaint_topic"].eq("")]
    if len(missing_neg_topic):
        raise SystemExit(f"Round3 contains neg rows without topic: {len(missing_neg_topic)} rows")

    audit = {
        "round3_total_rows": int(len(df)),
        "round3_irrelevant_rows": int(df["verified_sentiment"].eq("irrelevant").sum()),
    }

    df = df[df["verified_sentiment"].ne("irrelevant")].copy().reset_index(drop=True)
    audit["round3_kept_after_irrelevant_drop"] = int(len(df))

    normalized_lang = df["verified_lang"].map(normalize_lang)

    out = pd.DataFrame()
    out["row_num"] = pd.NA
    out["complaint_lang_group"] = normalized_lang
    out["detected_lang_v2"] = normalized_lang
    out["weak_sent"] = df["weak_sent"]
    out["verified_lang"] = df["verified_lang"]
    out["verified_sentiment"] = df["verified_sentiment"]
    out["verified_complaint_topic"] = df["verified_complaint_topic"].replace("", pd.NA)
    out["notes"] = df["notes"].replace("", pd.NA)
    out["text"] = df["text"]
    out["rating"] = df["rating"]
    out["source"] = df["source"]
    out["domain"] = df["domain"]
    out["item_name"] = df["item_name"]
    out["city"] = df["city"]
    out["lang_hint"] = normalized_lang
    out["country"] = df["country"].replace("", "Malaysia")
    out["detected_lang"] = normalized_lang
    out["lang_confidence"] = pd.NA
    out["rating_norm"] = df["rating_norm"]
    out["source_pack"] = "complaint_topic_round3_phased_manual"
    out["lang_group_final"] = normalized_lang
    out["verified_theme"] = pd.NA
    out["page_url"] = pd.NA
    out["resolved_url"] = pd.NA
    out["internal_poi_id"] = pd.NA
    out["review_id"] = df["review_id"].replace("", pd.NA)
    out["address"] = pd.NA
    out["gold_round"] = "round3"
    out["round3_id"] = df["round3_id"]
    out["priority_phase"] = df["priority_phase"]
    out["secondary_topic_optional"] = df["secondary_topic_optional"].replace("", pd.NA)
    out["annotation_confidence"] = df["annotation_confidence"]
    out["candidate_topic"] = df["candidate_topic"].replace("", pd.NA)
    out["candidate_reason"] = df["candidate_reason"].replace("", pd.NA)
    out["keyword_hits"] = df["keyword_hits"].replace("", pd.NA)
    out["keyword_hit_count"] = df["keyword_hit_count"]
    out["source_pool"] = df["source_pool"].replace("", pd.NA)
    out["text_key"] = df["text_key"].replace("", pd.NA)

    return out, audit


def main() -> None:
    r2 = load_round2()
    r3, audit = load_round3()

    all_cols = list(dict.fromkeys([*r2.columns.tolist(), *r3.columns.tolist()]))
    r2 = r2.reindex(columns=all_cols)
    r3 = r3.reindex(columns=all_cols)

    r2["_dedup_key"] = build_dedup_key(r2)
    r3["_dedup_key"] = build_dedup_key(r3)

    before_concat = len(r2) + len(r3)
    all_gold = pd.concat([r2, r3], ignore_index=True)
    all_gold = all_gold.drop_duplicates(subset=["_dedup_key"], keep="first").reset_index(drop=True)
    dedup_dropped = before_concat - len(all_gold)

    round3_added = int((all_gold["source_pack"] == "complaint_topic_round3_phased_manual").sum())
    audit["dedup_dropped_after_concat"] = int(dedup_dropped)
    audit["round3_rows_added_after_dedup"] = round3_added

    all_gold = all_gold.drop(columns=["_dedup_key"])
    all_gold["row_num"] = range(1, len(all_gold) + 1)

    neg_only = all_gold[
        all_gold["verified_sentiment"].eq("neg") & all_gold["verified_complaint_topic"].notna()
    ].copy().reset_index(drop=True)

    train, holdout = safe_stratified_split(neg_only, test_size=0.4, random_state=42)
    val, test = safe_stratified_split(holdout, test_size=0.5, random_state=43)

    paths = {
        "all": OUT / "complaint_gold_all_round3.csv",
        "neg": OUT / "complaint_gold_neg_only_round3.csv",
        "train": OUT / "complaint_gold_neg_only_train.csv",
        "val": OUT / "complaint_gold_neg_only_val.csv",
        "test": OUT / "complaint_gold_neg_only_test.csv",
        "audit": OUT / "MERGE_AUDIT.json",
        "summary": OUT / "SUMMARY.md",
    }

    all_gold.to_csv(paths["all"], index=False, encoding="utf-8-sig")
    neg_only.to_csv(paths["neg"], index=False, encoding="utf-8-sig")
    train.to_csv(paths["train"], index=False, encoding="utf-8-sig")
    val.to_csv(paths["val"], index=False, encoding="utf-8-sig")
    test.to_csv(paths["test"], index=False, encoding="utf-8-sig")
    paths["audit"].write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8-sig")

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
        "# Complaint Gold Round 3 Summary",
        "",
        "## Merge audit",
        f"- round2 source: `{ROUND2_ALL}`",
        f"- round3 source: `{ROUND3_XLSX}`",
        f"- round3 total labeled rows: {audit['round3_total_rows']:,}",
        f"- round3 irrelevant rows dropped: {audit['round3_irrelevant_rows']:,}",
        f"- round3 kept after irrelevant drop: {audit['round3_kept_after_irrelevant_drop']:,}",
        f"- duplicates dropped after concat: {audit['dedup_dropped_after_concat']:,}",
        f"- round3 rows added after dedup: {audit['round3_rows_added_after_dedup']:,}",
        "",
        "## Dataset sizes",
        f"- all manually verified rows: {len(all_gold):,}",
        f"- negative complaint rows: {len(neg_only):,}",
        f"- train split: {len(train):,}",
        f"- validation split: {len(val):,}",
        f"- test split: {len(test):,}",
        "",
        "## All Gold: Sentiment",
        "```",
        all_gold["verified_sentiment"].value_counts().to_string(),
        "```",
        "",
        "## All Gold: Source Pack",
        "```",
        all_gold["source_pack"].value_counts().to_string(),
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
    ]
    paths["summary"].write_text("\n".join(md), encoding="utf-8-sig")

    for label, path in paths.items():
        print(f"[save:{label}] {path}")
    print("\n=== Round 3 negative language distribution ===")
    print(neg_only["lang_group_final"].value_counts().to_string())
    print("\n=== Round 3 negative topic distribution ===")
    print(neg_only["verified_complaint_topic"].value_counts().to_string())


if __name__ == "__main__":
    main()
