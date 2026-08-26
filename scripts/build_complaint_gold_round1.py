"""
Build the first formal complaint-topic gold set from:

1. New complaint annotation workbook:
   results/annotation_packs/complaint_topic_round1/complaint_topic_pack.xlsx
2. Existing complaint seeds mapped from the old 449-row gold set:
   results/annotation_packs/complaint_topic_round1/complaint_seed_from_existing_gold.csv

Outputs:
  data/complaint_gold/
    - complaint_gold_all_round1.csv
    - complaint_gold_neg_only_round1.csv
    - complaint_gold_neg_only_val.csv
    - complaint_gold_neg_only_test.csv
    - SUMMARY.md

Design choices:
- `lang_group_final` collapses `ms` + `mixed` into `ms_related`
- `neg-only` is the main set for complaint-topic identification
- val/test split is stratified by (lang_group_final, verified_complaint_topic)
  where possible, with deterministic seed
"""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "results" / "annotation_packs" / "complaint_topic_round1"
OUT = ROOT / "data" / "complaint_gold"
OUT.mkdir(parents=True, exist_ok=True)

NEW_XLSX = SRC_DIR / "complaint_topic_pack.xlsx"
OLD_CSV = SRC_DIR / "complaint_seed_from_existing_gold.csv"


def lang_group_final(x: str) -> str:
    x = str(x).strip()
    if x in {"ms", "mixed"}:
        return "ms_related"
    return x


def load_new_pack() -> pd.DataFrame:
    df = pd.read_excel(NEW_XLSX)
    df = df.copy()
    df["source_pack"] = "complaint_topic_round1_new"
    return df


def load_old_seed() -> pd.DataFrame:
    df = pd.read_csv(OLD_CSV, encoding="utf-8-sig")
    df = df.copy()
    df["source_pack"] = "complaint_seed_from_existing_gold"
    # Align columns with the new pack where useful.
    for col in [
        "row_num",
        "complaint_lang_group",
        "detected_lang_v2",
        "weak_sent",
        "notes",
        "lang_hint",
        "country",
        "detected_lang",
        "lang_confidence",
        "rating_norm",
        "city",
    ]:
        if col not in df.columns:
            df[col] = ""
    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["verified_lang"] = df["verified_lang"].fillna("").astype(str).str.strip()
    df["verified_sentiment"] = df["verified_sentiment"].fillna("").astype(str).str.strip()
    df["verified_complaint_topic"] = (
        df["verified_complaint_topic"].fillna("").astype(str).str.strip()
    )
    df["text"] = df["text"].fillna("").astype(str)
    df["lang_group_final"] = df["verified_lang"].apply(lang_group_final)
    return df


def split_stratified(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = random.Random(seed)
    groups = df.groupby(["lang_group_final", "verified_complaint_topic"], dropna=False).indices
    val_idx, test_idx = [], []
    for _, idx in groups.items():
        idx = list(idx)
        rng.shuffle(idx)
        half = len(idx) // 2
        val_idx.extend(idx[:half])
        test_idx.extend(idx[half:])
    val = df.iloc[val_idx].sample(frac=1.0, random_state=1).reset_index(drop=True)
    test = df.iloc[test_idx].sample(frac=1.0, random_state=2).reset_index(drop=True)
    return val, test


def main():
    new = normalize(load_new_pack())
    old = normalize(load_old_seed())

    all_df = pd.concat([new, old], ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    neg = all_df[all_df["verified_sentiment"] == "neg"].copy().reset_index(drop=True)
    val, test = split_stratified(neg)

    all_path = OUT / "complaint_gold_all_round1.csv"
    neg_path = OUT / "complaint_gold_neg_only_round1.csv"
    val_path = OUT / "complaint_gold_neg_only_val.csv"
    test_path = OUT / "complaint_gold_neg_only_test.csv"

    all_df.to_csv(all_path, index=False, encoding="utf-8-sig")
    neg.to_csv(neg_path, index=False, encoding="utf-8-sig")
    val.to_csv(val_path, index=False, encoding="utf-8-sig")
    test.to_csv(test_path, index=False, encoding="utf-8-sig")

    summary = f"""# Complaint Gold Round 1

## All verified rows
- rows: {len(all_df)}
- lang_group_final: {dict(Counter(all_df['lang_group_final']).most_common())}
- sentiment: {dict(Counter(all_df['verified_sentiment']).most_common())}
- complaint_topic: {dict(Counter(all_df['verified_complaint_topic']).most_common())}
- domain: {dict(Counter(all_df['domain']).most_common())}

## Neg-only complaint set
- rows: {len(neg)}
- lang_group_final: {dict(Counter(neg['lang_group_final']).most_common())}
- complaint_topic: {dict(Counter(neg['verified_complaint_topic']).most_common())}
- domain: {dict(Counter(neg['domain']).most_common())}

## Neg-only split
- val: {len(val)}
- test: {len(test)}
- val lang_group_final: {dict(Counter(val['lang_group_final']).most_common())}
- test lang_group_final: {dict(Counter(test['lang_group_final']).most_common())}
- val complaint_topic: {dict(Counter(val['verified_complaint_topic']).most_common())}
- test complaint_topic: {dict(Counter(test['verified_complaint_topic']).most_common())}
"""
    (OUT / "SUMMARY.md").write_text(summary, encoding="utf-8")

    print(f"[done] -> {all_path} ({len(all_df)} rows)")
    print(f"[done] -> {neg_path} ({len(neg)} rows)")
    print(f"[done] -> {val_path} ({len(val)} rows)")
    print(f"[done] -> {test_path} ({len(test)} rows)")
    print(f"[done] -> {OUT / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
