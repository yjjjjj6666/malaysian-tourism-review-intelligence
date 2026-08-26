"""
Clean verified Malaysia-local Ctrip attraction reviews.

Input:
  scrapers/output/ctrip_verified_malaysia_attractions_raw.csv
  scrapers/output/ctrip_verified_malaysia_attractions_pois.csv

Outputs:
  data/ctrip_verified/ctrip_verified_malaysia_attractions_clean.parquet
  data/ctrip_verified/ctrip_verified_malaysia_attractions_clean.csv
  data/ctrip_verified/ctrip_verified_summary.md
  data/ctrip_verified/ctrip_verified_manual_audit_sample.csv
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "scrapers" / "output" / "ctrip_verified_malaysia_attractions_raw.csv"
POIS = ROOT / "scrapers" / "output" / "ctrip_verified_malaysia_attractions_pois.csv"
OUT_DIR = ROOT / "data" / "ctrip_verified"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CJK = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")


def classify_lang(text: str) -> str:
    text = str(text)
    if KANA.search(text):
        return "ja"
    cjk_count = len(CJK.findall(text))
    if cjk_count >= 3 and cjk_count / max(len(text), 1) >= 0.12:
        return "zh"
    return "other"


def rating_to_sentiment(value) -> str | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    if x <= 2.0:
        return "neg"
    if 2.5 <= x <= 3.5:
        return "neu"
    if x >= 4.0:
        return "pos"
    return None


def main() -> None:
    raw = pd.read_csv(RAW, encoding="utf-8-sig")
    pois = pd.read_csv(POIS, encoding="utf-8-sig")
    verified_ids = set(
        pois.loc[pois["is_malaysia_verified"].astype(str).str.lower().eq("true"), "internal_poi_id"]
        .dropna()
        .astype(int)
        .astype(str)
    )

    print(f"[load] raw rows: {len(raw):,}")
    print(f"[load] verified POIs: {len(verified_ids):,}")

    raw["internal_poi_id"] = raw["internal_poi_id"].astype(str)
    before = len(raw)
    df = raw[raw["internal_poi_id"].isin(verified_ids)].copy()
    print(f"[filter] verified-poi rows: {before:,} -> {len(df):,}")

    df = df.rename(columns={"review": "text"})
    df["text"] = df["text"].astype(str).str.strip()
    before = len(df)
    df = df[df["text"].str.len() >= 8].copy()
    df = df.drop_duplicates(subset=["internal_poi_id", "review_id", "text"]).reset_index(drop=True)
    print(f"[dedup] length>=8 + exact dedup: {before:,} -> {len(df):,}")

    df["detected_lang_v2"] = df["text"].apply(classify_lang)
    lang_ct = Counter(df["detected_lang_v2"])
    print(f"[lang] {dict(lang_ct.most_common())}")

    df_zh = df[df["detected_lang_v2"].eq("zh")].copy()
    df_zh["weak_sentiment"] = df_zh["rating"].apply(rating_to_sentiment)
    df_zh["source"] = "ctrip_verified_attractions"
    df_zh["domain"] = "attraction"
    df_zh["country"] = "Malaysia"
    df_zh["lang_group_final"] = "zh"

    sent_ct = Counter(df_zh["weak_sentiment"])
    rating_ct = Counter(df_zh["rating"].astype(str))
    poi_ct = df_zh.groupby(["poi_name", "district_name"]).size().sort_values(ascending=False)
    poi_neg = (
        df_zh[df_zh["weak_sentiment"].eq("neg")]
        .groupby(["poi_name", "district_name"])
        .size()
        .sort_values(ascending=False)
    )

    print(f"[zh] kept {len(df_zh):,}")
    print(f"[sentiment] {dict(sent_ct)}")
    print("[top POIs]")
    for (name, district), n in poi_ct.head(20).items():
        neg = int(poi_neg.get((name, district), 0))
        print(f"  {name:<18} {district:<8} total={n:<4} neg={neg}")

    keep_cols = [
        "text",
        "rating",
        "weak_sentiment",
        "detected_lang_v2",
        "lang_group_final",
        "source",
        "domain",
        "country",
        "poi_name",
        "poi_ename",
        "district_name",
        "district_ename",
        "address",
        "page_url",
        "resolved_url",
        "business_id",
        "internal_poi_id",
        "review_id",
        "user",
        "date",
        "useful",
    ]
    keep_cols = [c for c in keep_cols if c in df_zh.columns]
    out = df_zh[keep_cols].copy()
    out_csv = OUT_DIR / "ctrip_verified_malaysia_attractions_clean.csv"
    out_parquet = OUT_DIR / "ctrip_verified_malaysia_attractions_clean.parquet"
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out.to_parquet(out_parquet, index=False)
    print(f"[save] {out_csv}")
    print(f"[save] {out_parquet}")

    # Manual audit sample: over-sample non-positive rows because they are used
    # for complaint-topic annotation.
    audit_parts = []
    for label, n in [("neg", 30), ("neu", 30), ("pos", 30)]:
        part = out[out["weak_sentiment"].eq(label)]
        if len(part):
            audit_parts.append(part.sample(n=min(n, len(part)), random_state=42))
    audit = pd.concat(audit_parts, ignore_index=True) if audit_parts else out.head(0)
    audit_csv = OUT_DIR / "ctrip_verified_manual_audit_sample.csv"
    audit.to_csv(audit_csv, index=False, encoding="utf-8-sig")
    print(f"[save] {audit_csv}")

    md = [
        "# Verified Ctrip Malaysia Attractions Summary",
        "",
        f"- raw rows: {len(raw):,}",
        f"- rows from verified POIs: {len(df):,}",
        f"- zh-confirmed rows: {len(out):,}",
        f"- source file: `{RAW}`",
        f"- POI audit file: `{POIS}`",
        "",
        "## Weak Sentiment From Rating",
        "```",
        *[f"{k}: {v}" for k, v in sorted(sent_ct.items(), key=lambda kv: str(kv[0]))],
        "```",
        "",
        "## Rating Distribution",
        "```",
        *[f"{k}: {v}" for k, v in sorted(rating_ct.items(), key=lambda kv: str(kv[0]))],
        "```",
        "",
        "## Top POIs",
        "```",
    ]
    for (name, district), n in poi_ct.items():
        neg = int(poi_neg.get((name, district), 0))
        md.append(f"{name:<20} {district:<10} total={n:<5} neg={neg}")
    md.extend(
        [
            "```",
            "",
            "## Use Policy",
            "",
            "This dataset is safe to use only because every POI row is linked to a",
            "verified Ctrip Malaysia attraction page. The earlier auto-discovered",
            "`data/ctrip/ctrip_attractions_clean.parquet` remains excluded.",
        ]
    )
    summary = OUT_DIR / "ctrip_verified_summary.md"
    summary.write_text("\n".join(md), encoding="utf-8-sig")
    print(f"[save] {summary}")


if __name__ == "__main__":
    main()
