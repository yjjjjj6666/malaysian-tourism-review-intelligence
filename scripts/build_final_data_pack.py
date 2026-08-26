"""
Build the final data pack for Route-B training.

Outputs under data/final/:
  - tier1_eval_val.csv            ~half of 449 verified rows, stratified by lang × theme
  - tier1_eval_test.csv           other half (untouched until final evaluation)
  - tier1_train.parquet           ~429k rows, weak sentiment labels from rating
  - tier2_zh_asap.parquet         46k ASAP Chinese restaurant reviews w/ sentiment
  - tier2_ms_mesolitica.parquet   ~300k subsample, prefer supervised sources
  - DATA_SUMMARY.md               one-pager for YANG
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "final"
OUT.mkdir(parents=True, exist_ok=True)

EVAL_SRC = ROOT / "results/annotation_packs/tier1_eval_2026-04-22/tier1_eval_pack.csv"
TIER1_LANGTAG = ROOT / "data/tier1/tier1_malaysia_venue_langtagged_v2.parquet"


# ---------- 1. split verified eval into val / test ----------

def split_eval_val_test() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(EVAL_SRC, encoding="utf-8-sig")
    assert len(df) == 449
    # Stratify by (verified_lang, verified_theme); 50/50 split
    rng = random.Random(42)
    groups = df.groupby(["verified_lang", "verified_theme"], dropna=False).indices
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


# ---------- 2. Tier 1 train pool ----------

def rating_to_sentiment(r) -> str:
    """Weak label: 4-5★→pos, 1-2★→neg, 3★→neu, missing→unknown"""
    try:
        x = float(r)
    except (TypeError, ValueError):
        return "unknown"
    if x >= 4.0:
        return "pos"
    if x <= 2.0:
        return "neg"
    if 2.5 <= x <= 3.5:
        return "neu"
    return "unknown"


def build_tier1_train(eval_texts: set[str]) -> pd.DataFrame:
    df = pd.read_parquet(TIER1_LANGTAG)
    before = len(df)
    df = df[~df["text"].isin(eval_texts)]
    print(f"  [tier1] removed {before - len(df):,} rows that appear in eval set")
    # Booking rating is 0-10, everything else 1-5. Normalize Booking → 1-5.
    def norm_rating(r, src):
        try:
            x = float(r)
        except (TypeError, ValueError):
            return None
        if src == "booking_hf_malaysia":
            return x / 2.0  # 10→5, 2→1
        return x
    df["rating_norm"] = [norm_rating(r, s) for r, s in zip(df["rating"], df["source"])]
    df["sentiment_weak"] = df["rating_norm"].apply(rating_to_sentiment)
    return df


# ---------- 3. ASAP Chinese aux ----------

def build_asap() -> pd.DataFrame:
    base = ROOT / "external_datasets/asap/data"
    frames = []
    for split, name in [("train", "train.csv"), ("val", "dev.csv"), ("test", "test.csv")]:
        p = base / name
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d = d[["review", "star"]].rename(columns={"review": "text", "star": "rating"})
        d["split"] = split
        d["sentiment_weak"] = d["rating"].apply(rating_to_sentiment)
        d["source"] = "asap_zh"
        d["domain"] = "restaurant"
        d["country"] = "China"  # honest: NOT Malaysia
        d["lang"] = "zh"
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    out = out[out["text"].astype(str).str.len() >= 10]
    return out


# ---------- 4. Mesolitica Malay aux (subsample) ----------

def build_malay(target_n: int = 300_000) -> pd.DataFrame:
    # Preference order for sources (high quality first)
    priority = {
        "supervised-twitter": 1,
        "supervised_twitter_politics": 1,
        "polarity": 2,
        "news": 2,
        "amazon-bm": 2,
        "yelp-bm": 2,
        "imdb-bm": 2,
        "chatgpt-3.5-sentiment": 3,
        "twitter": 4,
        "semisupervised-twitter": 5,
        "semisupervised-twitter-3class": 5,
    }
    path = ROOT / "external_datasets/malay_sentiment_mesolitica/sentiment.jsonl"
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            rows.append(d)
    df = pd.DataFrame(rows)
    df["priority"] = df["source"].map(priority).fillna(9).astype(int)
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.len() >= 10]
    # Greedy take by priority until target_n
    df = df.sort_values(["priority"]).reset_index(drop=True)
    df = df.head(target_n).copy()

    sent_map = {"positive": "pos", "negative": "neg", "neutral": "neu"}
    df["sentiment_weak"] = df["sentiment"].map(sent_map)
    df = df.rename(columns={"split": "orig_split"})
    df["source_dataset"] = "mesolitica_malay"
    df["domain"] = "social_media"
    df["country"] = "Malaysia_Indonesia_mix"
    df["lang"] = "ms"
    return df[["text", "sentiment_weak", "source", "priority", "orig_split",
               "source_dataset", "domain", "country", "lang"]]


# ---------- main ----------

def main():
    print("[1/4] Split eval into val/test (stratified by lang × theme)...")
    val, test = split_eval_val_test()
    val.to_csv(OUT / "tier1_eval_val.csv", index=False, encoding="utf-8-sig")
    test.to_csv(OUT / "tier1_eval_test.csv", index=False, encoding="utf-8-sig")
    print(f"       val={len(val)}, test={len(test)}")
    print(f"       val lang dist: {Counter(val['verified_lang']).most_common()}")
    print(f"       test lang dist: {Counter(test['verified_lang']).most_common()}")

    eval_texts = set(val["text"].tolist()) | set(test["text"].tolist())

    print("\n[2/4] Build Tier 1 training pool (weak labels from rating)...")
    t1 = build_tier1_train(eval_texts)
    t1.to_parquet(OUT / "tier1_train.parquet", index=False)
    print(f"       rows: {len(t1):,}")
    print(f"       weak sentiment dist: {Counter(t1['sentiment_weak']).most_common()}")
    print(f"       lang (v2) dist: {Counter(t1['detected_lang_v2']).most_common()}")

    print("\n[3/4] Build ASAP Chinese aux...")
    asap = build_asap()
    asap.to_parquet(OUT / "tier2_zh_asap.parquet", index=False)
    print(f"       rows: {len(asap):,}")
    print(f"       sentiment dist: {Counter(asap['sentiment_weak']).most_common()}")

    print("\n[4/4] Build Mesolitica Malay aux (subsample 300k prioritizing supervised)...")
    ms = build_malay(300_000)
    ms.to_parquet(OUT / "tier2_ms_mesolitica.parquet", index=False)
    print(f"       rows: {len(ms):,}")
    print(f"       source mix: {Counter(ms['source']).most_common()}")
    print(f"       sentiment dist: {Counter(ms['sentiment_weak']).most_common()}")

    # summary md
    summary = f"""# Final Data Pack — {pd.Timestamp.now().strftime('%Y-%m-%d')}

## Tier 1 eval (human-verified, YANG JIONG, 2026-04-22)
- val: {len(val)} rows — used for model selection / hyperparam tuning
- test: {len(test)} rows — held out, final numbers only

Lang distribution (val):  {dict(Counter(val['verified_lang']).most_common())}
Lang distribution (test): {dict(Counter(test['verified_lang']).most_common())}

Theme distribution (val+test):
{pd.concat([val, test])['verified_theme'].value_counts().to_string()}

## Tier 1 train (weak supervision, rating → sentiment)
- rows: {len(t1):,}
- lang (v2): {dict(Counter(t1['detected_lang_v2']).most_common())}
- sentiment_weak: {dict(Counter(t1['sentiment_weak']).most_common())}

## Tier 2 aux — Chinese (ASAP, Meituan-Dianping, NAACL 2021)
- rows: {len(asap):,}
- domain: Chinese restaurants (NOT Malaysia). Used only as pretrain weight init.

## Tier 2 aux — Malay (Mesolitica combined)
- rows: {len(ms):,} (subsampled from 3.26M, prioritizing supervised sources)
- domain: mostly Twitter + some Amazon/Yelp/IMDb translations. Used as pretrain.

## Files
- data/final/tier1_eval_val.csv
- data/final/tier1_eval_test.csv
- data/final/tier1_train.parquet
- data/final/tier2_zh_asap.parquet
- data/final/tier2_ms_mesolitica.parquet

## Next
Package into Colab zip + Route-B Tri-Task + LangGate training.
"""
    (OUT / "DATA_SUMMARY.md").write_text(summary, encoding="utf-8")
    print(f"\n[done] -> {OUT / 'DATA_SUMMARY.md'}")


if __name__ == "__main__":
    main()
