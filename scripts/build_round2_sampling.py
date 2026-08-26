"""
Round-2 stratified sampling for the journal-grade gold expansion.

Strategy:
  - Pull from Tier 1 langtagged v2 parquet (430k rows).
  - Exclude any text already in the existing 449-row gold.
  - Stratify by (lang bucket) × (rating-derived sentiment), heavily oversampling
    negative reviews (the 'complaint' signal, the thesis's core task).

Target new candidate counts:
  en              = 800   (neg 400 / neu 200 / pos 200)
  ms (pure)       = 400   (neg 200 / neu 100 / pos 100)
  code_switched   = 400   (neg 200 / neu 100 / pos 100)
  zh              = all available Tier 1 zh (≤709), to be expanded by Ctrip
  TOTAL           ≈ 1,600 from Tier 1 + ~700 from Ctrip (later) = ~2,300

Output:
  data/round2/round2_pool_pretier1.parquet        (full candidate pool from Tier 1)
  results/annotation_packs/round2_2026-04-23/
      round2_pack.csv                             (shuffled, blank verified_* cols)
      distribution.md
"""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/tier1/tier1_malaysia_venue_langtagged_v2.parquet"
OLD_GOLD = ROOT / "results/annotation_packs/tier1_eval_2026-04-22/tier1_eval_pack.csv"
OUT_DATA = ROOT / "data/round2"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_PACK = ROOT / "results/annotation_packs/round2_2026-04-23"
OUT_PACK.mkdir(parents=True, exist_ok=True)


def rating_to_sent(r, src):
    try:
        x = float(r)
    except (TypeError, ValueError):
        return None
    if src == "booking_hf_malaysia":
        x = x / 2.0
    if x >= 4.0:
        return "pos"
    if x <= 2.0:
        return "neg"
    if 2.5 <= x <= 3.5:
        return "neu"
    return None


def main():
    print(f"[load] {SRC}")
    df = pd.read_parquet(SRC)
    print(f"       {len(df):,} rows")

    # Exclude old gold texts to avoid leakage
    print(f"[exclude] loading old gold ...")
    for enc in ["utf-8-sig", "gbk"]:
        try:
            old = pd.read_csv(OLD_GOLD, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    old_texts = set(old["text"].astype(str).tolist())
    df = df[~df["text"].isin(old_texts)].copy()
    print(f"       excluded {len(old_texts)} old gold texts, {len(df):,} rows remain")

    # Compute weak sentiment
    df["weak_sent"] = [rating_to_sent(r, s) for r, s in zip(df["rating"], df["source"])]
    df = df[df["weak_sent"].notna()]
    print(f"[usable] {len(df):,} rows have usable rating → sentiment")

    print("\n=== availability matrix (lang × weak_sent) ===")
    avail = pd.crosstab(df["detected_lang_v2"], df["weak_sent"], margins=True)
    print(avail.to_string())

    # Target per-cell counts
    targets = [
        # (lang, weak_sent, n_target)
        ("en",            "neg", 400),
        ("en",            "neu", 200),
        ("en",            "pos", 200),
        ("ms",            "neg", 200),
        ("ms",            "neu", 100),
        ("ms",            "pos", 100),
        ("code_switched", "neg", 200),
        ("code_switched", "neu", 100),
        ("code_switched", "pos", 100),
        ("zh",            "neg", 999),  # take all available (≤709)
        ("zh",            "neu", 999),
        ("zh",            "pos", 999),
    ]

    rng = random.Random(42)
    chunks = []
    print("\n=== drawn per cell ===")
    for lang, sent, n_target in targets:
        pool = df[(df["detected_lang_v2"] == lang) & (df["weak_sent"] == sent)]
        n_take = min(len(pool), n_target)
        if n_take == 0:
            print(f"  {lang:<14} {sent:<3} target={n_target:<4} avail={len(pool):<4} taken={n_take:<4}  [EMPTY]")
            continue
        drawn = pool.sample(n=n_take, random_state=rng.randint(0, 2**31))
        chunks.append(drawn)
        print(f"  {lang:<14} {sent:<3} target={n_target:<4} avail={len(pool):<4} taken={n_take:<4}")

    pack = pd.concat(chunks, ignore_index=True)
    pack = pack.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Add blank verification columns
    pack["verified_lang"] = ""
    pack["verified_theme"] = ""
    pack["verified_sentiment"] = ""
    pack["notes"] = ""

    # Shuffle to fight annotator drift
    pack = pack.sample(frac=1.0, random_state=7).reset_index(drop=True)
    pack.insert(0, "row_num", range(1, len(pack) + 1))

    # Put verification columns near the front + text
    front = ["row_num", "detected_lang_v2", "weak_sent",
             "verified_lang", "verified_theme", "verified_sentiment", "notes",
             "text", "rating", "source", "domain", "item_name"]
    other = [c for c in pack.columns if c not in front]
    pack = pack[front + other]

    # Save full pool too for later resampling
    df_pool_path = OUT_DATA / "round2_pool_pretier1.parquet"
    df.to_parquet(df_pool_path, index=False)
    print(f"\n[pool] -> {df_pool_path} ({len(df):,} rows)")

    pack_path = OUT_PACK / "round2_pack.csv"
    pack.to_csv(pack_path, index=False, encoding="utf-8-sig")
    print(f"[pack] -> {pack_path} ({len(pack):,} rows)")

    # Distribution report
    report = [f"# Round-2 candidate pack — {pd.Timestamp.now().strftime('%Y-%m-%d')}\n"]
    report.append(f"**Total candidates**: {len(pack):,}\n")
    report.append("## By language\n")
    for k, v in Counter(pack["detected_lang_v2"]).most_common():
        report.append(f"- {k}: {v}")
    report.append("\n## By weak sentiment (from rating)\n")
    for k, v in Counter(pack["weak_sent"]).most_common():
        report.append(f"- {k}: {v}")
    report.append("\n## Cross-tab\n")
    ct = pd.crosstab(pack["detected_lang_v2"], pack["weak_sent"], margins=True)
    report.append("```\n" + ct.to_string() + "\n```\n")
    report.append("## By source\n")
    for k, v in Counter(pack["source"]).most_common():
        report.append(f"- {k}: {v}")
    (OUT_PACK / "distribution.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[dist] -> {OUT_PACK / 'distribution.md'}")


if __name__ == "__main__":
    main()
