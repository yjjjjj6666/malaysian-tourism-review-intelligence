"""
Scan Tier 1 language distribution and build the Tier 1-Eval candidate pool.

1. Run langdetect on every row of tier1_malaysia_venue.parquet.
2. Report en / zh / ms / mixed / other counts.
3. Emit tier1_eval_candidates.csv for manual verification:
   - all zh-detected rows (bounded to max 1000)
   - all ms-detected rows (bounded to max 1000)
   - random 500 en rows as controls
   Columns kept blank for you to fill: verified_lang, verified_theme, verified_sentiment.

Run:  python scripts/scan_tier1_languages.py
"""
from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 0  # deterministic

ROOT = Path(__file__).resolve().parent.parent
TIER1 = ROOT / "data" / "tier1" / "tier1_malaysia_venue.parquet"
OUT_DIR = ROOT / "data" / "tier1"

CJK = re.compile(r"[\u4e00-\u9fff]")
# Malay cue words — helps recover short-text rows that langdetect mislabels
MS_CUES = re.compile(
    r"\b(yang|dan|tidak|sangat|boleh|makan|bilik|sedap|tempat|untuk|dengan|sahaja|"
    r"kami|saya|awak|mereka|seperti|ini|itu|akan|kepada|daripada|pada|dalam|adalah)\b",
    re.IGNORECASE,
)


def classify(text: str) -> tuple[str, float]:
    """Return (lang, confidence). Language one of en / zh / ms / mixed / other."""
    t = (text or "").strip()
    if len(t) < 5:
        return "other", 0.0

    has_cjk = bool(CJK.search(t))
    has_ms_cues = bool(MS_CUES.search(t))

    try:
        langs = detect_langs(t)
    except LangDetectException:
        langs = []

    top = langs[0] if langs else None
    top_code = top.lang if top else ""
    top_prob = float(top.prob) if top else 0.0

    # Decision tree
    if has_cjk and top_code in ("zh-cn", "zh-tw", "ko", "ja"):
        # Mix of CJK with ASCII? Call it mixed
        ascii_ratio = sum(1 for c in t if c.isascii() and c.isalpha()) / max(1, len(t))
        if ascii_ratio > 0.3:
            return "mixed", top_prob
        return "zh", top_prob
    if has_cjk:
        return "zh", 0.8  # langdetect guessed wrong but CJK is present

    if top_code == "id" or has_ms_cues:
        # langdetect treats Malay as Indonesian (very similar). ms_cues confirm.
        return "ms", top_prob if top_code == "id" else 0.6

    if top_code == "en":
        # Check for mixed en + ms cues or en + CJK — already handled above for CJK
        if has_ms_cues:
            return "mixed", top_prob
        return "en", top_prob

    return "other", top_prob


def main():
    print(f"[load] {TIER1}")
    df = pd.read_parquet(TIER1)
    n = len(df)
    print(f"       {n:,} rows")

    print(f"[langdetect] scanning all {n:,} rows (ETA ~15-20 min)...")
    detected_lang = []
    confidence = []
    for i, t in enumerate(df["text"].astype(str).tolist()):
        lang, conf = classify(t)
        detected_lang.append(lang)
        confidence.append(conf)
        if (i + 1) % 20000 == 0:
            print(f"  {i+1:,}/{n:,}  ({100*(i+1)/n:.1f}%)")

    df["detected_lang"] = detected_lang
    df["lang_confidence"] = confidence

    out_parquet = OUT_DIR / "tier1_malaysia_venue_langtagged.parquet"
    df.to_parquet(out_parquet, index=False)
    print(f"\n[done] -> {out_parquet}")

    print("\n=== Language distribution ===")
    print(df["detected_lang"].value_counts().to_string())

    print("\n=== By source × language ===")
    print(df.groupby(["source", "detected_lang"]).size().unstack(fill_value=0).to_string())

    # Build Tier 1-Eval candidate pool
    print("\n[build] Tier 1-Eval candidate pool for manual verification...")
    random.seed(42)

    zh_pool = df[df["detected_lang"] == "zh"].copy()
    ms_pool = df[df["detected_lang"] == "ms"].copy()
    mixed_pool = df[df["detected_lang"] == "mixed"].copy()
    en_pool = df[df["detected_lang"] == "en"].copy()

    def sample(pool: pd.DataFrame, n_max: int) -> pd.DataFrame:
        if len(pool) <= n_max:
            return pool
        return pool.sample(n=n_max, random_state=42)

    cand_zh = sample(zh_pool, 1000)
    cand_ms = sample(ms_pool, 1000)
    cand_mixed = sample(mixed_pool, 500)
    cand_en = sample(en_pool, 500)

    cand = pd.concat([cand_zh, cand_ms, cand_mixed, cand_en], ignore_index=True)
    cand["verified_lang"] = ""
    cand["verified_theme"] = ""
    cand["verified_sentiment"] = ""
    cand["notes"] = ""

    # Reorder for easy labeling
    front = ["detected_lang", "lang_confidence", "verified_lang",
             "verified_theme", "verified_sentiment", "notes", "text",
             "rating", "source", "domain", "item_name"]
    other = [c for c in cand.columns if c not in front]
    cand = cand[front + other]

    out_cand = OUT_DIR / "tier1_eval_candidates.csv"
    cand.to_csv(out_cand, index=False, encoding="utf-8-sig")
    print(f"[done] -> {out_cand}")
    print(f"       zh={len(cand_zh)}, ms={len(cand_ms)}, mixed={len(cand_mixed)}, en={len(cand_en)}")
    print(f"       total candidate rows: {len(cand):,}")
    print("\nNext: open tier1_eval_candidates.csv, verify lang/theme/sentiment for ~400 rows,")
    print("      prioritizing zh + ms. Then we build the final Tier 1-Eval test set.")


if __name__ == "__main__":
    main()
