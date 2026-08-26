"""
Build the focused Tier 1-Eval labeling pack (~400 rows) from the candidate pool.

Strategy:
  - 150 zh (prioritize higher lang_confidence + longer text for easier verification)
  - 150 ms (same)
  - 50 mixed (all 19 that exist + pad with ms rows containing english cues)
  - 100 en (random stratified across sources as control)

Output: results/annotation_packs/tier1_eval_2026-04-22/
  - tier1_eval_pack.csv        (400 rows, 3 columns to fill)
  - CODEBOOK.md                (copied from existing re-annotation pack)
  - README.md                  (workflow for YANG JIONG)
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "tier1" / "tier1_eval_candidates.csv"
LANGTAG = ROOT / "data" / "tier1" / "tier1_malaysia_venue_langtagged.parquet"

OUT_DIR = ROOT / "results" / "annotation_packs" / "tier1_eval_2026-04-22"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OLD_CODEBOOK = ROOT / "results" / "annotation_packs" / "manual_reannotation_2026-04-21" / "CODEBOOK.md"


def pick(pool: pd.DataFrame, n: int) -> pd.DataFrame:
    """Pick n rows preferring higher confidence + longer text."""
    if len(pool) <= n:
        return pool.copy()
    p = pool.copy()
    p["_len"] = p["text"].astype(str).str.len().clip(upper=400)
    p["_score"] = p["lang_confidence"].fillna(0.0) + p["_len"] / 800.0
    p = p.sort_values("_score", ascending=False).head(n * 2)
    return p.sample(n=n, random_state=42).drop(columns=["_len", "_score"])


def main():
    # Prefer re-reading from the parquet so we have full columns
    df = pd.read_parquet(LANGTAG)
    print(f"[load] {len(df):,} rows from langtagged parquet")

    zh = pick(df[df["detected_lang"] == "zh"], 150)
    ms = pick(df[df["detected_lang"] == "ms"], 150)
    mx = df[df["detected_lang"] == "mixed"].copy()
    if len(mx) < 50:
        extra = pick(df[df["detected_lang"] == "ms"].drop(ms.index, errors="ignore"), 50 - len(mx))
        mx = pd.concat([mx, extra], ignore_index=False)
    en = pick(df[df["detected_lang"] == "en"], 100)

    pack = pd.concat([zh, ms, mx, en], ignore_index=True)

    # Assemble final columns (blank for user to fill)
    pack["verified_lang"] = ""
    pack["verified_theme"] = ""
    pack["verified_sentiment"] = ""
    pack["notes"] = ""

    front = [
        "detected_lang", "lang_confidence",
        "verified_lang", "verified_theme", "verified_sentiment", "notes",
        "text", "rating", "source", "domain", "item_name",
    ]
    other = [c for c in pack.columns if c not in front]
    pack = pack[front + other]

    # Shuffle so you don't label 150 zh in a row (fights drift)
    pack = pack.sample(frac=1.0, random_state=7).reset_index(drop=True)
    pack.insert(0, "row_num", range(1, len(pack) + 1))

    out_csv = OUT_DIR / "tier1_eval_pack.csv"
    pack.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[done] -> {out_csv}")
    print(f"       rows={len(pack)}, of which zh={len(zh)}, ms={len(ms)}, mixed={len(mx)}, en={len(en)}")

    # Copy codebook
    if OLD_CODEBOOK.exists():
        shutil.copy(OLD_CODEBOOK, OUT_DIR / "CODEBOOK.md")
        print(f"[done] copied CODEBOOK.md")

    # Write README
    (OUT_DIR / "README.md").write_text(
        _readme_text(len(zh), len(ms), len(mx), len(en)),
        encoding="utf-8",
    )
    print(f"[done] -> {OUT_DIR / 'README.md'}")


def _readme_text(n_zh: int, n_ms: int, n_mixed: int, n_en: int) -> str:
    return f"""# Tier 1-Eval Labeling Pack — 2026-04-22

## What this is

The Malaysia-local tri-lingual **evaluation** subset for the thesis.
This is the set against which cross-lingual transfer claims (zh / ms) will be
measured. Must be human-verified.

## Composition

- **{n_zh} zh** candidates (detected by langdetect + CJK regex)
- **{n_ms} ms** candidates (detected by langdetect + Malay cue words)
- **{n_mixed} mixed** / code-switched candidates
- **{n_en} en** candidates (controls)
- **Total: {n_zh + n_ms + n_mixed + n_en} rows** — shuffled to fight drift.

## Columns to fill

For every row, fill THREE columns:

1. `verified_lang` — one of: `en` / `zh` / `ms` / `mixed` / `other`
   - `mixed` = genuinely two languages in one review (not just a name/brand in another script)
   - `other` = Tagalog / Thai / Arabic / garbled / rating-only text

2. `verified_theme` — one of the 9 codes in `CODEBOOK.md`:
   `booking` / `support` / `food` / `pricing` / `scam` / `tech` / `cleanliness` / `service` / `other`

3. `verified_sentiment` — one of: `pos` / `neg` / `neu`
   - Tie-break rule: if review contains both praise and complaint, pick the one
     that dominates the overall impression. If genuinely balanced → `neu`.

`notes` is optional (write 1 short phrase if ambiguous).

## How to label

1. Read `CODEBOOK.md` first. Re-read the worked examples until obvious.
2. Open `tier1_eval_pack.csv` in Excel / LibreOffice / Google Sheets.
3. **Hide the `detected_lang` and `lang_confidence` columns** while labeling so
   you're not anchored by the machine guess. Un-hide only to spot-check at the
   end.
4. Label row by row. ~30-60 seconds per row. Take a break every 50 rows.
5. Save as CSV (UTF-8 with BOM — Excel's default "CSV UTF-8" is fine).

## Time estimate

~400 rows × ~45 sec = **3-5 hours** of focused work. Split across 2-3 sessions.

## What happens after

When you return the filled CSV, I will:

1. Report agreement between your `verified_lang` and `detected_lang` (diagnostic
   for how much we can trust langdetect on the remaining 430k rows).
2. Partition the pack into final **val** (half) and **test** (half), stratified
   by language × theme.
3. Update the training pipeline to train Route-B on the en-dominant Tier 1 pool
   + ASAP (zh aux) + combined-malay-sentiment (ms aux), and evaluate on this
   verified tri-lingual set.

## DO NOT

- DO NOT paste text into ChatGPT / Claude / any other AI to "help you decide".
  These labels are the ground truth of your thesis. An AI-labeled "gold" set is
  exactly the mistake we're fixing from the previous pack.
- DO NOT change `text`, `source`, `rating`, or any other column besides the four
  blank ones.
- DO NOT drop rows you find annoying. If a row is genuinely unlabelable, fill
  `verified_lang=other`, `verified_theme=other`, `verified_sentiment=neu`, and
  note why.
"""


if __name__ == "__main__":
    main()
