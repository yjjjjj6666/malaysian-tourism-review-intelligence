"""
Reset only the verified_theme column in the annotated pack.
Preserves verified_lang and verified_sentiment.
Backs up the original first.

Run: python scripts/reset_theme_column.py
"""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PACK = ROOT / "results/annotation_packs/tier1_eval_2026-04-22/tier1_eval_pack.csv"


def main():
    assert PACK.exists(), f"missing {PACK}"

    # backup
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = PACK.with_name(f"tier1_eval_pack.backup_{stamp}.csv")
    shutil.copy(PACK, backup)
    print(f"[backup] -> {backup}")

    # Read whichever encoding works
    for enc in ["utf-8-sig", "gbk", "gb18030", "cp1252"]:
        try:
            df = pd.read_csv(PACK, encoding=enc)
            print(f"[read] encoding={enc}, rows={len(df)}")
            break
        except UnicodeDecodeError:
            continue
    else:
        raise SystemExit("could not decode CSV with any common encoding")

    # Pre-stats
    print("\n--- before ---")
    for c in ["verified_lang", "verified_theme", "verified_sentiment"]:
        n = df[c].astype(str).str.strip().replace({"nan": ""}).ne("").sum()
        print(f"  {c}: {n}/{len(df)} filled")

    # Reset theme only
    df["verified_theme"] = ""

    # Rewrite as UTF-8-SIG so Excel on Chinese Windows opens correctly AND
    # pandas reads back clean
    df.to_csv(PACK, index=False, encoding="utf-8-sig")
    print(f"\n[write] -> {PACK}  (utf-8-sig)")

    print("\n--- after ---")
    for c in ["verified_lang", "verified_theme", "verified_sentiment"]:
        n = df[c].astype(str).str.strip().replace({"nan": ""}).ne("").sum()
        print(f"  {c}: {n}/{len(df)} filled")

    print("\nNext:")
    print("  1. Read CODEBOOK_VENUE.md (the new 9-class codebook).")
    print("  2. Open tier1_eval_pack.csv and re-label ONLY the verified_theme column.")
    print("  3. Leave verified_lang and verified_sentiment untouched.")
    print("  4. Save as 'CSV UTF-8 (comma delimited)' in Excel (keeps the BOM).")


if __name__ == "__main__":
    main()
