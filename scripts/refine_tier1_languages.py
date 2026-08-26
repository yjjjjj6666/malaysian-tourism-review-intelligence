"""
Refine the detected_lang column on the existing langtagged parquet.
Fixes:
  - Japanese contamination in zh bucket (hiragana/katakana detection).
  - Mojibake / encoding garbage (high-ratio of replacement chars).
  - ms bucket was too permissive: demote en-ms code-switched to 'code_switched',
    keep 'ms' only for rows that are genuinely Malay-dominant.

Output: data/tier1/tier1_malaysia_venue_langtagged_v2.parquet
Then rebuilds the Tier 1-Eval labeling pack with the cleaner buckets.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

CJK = re.compile(r"[\u4e00-\u9fff]")
KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")  # hiragana + katakana => Japanese
HANGUL = re.compile(r"[\uac00-\ud7af]")              # Korean
GARBLE = re.compile(r"[\ufffd]")                      # replacement char from bad decode
MS_CUES = re.compile(
    r"\b(yang|dan|tidak|sangat|boleh|makan|bilik|sedap|tempat|untuk|dengan|sahaja|"
    r"kami|saya|awak|mereka|seperti|ini|itu|akan|kepada|daripada|pada|dalam|adalah|"
    r"sini|situ|sudah|belum|sempat|habis|enak|murah|mahal|besar|kecil|bagus|"
    r"terbaik|ramai|sebab|kerana|sebelum|selepas|waktu|pagi|malam|tengahari|"
    r"semalam|esok|tahun|bulan|hari|minggu|orang|anak|isteri|suami|kawan|"
    r"pergi|datang|balik|duduk|tinggal|tengok|tengah|lagi|banyak|sikit|kena|"
    r"nak|tak|dah|jom|je|pun|lah|kat|kita|lepas|pergi|jadi|macam|memang|"
    r"sempurna|seronok|selesa|bersih|kotor|hangat|panas|sejuk|lazat)\b",
    re.IGNORECASE,
)


def refine(text: str, old_lang: str) -> str:
    t = (text or "").strip()
    if not t:
        return "other"

    # Garbled encoding — drop
    if GARBLE.search(t):
        garble_ratio = len(GARBLE.findall(t)) / max(1, len(t))
        if garble_ratio > 0.02 or len(GARBLE.findall(t)) >= 3:
            return "garbled"

    # Japanese: hiragana or katakana present → ja (even if old was zh)
    if KANA.search(t):
        return "ja"

    # Korean
    if HANGUL.search(t):
        return "ko"

    # Chinese: CJK present, no kana/hangul
    if CJK.search(t):
        return "zh"

    # ASCII-only path — now decide en vs ms vs code_switched
    # Count Malay cue words and total word tokens
    tokens = re.findall(r"[A-Za-z']+", t)
    n_tokens = len(tokens)
    if n_tokens < 3:
        return "en" if old_lang == "en" else "other"
    ms_hits = len(MS_CUES.findall(t))
    ms_density = ms_hits / n_tokens

    # Strict ms: very high Malay density OR old tag was ms AND density >= 0.25
    if ms_density >= 0.4:
        return "ms"
    if old_lang == "ms" and ms_density >= 0.25:
        return "ms"
    if ms_hits >= 2 and ms_density >= 0.1:
        return "code_switched"
    if ms_hits >= 1 and old_lang == "ms":
        return "code_switched"

    return "en"


def main():
    src = ROOT / "data" / "tier1" / "tier1_malaysia_venue_langtagged.parquet"
    print(f"[load] {src}")
    df = pd.read_parquet(src)
    print(f"       {len(df):,} rows")

    print("[refine] applying v2 rules (fast, ~30s)...")
    df["detected_lang_v2"] = [
        refine(t, old) for t, old in zip(df["text"].astype(str), df["detected_lang"])
    ]

    out = ROOT / "data" / "tier1" / "tier1_malaysia_venue_langtagged_v2.parquet"
    df.to_parquet(out, index=False)
    print(f"[done] -> {out}")

    print("\n=== v2 language distribution ===")
    print(df["detected_lang_v2"].value_counts().to_string())

    print("\n=== migration matrix (v1 rows → v2 labels) ===")
    mig = pd.crosstab(df["detected_lang"], df["detected_lang_v2"])
    print(mig.to_string())

    # Rebuild the eval pack
    print("\n[pack] Rebuilding Tier 1-Eval labeling pack with v2 labels...")

    pool = df.copy()

    def pick(subset: pd.DataFrame, n: int) -> pd.DataFrame:
        if len(subset) <= n:
            return subset.copy()
        p = subset.copy()
        p["_len"] = p["text"].astype(str).str.len().clip(upper=400)
        p["_score"] = p["lang_confidence"].fillna(0.0) + p["_len"] / 800.0
        p = p.sort_values("_score", ascending=False).head(n * 2)
        return p.sample(n=n, random_state=42).drop(columns=["_len", "_score"])

    zh_pool = pool[pool["detected_lang_v2"] == "zh"]
    ms_pool = pool[pool["detected_lang_v2"] == "ms"]
    cs_pool = pool[pool["detected_lang_v2"] == "code_switched"]
    en_pool = pool[pool["detected_lang_v2"] == "en"]

    print(f"  available: zh={len(zh_pool)}, ms={len(ms_pool)}, "
          f"code_switched={len(cs_pool)}, en={len(en_pool)}")

    n_zh = min(150, len(zh_pool))
    n_ms = min(150, len(ms_pool))  # may be small
    n_cs = min(100, len(cs_pool))  # pad for Malay coverage
    n_en = 100

    zh = pick(zh_pool, n_zh)
    ms = pick(ms_pool, n_ms)
    cs = pick(cs_pool, n_cs)
    en = pick(en_pool, n_en)

    pack = pd.concat([zh, ms, cs, en], ignore_index=True)

    pack["verified_lang"] = ""
    pack["verified_theme"] = ""
    pack["verified_sentiment"] = ""
    pack["notes"] = ""
    front = [
        "detected_lang_v2", "lang_confidence",
        "verified_lang", "verified_theme", "verified_sentiment", "notes",
        "text", "rating", "source", "domain", "item_name",
    ]
    other = [c for c in pack.columns if c not in front]
    pack = pack[front + other]
    pack = pack.sample(frac=1.0, random_state=7).reset_index(drop=True)
    pack.insert(0, "row_num", range(1, len(pack) + 1))

    out_dir = ROOT / "results" / "annotation_packs" / "tier1_eval_2026-04-22"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "tier1_eval_pack.csv"
    pack.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n[done] -> {out_csv}")
    print(f"       total rows: {len(pack)} "
          f"(zh={n_zh}, ms={n_ms}, code_switched={n_cs}, en={n_en})")

    # Copy codebook if present
    old_cb = ROOT / "results/annotation_packs/manual_reannotation_2026-04-21/CODEBOOK.md"
    if old_cb.exists() and not (out_dir / "CODEBOOK.md").exists():
        shutil.copy(old_cb, out_dir / "CODEBOOK.md")
        print(f"[done] copied CODEBOOK.md")


if __name__ == "__main__":
    main()
