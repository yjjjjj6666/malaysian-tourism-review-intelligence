# -*- coding: utf-8 -*-
"""
Lever A - build a LARGE leakage-free annotation pool to SCALE the main multi-label
complaint gold benchmark (1,500 -> 5,000-10,000). English-primary, Malay secondary,
small Chinese, drawn from the Kaggle Malaysian restaurant review datasets (~362k rows)
which are SAME-DOMAIN as the internal benchmark (correct for scaling the main gold).

LEAKAGE CONTROL (strict): every candidate normalized-text-hash is dropped if it appears in
  - TAPT corpus (encoder pretraining)  data/tapt_corpus.txt + _val.txt
  - warehouse                          data/processed/master_all_langtagged.csv
  - sentiment grouped master           data/sentiment_grouped_v1/master_deduplicated.csv
  - complaint gold round4 (all)        data/complaint_gold_round4/complaint_gold_all_round4.csv
  - round5 expansion gold              data/round5_multilabel_annotation/.../round5_expansion_final_gold_1000.csv + final_gold_500
  - round10 external gold              data/new_audit_like_2026/annotation/round10_new_audit_like_gold.csv

Output:
  data/gold_expansion_2026/gold_expansion_annotation_worksheet_v1.csv
  data/gold_expansion_2026/gold_expansion_build_summary.json
"""
import sys, io, os, csv, re, json, hashlib, random, argparse
from collections import Counter, defaultdict
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(50_000_000)

from langdetect import detect, DetectorFactory, LangDetectException
DetectorFactory.seed = 0

ROOT = r"D:\下载软件\谷歌\malaysia_tourism_demo"
OUT_DIR = os.path.join(ROOT, "data", "gold_expansion_2026")
LABELS = ["food", "service", "facility_condition", "cleanliness", "value", "location_access", "other"]

SOURCES = [
    (r"data\external_sources\kaggle_malaysia_restaurant_review_datasets\GoogleReview_data_cleaned.csv", "google_kaggle", "Review", "Restaurant", "Location", "Rating"),
    (r"data\external_sources\kaggle_malaysia_restaurant_review_datasets\TripAdvisor_data_cleaned.csv", "tripadvisor_kaggle", "Review", "Restaurant", "Location", "Rating"),
]
EXCLUDE_CSV = [
    (r"data\processed\master_all_langtagged.csv", ["text"]),
    (r"data\sentiment_grouped_v1\master_deduplicated.csv", ["text"]),
    (r"data\complaint_gold_round4\complaint_gold_all_round4.csv", ["text"]),
    (r"data\round5_multilabel_annotation\expansion_final_gold_2026-05-13\round5_expansion_final_gold_1000.csv", ["text"]),
    (r"data\round5_multilabel_annotation\final_gold_2026-05-12\round5_multilabel_final_gold_500.csv", ["text"]),
    (r"data\new_audit_like_2026\annotation\round10_new_audit_like_gold.csv", ["review_text", "text"]),
]
EXCLUDE_TXT = [r"data\tapt_corpus.txt", r"data\tapt_corpus_val.txt"]

WS = re.compile(r"\s+"); PUNCT = re.compile(r"[^\w一-鿿]+")
def norm_hash(text):
    t = (text or "").lower().strip()
    t = PUNCT.sub(" ", t); t = WS.sub(" ", t).strip()
    return hashlib.md5(t.encode("utf-8")).hexdigest() if t else None

def detect_lang(text):
    try:
        d = detect(text)
    except LangDetectException:
        return "other"
    if d == "en": return "en"
    if d in ("ms", "id"): return "ms"          # langdetect tags Malay often as id
    if d.startswith("zh"): return "zh"
    return "other"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--min-chars", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20260624)
    ap.add_argument("--en-frac", type=float, default=0.70)
    ap.add_argument("--ms-frac", type=float, default=0.25)
    ap.add_argument("--zh-frac", type=float, default=0.05)
    ap.add_argument("--langdetect-budget", type=int, default=70000,
                    help="max rows to language-detect; bounds runtime. Malay/Chinese are scarce, so take what is found within budget.")
    args = ap.parse_args()
    random.seed(args.seed)

    # ---- exclusion hash set ----
    excl = set()
    for rel, cols in EXCLUDE_CSV:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p): print("  (excl csv missing):", rel); continue
        for r in csv.DictReader(open(p, encoding="utf-8", errors="replace")):
            c = next((k for k in cols if k in r and (r[k] or "").strip()), None)
            if c:
                h = norm_hash(r[c]);  excl.add(h) if h else None
    for rel in EXCLUDE_TXT:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p): print("  (excl txt missing):", rel); continue
        for line in open(p, encoding="utf-8", errors="replace"):
            h = norm_hash(line);  excl.add(h) if h else None
    print(f"exclusion hashes: {len(excl)}")

    # ---- read + dedup + leakage filter candidate rows ----
    seen = set(excl)
    cands = []
    for rel, platform, tcol, vcol, lcol, rcol in SOURCES:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p): print("  (source missing):", rel); continue
        kept = 0
        for r in csv.DictReader(open(p, encoding="utf-8", errors="replace")):
            text = (r.get(tcol) or "").strip()
            if len(text) < args.min_chars: continue
            h = norm_hash(text)
            if not h or h in seen: continue
            seen.add(h)
            cands.append({"platform": platform, "source_item": r.get(vcol, ""),
                          "location": r.get(lcol, ""), "rating": r.get(rcol, ""),
                          "review_text": text})
            kept += 1
        print(f"  {platform}: {kept} eligible (post-leakage)")
    random.shuffle(cands)
    print(f"total eligible (pre-langdetect): {len(cands)}")

    # ---- language-detect on survivors (budget-bounded; Malay/Chinese scarce -> take what is found) ----
    en_t = int(args.n * args.en_frac); ms_t = int(args.n * args.ms_frac); zh_t = int(args.n * args.zh_frac)
    buckets = {"en": [], "ms": [], "zh": []}
    need = {"en": en_t, "ms": ms_t, "zh": zh_t}
    checked = 0
    for c in cands:
        if checked >= args.langdetect_budget: break
        if all(len(buckets[k]) >= need[k] for k in buckets): break
        lang = detect_lang(c["review_text"])
        checked += 1
        if lang in buckets and len(buckets[lang]) < need[lang]:
            c["lang_detected"] = lang
            buckets[lang].append(c)
        if checked % 10000 == 0:
            print(f"  ...langdetect {checked} checked: en {len(buckets['en'])}, ms {len(buckets['ms'])}, zh {len(buckets['zh'])}", flush=True)
    sample = buckets["en"] + buckets["ms"] + buckets["zh"]
    random.shuffle(sample)
    print(f"langdetect checked {checked} rows -> en {len(buckets['en'])}, ms {len(buckets['ms'])}, zh {len(buckets['zh'])}")

    # ---- write worksheet ----
    os.makedirs(OUT_DIR, exist_ok=True)
    ws = os.path.join(OUT_DIR, "gold_expansion_annotation_worksheet_v1.csv")
    fields = ["gx_id", "platform", "source_item", "location", "rating", "lang_detected", "review_text"] \
             + ["ml_" + l for l in LABELS] + ["sentiment", "needs_discussion", "notes"]
    with open(ws, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for i, c in enumerate(sample, 1):
            row = {k: "" for k in fields}
            row.update({"gx_id": f"gx_{i:05d}", "platform": c["platform"], "source_item": c["source_item"],
                        "location": c["location"], "rating": c["rating"],
                        "lang_detected": c.get("lang_detected", ""), "review_text": c["review_text"]})
            w.writerow(row)

    summary = {
        "purpose": "Lever A: scale the MAIN multi-label complaint gold benchmark (same-domain restaurant reviews). NOT the Lever B cross-domain external test.",
        "target_n": args.n, "sampled_n": len(sample),
        "exclusion_hashes": len(excl),
        "per_language_sampled": {k: len(v) for k, v in buckets.items()},
        "langdetect_rows_checked": checked,
        "eligible_pre_langdetect": len(cands),
        "worksheet": os.path.relpath(ws, ROOT),
        "leakage_note": "dropped any text in TAPT corpus, warehouse, sentiment master, complaint gold round4, round5 gold, round10. 0 overlap by construction.",
        "domain_note": "Kaggle Malaysian RESTAURANT reviews = same domain as internal gold; correct for scaling the main benchmark. For the cross-platform domain-shift test (Lever B), keep the Round 10 booking-app data.",
        "next_step": "annotate with data/codebook_v2.md (multi-label ml_* columns, 3 annotators), adjudicate, then merge with existing 1,500 gold and re-split with grouped leakage control.",
    }
    with open(os.path.join(OUT_DIR, "gold_expansion_build_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=int)

    print("\n=== Lever A gold-expansion pool done ===")
    print("sampled:", len(sample), "| en/ms/zh:", {k: len(v) for k, v in buckets.items()})
    print("worksheet:", ws)

if __name__ == "__main__":
    main()
