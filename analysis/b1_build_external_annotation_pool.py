# -*- coding: utf-8 -*-
"""
B1 - Build the EXPANDED external annotation pool (0 GPU).
Round 10 external-test is only 300 rows. To support a robust domain-shift /
domain-adaptation claim (Lever B), build a leakage-free 1,000-2,000 row external
candidate pool for annotation, drawn from genuinely different platforms/venues,
stratified by platform, with zh boosted via the Ctrip pool.

LEAKAGE CONTROL: every candidate whose normalized text matches any internal
complaint gold (Round 4 train/val/test/audit, Round 5 extension) OR the existing
Round 10 gold is dropped.

Outputs:
  data/external_expansion_2026/external_annotation_worksheet_v1.csv
  data/external_expansion_2026/external_pool_build_summary.json
"""
import sys, io, os, csv, re, json, hashlib, random, argparse
from collections import Counter, defaultdict
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(10_000_000)

ROOT = r"D:\下载软件\谷歌\malaysia_tourism_demo"
OUT_DIR = os.path.join(ROOT, "data", "external_expansion_2026")
LABELS = ["food", "service", "facility_condition", "cleanliness", "value", "location_access", "other"]

# --- candidate source pools (path, platform tag, text-column candidates) ---
SOURCES = [
    (r"data\new_audit_like_2026\raw\google_play_new_audit_like_raw.csv", "google_play", ["text", "review_text"]),
    (r"data\new_audit_like_2026\raw\google_reviews_new_audit_like_raw.csv", "google_reviews", ["text", "review_text"]),
    (r"data\new_audit_like_2026\raw\tripadvisor_new_audit_like_raw.csv", "tripadvisor", ["text", "review_text"]),
    (r"scrapers\output\ctrip_verified_malaysia_attractions_raw.csv", "ctrip", ["review", "text"]),
]
# --- exclusion sources (internal gold + round10) to prevent leakage ---
EXCLUDE = [
    (r"colab_bundles\complaint_topic_round4_multiseed\complaint_topic_round4_multiseed_bundle\data\complaint_gold_round4\complaint_gold_neg_only_train.csv", ["text"]),
    (r"colab_bundles\complaint_topic_round4_multiseed\complaint_topic_round4_multiseed_bundle\data\complaint_gold_round4\complaint_gold_neg_only_val.csv", ["text"]),
    (r"colab_bundles\complaint_topic_round4_multiseed\complaint_topic_round4_multiseed_bundle\data\complaint_gold_round4\complaint_gold_neg_only_test.csv", ["text"]),
    (r"colab_bundles\complaint_topic_round4_multiseed\complaint_topic_round4_multiseed_bundle\data\complaint_gold_round4\complaint_gold_natural_audit_neg_only.csv", ["text"]),
    (r"colab_bundles\round5_multilabel_train_extension_colab_bundle\data\round5_multilabel_annotation\final_gold_2026-05-12\round5_multilabel_train_extension_safe_only.csv", ["text"]),
    (r"data\new_audit_like_2026\annotation\round10_new_audit_like_gold.csv", ["review_text", "text"]),
]

WS = re.compile(r"\s+")
PUNCT = re.compile(r"[^\w一-鿿]+")
CJK = re.compile(r"[一-鿿]")

def norm_hash(text):
    t = (text or "").lower().strip()
    t = PUNCT.sub(" ", t)
    t = WS.sub(" ", t).strip()
    return hashlib.md5(t.encode("utf-8")).hexdigest() if t else None

def pick_col(row, candidates):
    for c in candidates:
        if c in row and (row[c] or "").strip():
            return c
    return None

def read_csv(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))

def guess_lang(text, existing):
    e = (existing or "").lower()
    if e.startswith("zh"): return "zh"
    if e in ("ms", "malay", "ms_related"): return "ms"
    if e in ("en", "english"): return "en"
    if CJK.search(text or ""):
        return "zh"
    return "en_or_ms"  # needs annotator confirmation

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--min-chars", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20260624)
    ap.add_argument("--complaint-bias", action="store_true",
                    help="prefer rating<=3 (more complaints); default keeps natural distribution")
    ap.add_argument("--mode", choices=["english-primary", "lang-balanced"], default="english-primary",
                    help="english-primary: take all English, add zh/ms as capped supplements (Malaysian-review reality)")
    ap.add_argument("--zh-frac", type=float, default=0.4, help="zh supplement as fraction of English count")
    ap.add_argument("--ms-frac", type=float, default=1.0, help="ms supplement as fraction of English count (1.0=keep all, ms is scarce)")
    args = ap.parse_args()
    random.seed(args.seed)

    # build exclusion hash set
    excl = set()
    for rel, cols in EXCLUDE:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print("  (exclusion missing, skipped):", rel); continue
        for r in read_csv(p):
            c = pick_col(r, cols)
            if c:
                h = norm_hash(r[c])
                if h: excl.add(h)
    print(f"exclusion hashes: {len(excl)}")

    # load + filter candidates
    seen = set(excl)  # also dedup candidates against each other
    cands = []
    src_stats = Counter()
    for rel, platform, tcols in SOURCES:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            print("  (source missing):", rel); continue
        rows = read_csv(p)
        kept = 0
        for r in rows:
            tcol = pick_col(r, tcols)
            if not tcol: continue
            text = (r[tcol] or "").strip()
            if len(text) < args.min_chars: continue
            h = norm_hash(text)
            if not h or h in seen: continue
            if args.complaint_bias:
                try:
                    if float(r.get("rating", r.get("rating_norm", "5")) or 5) > 3: continue
                except ValueError:
                    pass
            seen.add(h)
            lang_existing = r.get("final_lang") or r.get("lang_group_simple") or r.get("lang_hint") or r.get("review_language") or ""
            cands.append({
                "platform": platform,
                "source_item": r.get("item_name") or r.get("poi_name") or r.get("app_title") or r.get("location") or "",
                "date": r.get("date") or r.get("review_date") or "",
                "rating": r.get("rating") or r.get("rating_norm") or "",
                "language_guess": guess_lang(text, lang_existing),
                "review_text": text,
                "_hash": h,
            })
            kept += 1
        src_stats[platform] = kept
        print(f"  {platform}: {len(rows)} raw -> {kept} eligible")

    # LANGUAGE-stratified sampling: aim for balanced en / zh / ms (n/3 each), capped by eligibility.
    # en_or_ms (Latin script, ambiguous) is folded into the 'en' bucket for allocation; annotator confirms language later.
    def lang_bucket(c):
        return "en" if c["language_guess"] in ("en", "en_or_ms") else c["language_guess"]
    by_lang = defaultdict(list)
    for c in cands:
        by_lang[lang_bucket(c)].append(c)
    for v in by_lang.values():
        random.shuffle(v)
    eligible_by_lang = {k: len(v) for k, v in by_lang.items()}
    sample = []
    lang_taken = {}
    if args.mode == "english-primary":
        # English first (it is the scarce-but-target language for Malaysian reviews); zh/ms as capped supplements
        en_take = min(len(by_lang.get("en", [])), args.n)
        lang_taken["en"] = en_take
        sample.extend(by_lang.get("en", [])[:en_take])
        zh_take = min(len(by_lang.get("zh", [])), round(en_take * args.zh_frac))
        ms_take = min(len(by_lang.get("ms", [])), round(en_take * args.ms_frac))
        lang_taken["zh"] = zh_take; lang_taken["ms"] = ms_take
        sample.extend(by_lang.get("zh", [])[:zh_take])
        sample.extend(by_lang.get("ms", [])[:ms_take])
    else:
        per_lang_target = args.n // 3
        for lang in ("en", "zh", "ms"):
            take = min(per_lang_target, len(by_lang.get(lang, [])))
            lang_taken[lang] = take
            sample.extend(by_lang.get(lang, [])[:take])
    random.shuffle(sample)

    # write worksheet
    os.makedirs(OUT_DIR, exist_ok=True)
    ws_path = os.path.join(OUT_DIR, "external_annotation_worksheet_v1.csv")
    fields = ["ext_id", "platform", "source_item", "date", "rating", "language_guess", "review_text"] \
             + ["ml_" + l for l in LABELS] + ["sentiment", "needs_discussion", "notes"]
    with open(ws_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, c in enumerate(sample, 1):
            row = {k: "" for k in fields}
            row.update({
                "ext_id": f"ext_{i:05d}",
                "platform": c["platform"], "source_item": c["source_item"],
                "date": c["date"], "rating": c["rating"],
                "language_guess": c["language_guess"], "review_text": c["review_text"],
            })
            w.writerow(row)

    summary = {
        "target_n": args.n, "sampled_n": len(sample),
        "eligible_total": len(cands),
        "exclusion_hashes": len(excl),
        "complaint_bias": args.complaint_bias,
        "stratification": args.mode,
        "per_language_eligible": eligible_by_lang,
        "per_language_taken": lang_taken,
        "per_platform_eligible": dict(src_stats),
        "per_platform_sampled": Counter(c["platform"] for c in sample),
        "language_guess_sampled": Counter(c["language_guess"] for c in sample),
        "ms_scarcity_note": "ms eligible is limited by available Malay-language sources; for true balance, scrape more Malay reviews (e.g., Malay Google/Tripadvisor venues) and re-run.",
        "worksheet": os.path.relpath(ws_path, ROOT),
        "leakage_note": "every candidate normalized-text-hash checked against internal Round4/5 gold + Round10; 0 overlap by construction.",
        "next_step": "annotate with codebook_v2.md (multi-label ml_* columns); split into external-dev and external-test (external-test stays held-out).",
    }
    with open(os.path.join(OUT_DIR, "external_pool_build_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=int)

    print("\n=== B1 done ===")
    print("eligible total:", len(cands), "| sampled:", len(sample))
    print("per-platform sampled:", dict(Counter(c["platform"] for c in sample)))
    print("language guess sampled:", dict(Counter(c["language_guess"] for c in sample)))
    print("worksheet:", ws_path)

if __name__ == "__main__":
    main()
