# -*- coding: utf-8 -*-
"""
Lever A (Path A) - turn the existing Round-4 single-label verified gold (4,787 rows,
3,313 with a confirmed complaint topic) into a MULTI-LABEL re-annotation worksheet.
These are already-verified complaints, so re-labelling them multi-label is the fastest
way to grow the multi-label gold from 1,500 toward ~4,000.

- Keep only rows with a confirmed verified_complaint_topic (skip the 1,474 blank/non-complaint rows).
- Dedup against the existing Round-5 multi-label gold (1,500) by normalized-text hash.
- Show the previously verified single label as REFERENCE context, but leave ml_* EMPTY so
  annotators decide all 7 labels independently (clean multi-label IAA).
- Flag a random 300-row IAA subset for 3-annotator independent labelling.

Output:
  data/gold_relabel_2026/round4_multilabel_relabel_worksheet.csv
  data/gold_relabel_2026/round4_relabel_build_summary.json
"""
import sys, io, os, csv, re, json, hashlib, random
from collections import Counter
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(50_000_000)

ROOT = r"D:\下载软件\谷歌\malaysia_tourism_demo"
OUT_DIR = os.path.join(ROOT, "data", "gold_relabel_2026")
LABELS = ["food", "service", "facility_condition", "cleanliness", "value", "location_access", "other"]
R4 = os.path.join(ROOT, "data", "complaint_gold_round4", "complaint_gold_all_round4.csv")
R5 = [
    os.path.join(ROOT, "data", "round5_multilabel_annotation", "final_gold_2026-05-12", "round5_multilabel_final_gold_500.csv"),
    os.path.join(ROOT, "data", "round5_multilabel_annotation", "expansion_final_gold_2026-05-13", "round5_expansion_final_gold_1000.csv"),
]
IAA_SUBSET_N = 300
SEED = 20260624
random.seed(SEED)

WS = re.compile(r"\s+"); PUNCT = re.compile(r"[^\w一-鿿]+")
def nh(t):
    t = (t or "").lower().strip(); t = PUNCT.sub(" ", t); t = WS.sub(" ", t).strip()
    return hashlib.md5(t.encode("utf-8")).hexdigest() if t else None

def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8", errors="replace")))

# dedup set from round5 gold
r5_hash = set()
for p in R5:
    if os.path.exists(p):
        for r in read(p):
            c = next((k for k in ("text", "review_text") if k in r and (r[k] or "").strip()), None)
            if c:
                h = nh(r[c]);  r5_hash.add(h) if h else None
print(f"round5 dedup hashes: {len(r5_hash)}")

rows = read(R4)
print(f"round4 total: {len(rows)}")

def norm_sec(v):
    v = (v or "").strip()
    return "" if v.lower() in ("", "no_secondary", "none", "-", "nan") else v

kept = []
seen = set()
skipped_blank = skipped_dup = 0
for r in rows:
    text = (r.get("text") or "").strip()
    primary = (r.get("verified_complaint_topic") or "").strip()
    if not text or not primary:
        skipped_blank += 1; continue
    h = nh(text)
    if h in r5_hash or h in seen:
        skipped_dup += 1; continue
    seen.add(h)
    kept.append({
        "text": text,
        "lang": r.get("lang_group_final") or r.get("verified_lang") or "",
        "domain": r.get("domain") or "",
        "ref_primary": primary,
        "ref_secondary": norm_sec(r.get("secondary_topic_optional")),
        "ref_sentiment": r.get("verified_sentiment") or "",
    })

print(f"kept (confirmed complaint, deduped vs round5): {len(kept)} | skipped blank/non-complaint: {skipped_blank} | skipped dup: {skipped_dup}")

random.shuffle(kept)
iaa_idx = set(range(min(IAA_SUBSET_N, len(kept))))

os.makedirs(OUT_DIR, exist_ok=True)
ws_path = os.path.join(OUT_DIR, "round4_multilabel_relabel_worksheet.csv")
fields = ["r4mx_id", "iaa_subset", "lang", "domain", "ref_primary", "ref_secondary", "ref_sentiment", "review_text"] \
         + ["ml_" + l for l in LABELS] + ["sentiment", "needs_discussion", "notes"]
with open(ws_path, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
    for i, c in enumerate(kept):
        row = {k: "" for k in fields}
        row.update({
            "r4mx_id": f"r4mx_{i+1:05d}",
            "iaa_subset": "yes" if i in iaa_idx else "",
            "lang": c["lang"], "domain": c["domain"],
            "ref_primary": c["ref_primary"], "ref_secondary": c["ref_secondary"],
            "ref_sentiment": c["ref_sentiment"], "review_text": c["text"],
        })
        w.writerow(row)

summary = {
    "purpose": "Lever A Path A: re-label verified Round-4 single-label gold as multi-label (fastest way to scale the multi-label gold benchmark).",
    "round4_total": len(rows),
    "kept_for_relabel": len(kept),
    "skipped_blank_non_complaint": skipped_blank,
    "skipped_dup_vs_round5": skipped_dup,
    "iaa_subset_rows": len(iaa_idx),
    "language_dist": dict(Counter(c["lang"] for c in kept).most_common()),
    "ref_primary_dist": dict(Counter(c["ref_primary"] for c in kept).most_common()),
    "rows_with_existing_secondary": sum(1 for c in kept if c["ref_secondary"]),
    "worksheet": os.path.relpath(ws_path, ROOT),
    "annotation_rule": "Fill ml_* independently with codebook_v2.md. ref_primary/ref_secondary are CONTEXT only (the previously verified single label); decide all 7 labels yourself. The iaa_subset=yes rows are labelled by 3 annotators for Krippendorff alpha.",
    "next": "after annotation: compute multilabel IAA (target alpha>=0.60), adjudicate, merge with the 1,500 Round-5 gold, regroup-split with leakage control.",
}
with open(os.path.join(OUT_DIR, "round4_relabel_build_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=int)

print("\n=== Path A done ===")
print(f"worksheet rows: {len(kept)} (IAA subset {len(iaa_idx)})")
print("language dist:", dict(Counter(c["lang"] for c in kept).most_common()))
print("worksheet:", ws_path)
