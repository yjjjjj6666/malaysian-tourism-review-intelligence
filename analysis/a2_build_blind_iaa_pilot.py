# -*- coding: utf-8 -*-
"""
A2 - Build a BLIND 3-annotator multi-label IAA pilot pack (per Codex audit).

Fixes the anchoring bug: NO reference labels are shown to annotators.
- ~360 confirmed-complaint rows from Path A (Round-4 verified gold), stratified by
  language (boost zh/ms) and by the weak/confusable classes from A0 (location_access,
  other, cleanliness, food) -- ref_primary is used ONLY for stratification, never shown.
- ~40 Round-4 blank-topic rows so the is_complaint boundary is tested. These are
  candidates, not confirmed non-complaints.
- Three blind annotator copies containing the same items in independently shuffled
  row order + one internal key (held back, not given out).

Outputs (data/iaa_pilot_2026/):
  iaa_pilot_blind_annotator1.csv / _annotator2.csv / _annotator3.csv   (blind, shuffled)
  iaa_pilot_internal_key.csv                                           (ref labels, DO NOT SHARE)
  iaa_pilot_build_summary.json
"""
import sys, io, os, csv, re, json, hashlib, random
from collections import Counter, defaultdict
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(50_000_000)

ROOT = r"D:\下载软件\谷歌\malaysia_tourism_demo"
OUT = os.path.join(ROOT, "data", "iaa_pilot_2026")
LABELS = ["food", "service", "facility_condition", "cleanliness", "value", "location_access", "other"]
R4 = os.path.join(ROOT, "data", "complaint_gold_round4", "complaint_gold_all_round4.csv")
R5 = [os.path.join(ROOT, "data", "round5_multilabel_annotation", "final_gold_2026-05-12", "round5_multilabel_final_gold_500.csv"),
      os.path.join(ROOT, "data", "round5_multilabel_annotation", "expansion_final_gold_2026-05-13", "round5_expansion_final_gold_1000.csv")]
N_COMPLAINT = 360
N_NONCOMPLAINT = 40
WEAK = {"location_access", "other", "cleanliness", "food"}   # oversample these (A0)
SEED = 20260624
random.seed(SEED)

WS = re.compile(r"\s+"); PUNCT = re.compile(r"[^\w一-鿿]+")
def nh(t):
    t = (t or "").lower().strip(); t = PUNCT.sub(" ", t); t = WS.sub(" ", t).strip()
    return hashlib.md5(t.encode("utf-8")).hexdigest() if t else None
def read(p): return list(csv.DictReader(open(p, encoding="utf-8", errors="replace")))
def langb(r):
    l = (r.get("lang_group_final") or r.get("verified_lang") or "").lower()
    if l.startswith("zh"): return "zh"
    if l in ("ms", "ms_related", "malay"): return "ms"
    if l == "en": return "en"
    return "en"

r5h = set()
for p in R5:
    if os.path.exists(p):
        for r in read(p):
            c = next((k for k in ("text", "review_text") if k in r and (r[k] or "").strip()), None)
            if c: h = nh(r[c]); r5h.add(h) if h else None

rows = read(R4)
complaints, noncomplaints, seen = [], [], set()
for r in rows:
    text = (r.get("text") or "").strip()
    if len(text) < 15: continue
    h = nh(text)
    if not h or h in r5h or h in seen: continue
    seen.add(h)
    primary = (r.get("verified_complaint_topic") or "").strip()
    rec = {"text": text, "lang": langb(r), "domain": r.get("domain") or "",
           "ref_primary": primary, "ref_secondary": (r.get("secondary_topic_optional") or "").strip(),
           "ref_sentiment": r.get("verified_sentiment") or ""}
    (complaints if primary else noncomplaints).append(rec)

# ---- stratified pick of complaints: guarantee zh/ms, oversample weak classes ----
by_lang = defaultdict(list)
for c in complaints: by_lang[c["lang"]].append(c)
for v in by_lang.values(): random.shuffle(v)
pick = []
ms_take = min(len(by_lang["ms"]), 60); pick += by_lang["ms"][:ms_take]
zh_take = min(len(by_lang["zh"]), 80); pick += by_lang["zh"][:zh_take]
# English remainder, stratified by primary with weak-class oversampling
en = by_lang["en"]; random.shuffle(en)
need_en = N_COMPLAINT - len(pick)
en_weak = [c for c in en if c["ref_primary"] in WEAK]
en_other = [c for c in en if c["ref_primary"] not in WEAK]
pick += en_weak[:int(need_en * 0.6)] + en_other[:need_en - int(need_en * 0.6)]
pick = pick[:N_COMPLAINT]
# ---- non-complaints ----
random.shuffle(noncomplaints)
pick += noncomplaints[:N_NONCOMPLAINT]
random.shuffle(pick)

os.makedirs(OUT, exist_ok=True)
blind_fields = ["pilot_id", "language", "domain", "review_text", "is_complaint"] + ["ml_" + l for l in LABELS] + ["notes"]
key_fields = ["pilot_id", "language", "domain", "ref_primary", "ref_secondary", "ref_sentiment", "is_blank_topic_seed", "review_text"]
records = []
for i, c in enumerate(pick, 1):
    records.append((f"pilot_{i:04d}", c))

for ann in (1, 2, 3):
    ann_records = list(records)
    random.Random(SEED + ann).shuffle(ann_records)
    with open(os.path.join(OUT, f"iaa_pilot_blind_annotator{ann}.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=blind_fields); w.writeheader()
        for pid, c in ann_records:
            row = {k: "" for k in blind_fields}
            row.update({"pilot_id": pid, "language": c["lang"], "domain": c["domain"], "review_text": c["text"]})
            w.writerow(row)
with open(os.path.join(OUT, "iaa_pilot_internal_key.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=key_fields); w.writeheader()
    for pid, c in records:
        w.writerow({"pilot_id": pid, "language": c["lang"], "domain": c["domain"],
                    "ref_primary": c["ref_primary"], "ref_secondary": c["ref_secondary"],
                    "ref_sentiment": c["ref_sentiment"],
                    "is_blank_topic_seed": "yes" if not c["ref_primary"] else "",
                    "review_text": c["text"]})

summary = {
    "n_total": len(records), "n_complaint_seed": sum(1 for _, c in records if c["ref_primary"]),
    "n_blank_topic_seed": sum(1 for _, c in records if not c["ref_primary"]),
    "language_dist": dict(Counter(c["lang"] for _, c in records).most_common()),
    "ref_primary_dist_internal_only": dict(Counter(c["ref_primary"] or "(none)" for _, c in records).most_common()),
    "blind_files": [f"data/iaa_pilot_2026/iaa_pilot_blind_annotator{a}.csv" for a in (1, 2, 3)],
    "internal_key": "data/iaa_pilot_2026/iaa_pilot_internal_key.csv  (DO NOT SHARE with annotators)",
    "rules": [
        "Three annotators label the same 400 items independently with codebook_v2.md; row order differs by file.",
        "First decide is_complaint (yes/no). If yes, set every applicable ml_* topic to 1 (multi-label).",
        "No reference/model labels are shown. ref_primary is used only for sampling, kept in the internal key.",
        "Then run scripts/compute_multilabel_iaa.py on the three filled files.",
    ],
    "target": "Krippendorff alpha (MASI) >= 0.60 (aim 0.67+). If below, revise codebook_v2 and re-pilot. Do NOT mass-annotate before this passes.",
}
with open(os.path.join(OUT, "iaa_pilot_build_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=int)

print("=== A2 blind IAA pilot built ===")
print(f"total {len(records)} | complaint-seed {summary['n_complaint_seed']} | blank-topic-seed {summary['n_blank_topic_seed']}")
print("language:", summary["language_dist"])
print("blind annotator files x3 + internal key written to:", OUT)
print("NOTE: ref labels are ONLY in iaa_pilot_internal_key.csv (do not share).")
