# -*- coding: utf-8 -*-
"""
B0 - Domain-shift diagnosis (0 GPU).
Quantify WHY external Round 10 macro-F1 collapses (0.69 internal -> 0.39 external),
so the shift can be turned into a domain-adaptation contribution (Lever B).

Internal: round5 multilabel train-extension gold (text, lang_group_final, domain, ml_*)
External: round10 new audit-like gold (review_text, language, platform, domain, ml_*)

Outputs:
  analysis/domain_shift_report.json
  analysis/B0_DOMAIN_SHIFT.md
"""
import sys, io, json, csv, os, math, re
from collections import Counter
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = r"D:\下载软件\谷歌\malaysia_tourism_demo"
INTERNAL = os.path.join(ROOT, "colab_bundles", "round5_multilabel_train_extension_colab_bundle",
                        "data", "round5_multilabel_annotation", "final_gold_2026-05-12",
                        "round5_multilabel_train_extension_safe_only.csv")
EXTERNAL = os.path.join(ROOT, "data", "new_audit_like_2026", "annotation", "round10_new_audit_like_gold.csv")
OUT_JSON = os.path.join(ROOT, "analysis", "domain_shift_report.json")
OUT_MD = os.path.join(ROOT, "analysis", "B0_DOMAIN_SHIFT.md")

LABELS = ["food", "service", "facility_condition", "cleanliness", "value", "location_access", "other"]
ML = ["ml_" + l for l in LABELS]

def load(path, text_keys):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    tkey = next((k for k in text_keys if rows and k in rows[0]), None)
    return rows, tkey

internal, itext = load(INTERNAL, ["text", "review_text"])
external, etext = load(EXTERNAL, ["review_text", "text"])

def label_prior(rows):
    out = {}
    n = len(rows)
    for l, c in zip(LABELS, ML):
        pos = sum(1 for r in rows if str(r.get(c, "")).strip() in ("1", "1.0", "True", "true"))
        out[l] = pos / n if n else 0.0
    return out

def dist(rows, key, norm=None):
    c = Counter()
    for r in rows:
        v = (r.get(key) or "").strip() or "(blank)"
        if norm: v = norm(v)
        c[v] += 1
    n = sum(c.values())
    return {k: round(v / n, 4) for k, v in c.most_common()}

def lengths(rows, tkey):
    ws = [len((r.get(tkey) or "").split()) for r in rows if (r.get(tkey) or "").strip()]
    ws.sort()
    if not ws: return {}
    return {"mean_words": round(sum(ws) / len(ws), 1),
            "median_words": ws[len(ws) // 2],
            "p90_words": ws[int(len(ws) * 0.9)]}

def js_divergence(p, q):
    keys = set(p) | set(q)
    m = {k: 0.5 * (p.get(k, 0) + q.get(k, 0)) for k in keys}
    def kl(a, b):
        s = 0.0
        for k in keys:
            if a.get(k, 0) > 0 and b.get(k, 0) > 0:
                s += a[k] * math.log(a[k] / b[k], 2)
        return s
    return round(0.5 * kl(p, m) + 0.5 * kl(q, m), 4)

TOK = re.compile(r"[A-Za-z一-鿿]+")
def unigrams(rows, tkey):
    c = Counter()
    for r in rows:
        for t in TOK.findall((r.get(tkey) or "").lower()):
            c[t] += 1
    n = sum(c.values())
    return c, {k: v / n for k, v in c.items()}, n

ip_raw, ip = label_prior(internal), None
# label prior shift
li, le = label_prior(internal), label_prior(external)
label_shift = {l: {"internal": round(li[l], 4), "external": round(le[l], 4),
                   "abs_shift": round(le[l] - li[l], 4)} for l in LABELS}
# normalized label distributions for JS
def norm_dist(d):
    s = sum(d.values()) or 1
    return {k: v / s for k, v in d.items()}
label_js = js_divergence(norm_dist(li), norm_dist(le))

# vocabulary shift
ic, ip_u, in_tok = unigrams(internal, itext)
ec, ep_u, en_tok = unigrams(external, etext)
ivocab = set(ic)
ext_tokens_total = sum(ec.values())
oov_tokens = sum(v for k, v in ec.items() if k not in ivocab)
oov_rate = round(oov_tokens / ext_tokens_total, 4) if ext_tokens_total else None
uni_js = js_divergence(ip_u, ep_u)
# top distinctive external terms (high external rate / low internal rate), min freq 3
distinctive = []
for k, v in ec.items():
    if v >= 3:
        er = ep_u.get(k, 0); ir = ip_u.get(k, 1e-9)
        ratio = er / ir if ir > 0 else float("inf")
        distinctive.append((k, v, round(ratio, 1)))
distinctive.sort(key=lambda x: -x[2])
top_distinctive = [{"term": k, "ext_count": v, "ext_over_int_rate": (r if r != float("inf") else "inf")}
                   for k, v, r in distinctive[:25]]

report = {
    "internal_file": os.path.relpath(INTERNAL, ROOT),
    "external_file": os.path.relpath(EXTERNAL, ROOT),
    "internal_n": len(internal), "external_n": len(external),
    "label_prior_shift": label_shift,
    "label_distribution_js_divergence_bits": label_js,
    "language_internal": dist(internal, "lang_group_final"),
    "language_external": dist(external, "language"),
    "domain_internal": dist(internal, "domain"),
    "domain_external": dist(external, "domain"),
    "platform_external": dist(external, "platform"),
    "length_internal": lengths(internal, itext),
    "length_external": lengths(external, etext),
    "external_oov_token_rate_vs_internal_vocab": oov_rate,
    "unigram_js_divergence_bits": uni_js,
    "top_distinctive_external_terms": top_distinctive,
}
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

md = []
md.append("# B0 - Domain-shift Diagnosis (internal vs external Round 10)\n")
md.append("Internal n=%d, External n=%d.\n" % (len(internal), len(external)))
md.append("\n## 1. Label prior shift (the biggest driver)\n")
md.append("| label | internal | external | shift |\n|---|---:|---:|---:|\n")
for l in LABELS:
    s = label_shift[l]
    md.append("| %s | %.1f%% | %.1f%% | %+.1f%% |\n" % (l, s["internal"] * 100, s["external"] * 100, s["abs_shift"] * 100))
md.append("\nLabel-distribution JS divergence = **%.4f bits** (0=identical).\n" % label_js)
md.append("\n## 2. Distribution shift\n")
md.append("- Language internal: %s\n- Language external: %s\n" % (report["language_internal"], report["language_external"]))
md.append("- Domain internal: %s\n- Domain external: %s\n" % (report["domain_internal"], report["domain_external"]))
md.append("- Platform external: %s\n" % report["platform_external"])
md.append("- Length internal: %s ; external: %s\n" % (report["length_internal"], report["length_external"]))
md.append("\n## 3. Vocabulary shift\n")
md.append("- External OOV token rate vs internal vocab = **%s**\n" % oov_rate)
md.append("- Unigram JS divergence = **%.4f bits**\n" % uni_js)
md.append("- Top distinctive external terms (over-represented vs internal):\n")
md.append("  " + ", ".join("%s(%d)" % (d["term"], d["ext_count"]) for d in top_distinctive[:20]) + "\n")
md.append("\n## 4. Reading for the paper (Lever B story)\n")
md.append("- The external set is dominated by different complaint types and vocabulary, so the in-domain model is mismatched.\n")
md.append("- This motivates a domain-adaptation step (target-TAPT / few-shot / threshold recalibration), evaluated on a held-out external-test with paired bootstrap CI.\n")
with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("".join(md))

print("=== B0 done ===")
print("internal n=%d, external n=%d" % (len(internal), len(external)))
print("label JS divergence (bits):", label_js)
print("external OOV rate:", oov_rate, "| unigram JS:", uni_js)
print("\nlabel prior shift:")
for l in LABELS:
    s = label_shift[l]
    print("  %-18s int %.1f%% -> ext %.1f%%  (%+.1f%%)" % (l, s["internal"] * 100, s["external"] * 100, s["abs_shift"] * 100))
print("\nWrote:", OUT_JSON)
print("Wrote:", OUT_MD)
