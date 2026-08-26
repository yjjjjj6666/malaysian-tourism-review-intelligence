# -*- coding: utf-8 -*-
"""
A0 - IAA confusion diagnosis (0 GPU).
Why is the two-round Cohen's kappa only 0.48? Find the class pairs and classes
that drive disagreement, so the codebook (Lever A1) can be tightened where it matters.

Inputs (main repo root):
  data/iaa_round4/iaa_report.json            (round-2 7x7 confusion matrix; rows=annotator1, cols=annotator2)
  data/iaa_round4/iaa_topic_disagreements.csv (row_num, lang_bucket, domain_norm, text, annotator1, annotator2)

Outputs:
  analysis/iaa_confusion_pairs.json
  analysis/A0_IAA_DIAGNOSIS.md
"""
import sys, io, json, csv, os
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

ROOT = r"D:\下载软件\谷歌\malaysia_tourism_demo"
REPORT = os.path.join(ROOT, "data", "iaa_round4", "iaa_report.json")
DISAG = os.path.join(ROOT, "data", "iaa_round4", "iaa_topic_disagreements.csv")
OUT_JSON = os.path.join(ROOT, "analysis", "iaa_confusion_pairs.json")
OUT_MD = os.path.join(ROOT, "analysis", "A0_IAA_DIAGNOSIS.md")

with open(REPORT, encoding="utf-8") as f:
    rep = json.load(f)

labels = rep["topic_labels"]                      # 7 labels in matrix order
M = rep["process"]["round2"]["topic"]["confusion_matrix"]   # rows=annotator1, cols=annotator2
n = sum(sum(r) for r in M)
official_kappa = rep["summary"]["official_kappa_topic"]

# --- per-class agreement (annotator1 perspective: diagonal / row sum) ---
per_class = []
for i, lab in enumerate(labels):
    row_sum = sum(M[i])
    col_sum = sum(M[j][i] for j in range(len(labels)))
    diag = M[i][i]
    per_class.append({
        "label": lab,
        "annotator1_count": row_sum,
        "annotator2_count": col_sum,
        "agreed": diag,
        "agreement_rate_given_annotator1": round(diag / row_sum, 4) if row_sum else None,
    })
per_class_sorted = sorted(per_class, key=lambda d: (d["agreement_rate_given_annotator1"] is None, d["agreement_rate_given_annotator1"]))

# --- symmetric confusion pairs (matrix[i][j] + matrix[j][i]) ---
pairs = []
for i in range(len(labels)):
    for j in range(i + 1, len(labels)):
        cnt = M[i][j] + M[j][i]
        if cnt > 0:
            pairs.append({
                "pair": [labels[i], labels[j]],
                "count": cnt,
                "a1_%s_a2_%s" % (labels[i], labels[j]): M[i][j],
                "a1_%s_a2_%s" % (labels[j], labels[i]): M[j][i],
            })
pairs_sorted = sorted(pairs, key=lambda d: -d["count"])

# --- example disagreement texts per top pair (from disagreements csv) ---
examples = {}
if os.path.exists(DISAG):
    rows = list(csv.DictReader(open(DISAG, encoding="utf-8")))
    for p in pairs_sorted[:6]:
        a, b = p["pair"]
        key = "%s | %s" % (a, b)
        hits = [r for r in rows
                if {r.get("annotator1"), r.get("annotator2")} == {a, b}]
        examples[key] = [
            {"lang": r.get("lang_bucket"), "annotator1": r.get("annotator1"),
             "annotator2": r.get("annotator2"), "text": (r.get("text") or "")[:160]}
            for r in hits[:3]
        ]

result = {
    "official_kappa_topic": official_kappa,
    "raw_agreement": round(sum(M[i][i] for i in range(len(labels))) / n, 4),
    "n": n,
    "per_class_agreement_worst_first": per_class_sorted,
    "top_confusion_pairs": pairs_sorted,
    "per_language_kappa": rep["summary"]["official_kappa_topic_per_language"],
    "examples_for_top_pairs": examples,
    "note": "Matrix rows=annotator1 (YANG), cols=annotator2 (independent). Use this to target codebook v2.",
}
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

# --- readable markdown ---
md = []
md.append("# A0 - IAA Confusion Diagnosis\n")
md.append("Official two-round topic kappa = **%.4f** (raw agreement %.0f%%, n=%d).\n"
          % (official_kappa, result["raw_agreement"] * 100, n))
md.append("Matrix orientation: rows = annotator 1 (YANG), columns = annotator 2 (independent).\n")

md.append("\n## Worst-agreed classes (these drag kappa down)\n")
md.append("| label | annotator1 n | agreed | agreement rate |\n|---|---:|---:|---:|\n")
for d in per_class_sorted:
    rate = "%.0f%%" % (d["agreement_rate_given_annotator1"] * 100) if d["agreement_rate_given_annotator1"] is not None else "-"
    md.append("| %s | %d | %d | %s |\n" % (d["label"], d["annotator1_count"], d["agreed"], rate))

md.append("\n## Top confusion pairs (codebook v2 must disambiguate these)\n")
md.append("| pair | total disagreements |\n|---|---:|\n")
for p in pairs_sorted[:8]:
    md.append("| %s vs %s | %d |\n" % (p["pair"][0], p["pair"][1], p["count"]))

md.append("\n## Per-language kappa\n")
md.append("| language | n | kappa |\n|---|---:|---:|\n")
for lang, v in result["per_language_kappa"].items():
    md.append("| %s | %d | %.4f |\n" % (lang, v["n"], v["kappa"]))

md.append("\n## Example disagreements for top pairs (for codebook decision rules)\n")
for key, exs in examples.items():
    md.append("\n**%s**\n\n" % key)
    for e in exs:
        md.append("- [%s] a1=%s, a2=%s :: %s\n" % (e["lang"], e["annotator1"], e["annotator2"], e["text"]))

md.append("\n## Action for codebook v2 (Lever A1)\n")
worst = [d["label"] for d in per_class_sorted[:2]]
toppair = pairs_sorted[0]["pair"]
md.append("1. Rewrite definitions + add decision rules for the two worst classes: **%s**.\n" % ", ".join(worst))
md.append("2. Add explicit boundary examples for the top confusion pair: **%s vs %s**.\n" % (toppair[0], toppair[1]))
md.append("3. Tighten the **other** catch-all (it absorbs disagreements). State exactly what does NOT belong in any specific class.\n")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("".join(md))

print("=== A0 done ===")
print("official kappa:", official_kappa, "| raw agreement:", result["raw_agreement"], "| n:", n)
print("\nWorst classes (agreement rate):")
for d in per_class_sorted[:3]:
    print("  %-18s %.0f%% (n=%d)" % (d["label"], (d["agreement_rate_given_annotator1"] or 0) * 100, d["annotator1_count"]))
print("\nTop confusion pairs:")
for p in pairs_sorted[:6]:
    print("  %-22s %d" % (p["pair"][0] + " vs " + p["pair"][1], p["count"]))
print("\nWrote:", OUT_JSON)
print("Wrote:", OUT_MD)
