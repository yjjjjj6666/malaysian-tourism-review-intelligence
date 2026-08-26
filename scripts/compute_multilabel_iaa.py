# -*- coding: utf-8 -*-
"""
Multi-label inter-annotator agreement for the A2 pilot (per Codex audit).

Computes, from >=2 filled blind annotator files:
  - Krippendorff's alpha with MASI set distance (the headline multi-label IAA)
  - per-label binary Fleiss kappa + percent agreement (7 topics)
  - is_complaint Fleiss kappa + percent agreement
  - label-cardinality agreement (do annotators assign the same number of labels?)
  - top disagreement label-pairs (which boundaries still hurt)

Usage:
  python scripts/compute_multilabel_iaa.py \
      data/iaa_pilot_2026/iaa_pilot_blind_annotator1.csv \
      data/iaa_pilot_2026/iaa_pilot_blind_annotator2.csv \
      data/iaa_pilot_2026/iaa_pilot_blind_annotator3.csv

Outputs: data/iaa_pilot_2026/iaa_pilot_results.json + _REPORT.md
"""
import sys, io, os, csv, json, itertools, random
from collections import Counter, defaultdict
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
csv.field_size_limit(50_000_000)

LABELS = ["food", "service", "facility_condition", "cleanliness", "value", "location_access", "other"]
ML = ["ml_" + l for l in LABELS]

def truthy(v):
    return str(v).strip().lower() in ("1", "1.0", "yes", "y", "true", "x")

TRUE_VALUES = {"1", "1.0", "yes", "y", "true", "x"}
FALSE_VALUES = {"", "0", "0.0", "no", "n", "false"}

def validate_binary(v, field, file_name, pilot_id, allow_blank=True):
    value = str(v).strip().lower()
    allowed = TRUE_VALUES | FALSE_VALUES
    if value not in allowed or (not allow_blank and value == ""):
        raise ValueError(
            f"{file_name}: {pilot_id}: invalid or missing {field}={v!r}. "
            "Use yes/no for is_complaint and 1/0 (or blank for absent) for ml_* fields."
        )

def label_set(row):
    return frozenset(l for l, c in zip(LABELS, ML) if truthy(row.get(c, "")))

def is_complaint(row):
    v = str(row.get("is_complaint", "")).strip().lower()
    if v in ("yes", "y", "1", "true"): return 1
    if v in ("no", "n", "0", "false"): return 0
    return None  # unfilled

def masi_distance(a, b):
    if a == b:
        return 0.0
    inter = len(a & b); union = len(a | b)
    if union == 0:
        return 0.0
    if inter == 0:
        return 1.0  # disjoint
    J = inter / union
    if a <= b or b <= a:
        m = 2 / 3                      # monotonic (subset)
    else:
        m = 1 / 3                      # intersecting
    return 1.0 - J * m

def krippendorff_alpha(units, dist):
    """units: list of lists (one inner list = annotations for a unit). Pairwise formulation."""
    # observed
    num_o = 0.0; den_o = 0
    for u in units:
        m = len(u)
        if m < 2: continue
        for i, j in itertools.combinations(range(m), 2):
            num_o += dist(u[i], u[j]); den_o += 1
    if den_o == 0: return None
    D_o = num_o / den_o
    # Expected disagreement from the pooled annotation distribution. Aggregate
    # identical set values first; with seven labels there are at most 128 values.
    # This is mathematically equivalent to enumerating every annotation pair and
    # keeps the bootstrap practical for 400 x 3 annotations.
    allv = [v for u in units for v in u]
    counts = Counter(allv)
    values = list(counts)
    num_e = 0.0
    for i, a in enumerate(values):
        for b in values[i + 1:]:
            num_e += counts[a] * counts[b] * dist(a, b)
    den_e = len(allv) * (len(allv) - 1) // 2
    if den_e == 0 or num_e == 0: return None
    D_e = num_e / den_e
    return 1.0 - D_o / D_e

def fleiss_kappa_binary(unit_pos_counts, n_raters):
    """unit_pos_counts: list of #raters who marked 1 for this item. Binary Fleiss."""
    N = len(unit_pos_counts)
    if N == 0: return None
    n = n_raters
    # P_i per item
    P = []
    for k in unit_pos_counts:
        if n < 2: return None
        agree = k * (k - 1) + (n - k) * (n - k - 1)
        P.append(agree / (n * (n - 1)))
    Pbar = sum(P) / N
    p1 = sum(unit_pos_counts) / (N * n)          # proportion of 1s
    Pe = p1 * p1 + (1 - p1) * (1 - p1)
    if 1 - Pe == 0: return None
    return (Pbar - Pe) / (1 - Pe)

def bootstrap_alpha_ci(units, n_bootstrap=1000, seed=20260624):
    if not units:
        return None
    rng = random.Random(seed)
    values = []
    for _ in range(n_bootstrap):
        sample = [units[rng.randrange(len(units))] for _ in range(len(units))]
        value = krippendorff_alpha(sample, masi_distance)
        if value is not None:
            values.append(value)
    if not values:
        return None
    values.sort()
    low = values[int(0.025 * (len(values) - 1))]
    high = values[int(0.975 * (len(values) - 1))]
    return {"n_bootstrap": len(values), "seed": seed, "ci_low": round(low, 4), "ci_high": round(high, 4)}

def nltk_alpha_crosscheck(units):
    """Cross-validate the from-scratch MASI alpha against nltk's published AnnotationTask
    (Krippendorff alpha with nltk's own masi_distance). Empty label sets are represented
    with a sentinel so nltk does not divide by zero on no-label rows."""
    try:
        from nltk.metrics.agreement import AnnotationTask
        from nltk.metrics.distance import masi_distance as nltk_masi
    except Exception as e:
        return {"available": False, "note": f"nltk not installed: {e}"}
    NONE = "__none__"
    data = []
    for item_idx, sets in enumerate(units):
        for coder_idx, s in enumerate(sets):
            label = frozenset(s) if s else frozenset({NONE})
            data.append((str(coder_idx), str(item_idx), label))
    try:
        task = AnnotationTask(data=data, distance=nltk_masi)
        return {"available": True, "alpha": round(float(task.alpha()), 4)}
    except Exception as e:
        return {"available": False, "note": f"nltk alpha failed: {e}"}


def main():
    files = sys.argv[1:]
    if len(files) < 2:
        print("provide >=2 filled annotator CSVs"); return
    anns = []
    for f in files:
        raw_rows = list(csv.DictReader(open(f, encoding="utf-8-sig", errors="strict")))
        row_ids = [r.get("pilot_id", "") for r in raw_rows]
        if not row_ids or any(not pid for pid in row_ids):
            raise ValueError(f"{f}: missing pilot_id")
        if len(row_ids) != len(set(row_ids)):
            raise ValueError(f"{f}: duplicate pilot_id values")
        rows = {r["pilot_id"]: r for r in raw_rows}
        anns.append(rows)
    id_sets = [set(a) for a in anns]
    if any(s != id_sets[0] for s in id_sets[1:]):
        raise ValueError("Annotator files do not contain exactly the same pilot_id set")
    ids = sorted(id_sets[0])
    n = len(anns)
    print(f"{n} annotators, {len(ids)} shared items")

    # Fail on incomplete or logically inconsistent rows instead of silently dropping them.
    units, comp_units, card = [], [], []
    perlabel_pos = {l: [] for l in LABELS}
    comp_pos = []
    filled_ids = []
    for pid in ids:
        for file_name, ann in zip(files, anns):
            row = ann[pid]
            validate_binary(row.get("is_complaint", ""), "is_complaint", file_name, pid, allow_blank=False)
            for field in ML:
                validate_binary(row.get(field, ""), field, file_name, pid, allow_blank=True)
        sets = [label_set(a[pid]) for a in anns]
        comps = [is_complaint(a[pid]) for a in anns]
        for file_name, c, s in zip(files, comps, sets):
            if c == 0 and s:
                raise ValueError(f"{file_name}: {pid}: is_complaint=no but topic labels are present")
            if c == 1 and not s:
                raise ValueError(f"{file_name}: {pid}: is_complaint=yes but no topic label is present")
        filled_ids.append(pid)
        units.append(sets)
        card.append([len(s) for s in sets])
        for l in LABELS:
            perlabel_pos[l].append(sum(1 for s in sets if l in s))
        comp_pos.append(sum(comps))

    alpha = krippendorff_alpha(units, masi_distance)
    alpha_ci = bootstrap_alpha_ci(units)
    nltk_check = nltk_alpha_crosscheck(units)
    if nltk_check.get("available") and alpha is not None:
        nltk_check["matches_from_scratch"] = abs(nltk_check["alpha"] - round(alpha, 4)) <= 0.01

    perlabel = {}
    for l in LABELS:
        pc = perlabel_pos[l]
        # percent agreement = fraction of items where all raters agree (all 0 or all n)
        pa = sum(1 for k in pc if k == 0 or k == n) / len(pc) if pc else None
        kappa = fleiss_kappa_binary(pc, n) if pc else None
        perlabel[l] = {"fleiss_kappa": round(kappa, 4) if kappa is not None else None,
                       "percent_agreement": round(pa, 4) if pa is not None else None,
                       "positive_rate": round(sum(pc) / (len(pc) * n), 4) if pc else None}

    comp_kappa = fleiss_kappa_binary(comp_pos, n) if comp_pos else None
    comp_pa = (sum(1 for k in comp_pos if k == 0 or k == n) / len(comp_pos)) if comp_pos else None

    # label cardinality agreement
    exact_card = sum(1 for c in card if len(set(c)) == 1) / len(card) if card else None
    mean_card = [round(sum(c[i] for c in card) / len(card), 2) for i in range(n)] if card else []

    # disagreement label pairs: when annotators differ, which labels swap
    disag = Counter()
    for sets in units:
        alll = set().union(*sets)
        for l in alll:
            present = sum(1 for s in sets if l in s)
            if present not in (0, n):           # disagreement on this label
                disag[l] += 1

    result = {
        "n_annotators": n, "n_items_scored": len(filled_ids),
        "krippendorff_alpha_masi": round(alpha, 4) if alpha is not None else None,
        "krippendorff_alpha_masi_bootstrap_95ci": alpha_ci,
        "krippendorff_alpha_masi_nltk_crosscheck": nltk_check,
        "target": ">= 0.60 (aim 0.67+)",
        "is_complaint": {"fleiss_kappa": round(comp_kappa, 4) if comp_kappa is not None else None,
                         "percent_agreement": round(comp_pa, 4) if comp_pa is not None else None,
                         "n_items": len(comp_pos)},
        "per_label": perlabel,
        "label_cardinality": {"exact_agreement_rate": round(exact_card, 4) if exact_card is not None else None,
                              "mean_labels_per_annotator": mean_card},
        "label_disagreement_counts": dict(disag.most_common()),
    }
    out_dir = os.path.dirname(files[0])
    with open(os.path.join(out_dir, "iaa_pilot_results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    md = ["# Multi-label IAA pilot results\n",
          f"- Annotators: {n} | items scored: {len(filled_ids)}\n",
          f"- **Krippendorff alpha (MASI): {result['krippendorff_alpha_masi']}**  (target >= 0.60, aim 0.67+)\n",
          f"- Bootstrap 95% CI: {alpha_ci['ci_low'] if alpha_ci else None} to {alpha_ci['ci_high'] if alpha_ci else None}\n",
          f"- nltk cross-check alpha: {nltk_check.get('alpha') if nltk_check.get('available') else nltk_check.get('note')}"
          f"{' (matches)' if nltk_check.get('matches_from_scratch') else ''}\n",
          f"- is_complaint Fleiss kappa: {result['is_complaint']['fleiss_kappa']} (n={result['is_complaint']['n_items']})\n",
          f"- Label-cardinality exact agreement: {result['label_cardinality']['exact_agreement_rate']}\n",
          "\n## Per-label agreement\n| label | Fleiss kappa | % agreement | positive rate |\n|---|---:|---:|---:|\n"]
    for l in LABELS:
        d = perlabel[l]
        md.append(f"| {l} | {d['fleiss_kappa']} | {d['percent_agreement']} | {d['positive_rate']} |\n")
    md.append("\n## Labels still causing disagreement (revise codebook here)\n")
    for l, c in disag.most_common():
        md.append(f"- {l}: {c} items\n")
    with open(os.path.join(out_dir, "iaa_pilot_RESULTS_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("".join(md))

    print(f"\nKrippendorff alpha (MASI) = {result['krippendorff_alpha_masi']}  (target >=0.60)")
    if nltk_check.get("available"):
        print(f"nltk cross-check alpha    = {nltk_check['alpha']}  ({'matches' if nltk_check.get('matches_from_scratch') else 'DIFFERS - check'})")
    else:
        print(f"nltk cross-check          = unavailable ({nltk_check.get('note')})")
    print("is_complaint kappa =", result["is_complaint"]["fleiss_kappa"])
    print("weakest labels:", [l for l, _ in disag.most_common(3)])
    print("wrote iaa_pilot_results.json + iaa_pilot_RESULTS_REPORT.md")

if __name__ == "__main__":
    main()
