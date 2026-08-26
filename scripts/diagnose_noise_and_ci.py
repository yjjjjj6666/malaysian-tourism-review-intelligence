"""
P2 + P3 diagnostics.

P2: How well does rating→sentiment (the weak training label) match the
    human-verified sentiment? This is the noise ceiling of the current pipeline.

P3: Analytic standard errors on the reported F1 numbers, per language bucket.
    (Proper bootstrap would need saved predictions; we don't have them. The
    analytic SE is an approximation but good enough to decide whether the
    zh F1 = 0.67 is meaningful or noise.)
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, f1_score

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "data" / "final"


def rating_to_sent(r) -> str | None:
    try:
        x = float(r)
    except (TypeError, ValueError):
        return None
    if x >= 4.0:
        return "pos"
    if x <= 2.0:
        return "neg"
    if 2.5 <= x <= 3.5:
        return "neu"
    return None


def main():
    val = pd.read_csv(FINAL / "tier1_eval_val.csv", encoding="utf-8-sig")
    tst = pd.read_csv(FINAL / "tier1_eval_test.csv", encoding="utf-8-sig")
    ev = pd.concat([val, tst], ignore_index=True)

    # P2 — rating vs verified sentiment
    print("=" * 70)
    print("P2  Weak-label noise ceiling (rating→sentiment vs human verified)")
    print("=" * 70)

    ev["rating_sent"] = ev["rating"].apply(rating_to_sent)
    matched = ev[ev["rating_sent"].notna()].copy()
    print(f"\neval rows with usable rating: {len(matched)}/{len(ev)}")

    agree = (matched["rating_sent"] == matched["verified_sentiment"]).mean()
    print(f"\nOverall agreement (rating→sent == verified_sent): {agree:.3f}")
    print("   → This is the hard upper bound for any model trained ONLY on rating labels.")

    print("\nConfusion (rows: rating-derived, cols: human-verified):")
    print(pd.crosstab(matched["rating_sent"], matched["verified_sentiment"],
                      margins=True, margins_name="All").to_string())

    print("\nAgreement per language bucket:")
    for lang in ["en", "ms", "mixed", "zh", "other"]:
        sub = matched[matched["verified_lang"] == lang]
        if len(sub) < 3:
            print(f"  {lang:<6}  N={len(sub):>3}  (too small)")
            continue
        a = (sub["rating_sent"] == sub["verified_sentiment"]).mean()
        print(f"  {lang:<6}  N={len(sub):>3}  agreement={a:.3f}")

    print("\nAgreement per theme:")
    for theme in matched["verified_theme"].value_counts().index:
        sub = matched[matched["verified_theme"] == theme]
        if len(sub) < 3:
            continue
        a = (sub["rating_sent"] == sub["verified_sentiment"]).mean()
        print(f"  {theme:<12}  N={len(sub):>3}  agreement={a:.3f}")

    # Macro-F1 if rating itself were the predictor (a zero-learning baseline)
    macro = f1_score(matched["verified_sentiment"], matched["rating_sent"],
                     average="macro", labels=["neg", "neu", "pos"], zero_division=0)
    print(f"\nIf we used rating directly as predictor, macro-F1 would be: {macro:.3f}")
    print(f"  (Your trained model: test F1 = 0.6164.)")
    if macro > 0.6164:
        print("  → Model is UNDERPERFORMING the rating-as-predictor baseline.")
        print("    This means weak supervision is adding noise, not learning robust features.")
    else:
        print("  → Model beats the rating-baseline. Training is adding signal.")

    # P3 — analytic SEs for reported per-lang F1
    print("\n" + "=" * 70)
    print("P3  Analytic standard error on reported F1 (macro F1)")
    print("=" * 70)
    print("(Rule of thumb: SE ≈ sqrt(F1*(1-F1) / N). Treat as approximate;")
    print(" real bootstrap needs saved predictions.)")

    # Reported numbers from final_report.md (best checkpoint = epoch 1)
    reported = {
        "val_overall":    (0.6088, len(val)),
        "test_overall":   (0.6164, len(tst)),
        "val_en":         (0.6744, (val["verified_lang"] == "en").sum()),
        "val_ms":         (0.5260, (val["verified_lang"] == "ms").sum()),
        "val_mixed":      (0.5396, (val["verified_lang"] == "mixed").sum()),
        "val_zh":         (0.3333, (val["verified_lang"] == "zh").sum()),
        "test_en":        (0.5752, (tst["verified_lang"] == "en").sum()),
        "test_ms":        (0.6307, (tst["verified_lang"] == "ms").sum()),
        "test_mixed":     (0.6437, (tst["verified_lang"] == "mixed").sum()),
        "test_zh":        (0.6667, (tst["verified_lang"] == "zh").sum()),
    }

    print(f"\n{'bucket':<14}{'F1':>8}{'N':>6}{'≈SE':>8}{'≈95% CI':>22}  verdict")
    for name, (f1, n) in reported.items():
        if n == 0:
            continue
        se = math.sqrt(max(f1 * (1 - f1), 1e-6) / n)
        lo, hi = max(0.0, f1 - 1.96 * se), min(1.0, f1 + 1.96 * se)
        verdict = ("noise"      if hi - lo > 0.40
                   else "weak"   if hi - lo > 0.20
                   else "ok"     if hi - lo > 0.10
                   else "tight")
        print(f"{name:<14}{f1:>8.3f}{n:>6}{se:>8.3f}   [{lo:.3f}, {hi:.3f}]   {verdict}")

    print("\nRead this as:")
    print("  - 'noise'  → sample too small; don't report the number at all")
    print("  - 'weak'   → directional only; don't use for claims")
    print("  - 'ok'     → fine for a results table")
    print("  - 'tight'  → safe to include in abstract")


if __name__ == "__main__":
    main()
