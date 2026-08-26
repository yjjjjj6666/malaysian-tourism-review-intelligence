"""
Compute Cohen's kappa for inter-annotator agreement on Round-4 complaint labels.

Workflow this script supports:
  1. Sample 200 rows stratified by (lang_bucket x domain) from the full
     Round-4 verified gold pool, write an IAA worksheet for the second
     annotator. Run mode: `--mode sample`.
  2. After the second annotator returns the worksheet, merge it with your
     own labels and compute Cohen's kappa for both `complaint_topic` (7-class)
     and `sentiment` (3-class neg/neu/pos), plus a confusion matrix and
     a list of disagreement cases. Run mode: `--mode score`.

Sampling:
  - Stratified by lang_bucket x domain to mirror the test distribution.
  - Reproducible via --seed.
  - Excludes rows already in the test split? No: IAA is on the *labelling
    process*, not the test set. We sample from train+val+test combined
    (rare cells included).

Usage:
    # Step 1: produce blank worksheet for second annotator
    python scripts/compute_iaa_cohens_kappa.py --mode sample \
        --n 200 --seed 20260425 \
        --out data/iaa_round4/iaa_worksheet_blank.csv

    # Step 2: after annotator returns iaa_worksheet_filled.csv with columns
    #   `annotator2_complaint_topic` and `annotator2_sentiment`
    python scripts/compute_iaa_cohens_kappa.py --mode score \
        --filled data/iaa_round4/iaa_worksheet_filled.csv \
        --report data/iaa_round4/iaa_report.md

Threshold (pre-registered, journal-grade):
    kappa >= 0.70 -> substantial agreement (acceptable)
    0.60 <= kappa < 0.70 -> moderate (mention as limitation)
    kappa < 0.60 -> recalibrate codebook + relabel disputed cases
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "complaint_gold_round4"

LABELS = [
    "food", "service", "facility_condition", "cleanliness",
    "value", "location_access", "other",
]
SENTIMENTS = ["negative", "neutral", "positive"]
LANG_BUCKETS = ["en", "zh", "ms_related"]


def load_pool() -> pd.DataFrame:
    parts = []
    for fname in (
        "complaint_gold_neg_only_train.csv",
        "complaint_gold_neg_only_val.csv",
        "complaint_gold_neg_only_test.csv",
    ):
        path = DATA_DIR / fname
        if path.exists():
            df = pd.read_csv(path)
            df["_split"] = fname.replace("complaint_gold_neg_only_", "").replace(".csv", "")
            parts.append(df)
    if not parts:
        raise SystemExit(f"No round-4 CSVs found under {DATA_DIR}")
    return pd.concat(parts, ignore_index=True)


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    df = df.copy()
    df["lang_bucket"] = df["lang_group_final"].astype(str)
    df["domain_norm"] = df["domain"].astype(str).str.lower()
    df = df[df["lang_bucket"].isin(LANG_BUCKETS)].reset_index(drop=True)

    # Strata sizes proportional to overall distribution, rounded.
    df["_stratum"] = df["lang_bucket"] + "|" + df["domain_norm"]
    sizes = df["_stratum"].value_counts(normalize=True)
    targets = (sizes * n).round().astype(int)
    # Fix rounding so total = n
    diff = n - int(targets.sum())
    if diff != 0:
        # Add/remove from largest stratum
        biggest = targets.idxmax()
        targets[biggest] += diff

    rng = np.random.default_rng(seed)
    out_parts = []
    for stratum, k in targets.items():
        if k <= 0:
            continue
        sub = df[df["_stratum"] == stratum]
        k = min(k, len(sub))
        idxs = rng.choice(sub.index.values, size=k, replace=False)
        out_parts.append(df.loc[idxs])
    out = pd.concat(out_parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def write_worksheet(sample: pd.DataFrame, out_path: Path) -> None:
    cols = [
        "row_num", "lang_bucket", "domain_norm", "item_name", "city", "text",
        # Hide annotator-1 labels from worksheet to avoid bias.
        # (Stored separately for scoring; not in the worksheet annotator sees.)
    ]
    keep = [c for c in cols if c in sample.columns]
    ws = sample[keep].copy()
    ws["annotator2_complaint_topic"] = ""
    ws["annotator2_sentiment"] = ""
    ws["annotator2_notes"] = ""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ws.to_csv(out_path, index=False, encoding="utf-8-sig")

    # Side-car file with annotator-1 labels keyed by row_num (NOT given to annotator).
    sidecar = sample[[c for c in (
        "row_num", "verified_complaint_topic", "verified_sentiment",
        "lang_bucket", "domain_norm", "text",
    ) if c in sample.columns]].copy()
    sidecar_path = out_path.with_name(out_path.stem + "_annotator1_keys.csv")
    sidecar.to_csv(sidecar_path, index=False, encoding="utf-8-sig")
    print(f"Worksheet (give to annotator 2): {out_path}")
    print(f"Annotator-1 keys (DO NOT share):  {sidecar_path}")


def score_iaa(filled_path: Path, report_path: Path) -> None:
    filled = pd.read_csv(filled_path)
    keys_path = filled_path.with_name(
        filled_path.stem.replace("_filled", "_blank") + "_annotator1_keys.csv"
    )
    if not keys_path.exists():
        # Try alternate location adjacent to blank worksheet
        candidates = list(filled_path.parent.glob("*_annotator1_keys.csv"))
        if not candidates:
            raise SystemExit(f"Cannot locate annotator-1 keys file (looked at {keys_path}).")
        keys_path = candidates[0]
    keys = pd.read_csv(keys_path)

    merged = keys.merge(filled, on="row_num", how="inner", suffixes=("_a1", "_filled"))
    if merged.empty:
        raise SystemExit("Merge on row_num produced zero rows. Check column names.")

    # Drop rows where annotator 2 left blanks
    merged = merged[
        merged["annotator2_complaint_topic"].astype(str).str.strip().ne("")
        & merged["annotator2_sentiment"].astype(str).str.strip().ne("")
    ].reset_index(drop=True)

    y1_topic = merged["verified_complaint_topic"].astype(str).str.strip()
    y2_topic = merged["annotator2_complaint_topic"].astype(str).str.strip()
    y1_sent = merged["verified_sentiment"].astype(str).str.strip()
    y2_sent = merged["annotator2_sentiment"].astype(str).str.strip()

    kappa_topic = float(cohen_kappa_score(y1_topic, y2_topic, labels=LABELS))
    kappa_sent = float(cohen_kappa_score(y1_sent, y2_sent, labels=SENTIMENTS))

    cm_topic = confusion_matrix(y1_topic, y2_topic, labels=LABELS)
    cm_sent = confusion_matrix(y1_sent, y2_sent, labels=SENTIMENTS)

    disagreements = merged[(y1_topic != y2_topic) | (y1_sent != y2_sent)].copy()
    disagreements_path = report_path.with_name(report_path.stem + "_disagreements.csv")
    disagreements.to_csv(disagreements_path, index=False, encoding="utf-8-sig")

    def kappa_grade(k: float) -> str:
        if k >= 0.80:
            return "almost perfect"
        if k >= 0.70:
            return "substantial (journal-acceptable)"
        if k >= 0.60:
            return "moderate (mention as limitation)"
        if k >= 0.40:
            return "fair (RECALIBRATE codebook before publication)"
        return "poor (REJECT — restart codebook)"

    lines = [
        "# IAA Round-4 Cohen's Kappa Report",
        "",
        f"- N rated by both annotators: **{len(merged)}**",
        f"- N disagreements: **{len(disagreements)}** "
        f"(saved to `{disagreements_path.name}`)",
        "",
        "## Cohen's kappa",
        "",
        f"- complaint_topic (7-class): **kappa = {kappa_topic:.4f}** — {kappa_grade(kappa_topic)}",
        f"- sentiment (3-class): **kappa = {kappa_sent:.4f}** — {kappa_grade(kappa_sent)}",
        "",
        "## Confusion matrix — complaint_topic (rows = annotator 1, cols = annotator 2)",
        "",
        "|       | " + " | ".join(LABELS) + " |",
        "|-------| " + " | ".join(["---"] * len(LABELS)) + " |",
    ]
    for label, row in zip(LABELS, cm_topic):
        lines.append("| " + label + " | " + " | ".join(str(int(x)) for x in row) + " |")
    lines.append("")
    lines.append("## Confusion matrix — sentiment")
    lines.append("")
    lines.append("|       | " + " | ".join(SENTIMENTS) + " |")
    lines.append("|-------| " + " | ".join(["---"] * len(SENTIMENTS)) + " |")
    for label, row in zip(SENTIMENTS, cm_sent):
        lines.append("| " + label + " | " + " | ".join(str(int(x)) for x in row) + " |")
    lines.append("")
    lines.append("## Decision")
    lines.append("")
    if kappa_topic >= 0.70 and kappa_sent >= 0.70:
        lines.append("Both kappas meet the substantial threshold. Proceed to journal submission.")
    elif kappa_topic >= 0.60:
        lines.append(
            "Topic kappa is moderate. Acceptable for thesis defense but discuss as a "
            "limitation; for journal submission, adjudicate the disagreement set with "
            "a third annotator on the worst-confused class pairs."
        )
    else:
        lines.append(
            "Topic kappa below 0.60. **Do not publish current labels.** Inspect the "
            f"confusion matrix above (likely off-diagonals: e.g. cleanliness vs "
            f"facility_condition, value vs service). Revise the codebook with explicit "
            "examples, retrain both annotators on a 30-row pilot, then redo IAA."
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    summary = {
        "n": int(len(merged)),
        "n_disagreements": int(len(disagreements)),
        "cohens_kappa": {
            "complaint_topic": kappa_topic,
            "sentiment": kappa_sent,
        },
        "labels_topic": LABELS,
        "labels_sentiment": SENTIMENTS,
    }
    json_path = report_path.with_suffix(".json")
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report:        {report_path}")
    print(f"JSON summary:  {json_path}")
    print(f"Disagreements: {disagreements_path}")
    print(f"\nkappa(complaint_topic) = {kappa_topic:.4f}")
    print(f"kappa(sentiment)        = {kappa_sent:.4f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sample", "score"], required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=20260425)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "iaa_round4" / "iaa_worksheet_blank.csv")
    p.add_argument("--filled", type=Path, default=None)
    p.add_argument("--report", type=Path, default=ROOT / "data" / "iaa_round4" / "iaa_report.md")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "sample":
        pool = load_pool()
        sample = stratified_sample(pool, n=args.n, seed=args.seed)
        write_worksheet(sample, args.out)
    else:
        if args.filled is None:
            raise SystemExit("--filled is required in score mode.")
        score_iaa(args.filled, args.report)


if __name__ == "__main__":
    main()
