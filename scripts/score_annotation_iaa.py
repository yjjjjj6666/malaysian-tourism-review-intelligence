"""
Score second-annotator agreement for complaint-topic annotation quality.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--annotator", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def safe_kappa(a: pd.Series, b: pd.Series) -> float | None:
    mask = a.notna() & b.notna() & a.astype(str).ne("") & b.astype(str).ne("")
    if mask.sum() == 0:
        return None
    return float(cohen_kappa_score(a[mask].astype(str), b[mask].astype(str)))


def main() -> int:
    args = parse_args()
    gold = pd.read_csv(args.gold)
    anno = pd.read_csv(args.annotator)
    merged = gold.merge(anno, on=["sample_id", "review_id", "text", "rating", "source", "domain", "city"], how="inner")

    if args.out_dir is None:
        out_dir = args.annotator.parent
    else:
        out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    lang_kappa = safe_kappa(merged["verified_lang"], merged["annotator2_verified_lang"])
    sent_kappa = safe_kappa(merged["verified_sentiment"], merged["annotator2_verified_sentiment"])

    topic_mask = merged["verified_sentiment"].astype(str).eq("neg") & merged["annotator2_verified_sentiment"].astype(str).eq("neg")
    topic_kappa = safe_kappa(
        merged.loc[topic_mask, "verified_complaint_topic"],
        merged.loc[topic_mask, "annotator2_verified_complaint_topic"],
    )

    summary = {
        "n_total": int(len(merged)),
        "n_topic_eval": int(topic_mask.sum()),
        "kappa_verified_lang": lang_kappa,
        "kappa_verified_sentiment": sent_kappa,
        "kappa_verified_complaint_topic": topic_kappa,
    }
    (out_dir / "iaa_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = "\n".join(
        [
            "# Annotation Quality (IAA)",
            "",
            f"- Rows scored: `{summary['n_total']}`",
            f"- Topic rows scored (neg/neg overlap): `{summary['n_topic_eval']}`",
            f"- Cohen's κ (verified_lang): `{lang_kappa}`",
            f"- Cohen's κ (verified_sentiment): `{sent_kappa}`",
            f"- Cohen's κ (verified_complaint_topic): `{topic_kappa}`",
            "",
            "Interpretation rule:",
            "- If any κ < 0.70, report it in the paper and discuss the disagreement source.",
        ]
    )
    (out_dir / "iaa_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
