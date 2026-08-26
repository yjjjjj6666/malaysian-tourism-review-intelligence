"""
Build a blind second-annotator pack for complaint-topic inter-annotator agreement.

Default source uses the current official Round-4 all-gold file, but the script
also supports earlier rounds through --source.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "data" / "complaint_gold_round4" / "complaint_gold_all_round4.csv"
OUT_ROOT = ROOT / "results" / "annotation_quality"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260424)
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def proportional_stratified_sample(df: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    df = df.copy()
    df["stratum"] = df["verified_lang"].astype(str) + "||" + df["verified_sentiment"].astype(str)
    total = len(df)
    if sample_size >= total:
        return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    counts = df["stratum"].value_counts().to_dict()
    allocated: dict[str, int] = {}
    remainders: list[tuple[str, float]] = []
    for stratum, count in counts.items():
        raw = (count / total) * sample_size
        base = int(raw)
        allocated[stratum] = max(1, base)
        remainders.append((stratum, raw - base))

    current_total = sum(allocated.values())
    if current_total > sample_size:
        for stratum, _ in sorted(remainders, key=lambda x: x[1]):
            if current_total <= sample_size:
                break
            if allocated[stratum] > 1:
                allocated[stratum] -= 1
                current_total -= 1
    elif current_total < sample_size:
        for stratum, _ in sorted(remainders, key=lambda x: x[1], reverse=True):
            if current_total >= sample_size:
                break
            allocated[stratum] += 1
            current_total += 1

    parts: list[pd.DataFrame] = []
    for idx, (stratum, n_take) in enumerate(sorted(allocated.items())):
        subset = df[df["stratum"] == stratum]
        take = min(n_take, len(subset))
        parts.append(subset.sample(n=take, random_state=seed + idx))
    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) > sample_size:
        sampled = sampled.sample(n=sample_size, random_state=seed)
    elif len(sampled) < sample_size:
        remaining = df[~df["row_num"].isin(sampled["row_num"])]
        needed = sample_size - len(sampled)
        sampled = pd.concat([sampled, remaining.sample(n=needed, random_state=seed + 999)], ignore_index=True)
    return sampled.reset_index(drop=True)


def main() -> int:
    args = parse_args()
    source = args.source
    df = pd.read_csv(source)
    if args.out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = OUT_ROOT / f"iaa_pack_{stamp}"
    else:
        out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sampled = proportional_stratified_sample(df, args.sample_size, args.seed)
    sampled = sampled.reset_index(drop=True)
    sampled["sample_id"] = [f"IAA-{i:03d}" for i in range(1, len(sampled) + 1)]

    blind = sampled[
        [
            "sample_id",
            "review_id",
            "text",
            "rating",
            "source",
            "domain",
            "city",
            "verified_lang",
            "verified_sentiment",
            "verified_complaint_topic",
        ]
    ].copy()
    answer_key = blind.copy()
    blind = blind.drop(columns=["verified_lang", "verified_sentiment", "verified_complaint_topic"])
    blind["annotator2_verified_lang"] = ""
    blind["annotator2_verified_sentiment"] = ""
    blind["annotator2_verified_complaint_topic"] = ""
    blind["annotator2_notes"] = ""

    blind.to_csv(out_dir / "iaa_second_annotator_blind_pack.csv", index=False, encoding="utf-8-sig")
    answer_key.to_csv(out_dir / "iaa_answer_key.csv", index=False, encoding="utf-8-sig")

    try:
        source_display = str(source.relative_to(ROOT))
    except ValueError:
        source_display = str(source)

    readme = "\n".join(
        [
            "# IAA Second-Annotator Pack",
            "",
            f"Source: `{source_display}`",
            f"Sample size: `{len(blind)}`",
            "",
            "Instructions for the second annotator:",
            "1. Fill `annotator2_verified_lang` using the same language buckets as the thesis gold.",
            "2. Fill `annotator2_verified_sentiment` with `pos / neu / neg / irrelevant`.",
            "3. Only fill `annotator2_verified_complaint_topic` when the sentiment is `neg`.",
            "4. Do not look at the answer key.",
            "",
            "After annotation, run:",
            "`python scripts/score_annotation_iaa.py --gold iaa_answer_key.csv --annotator iaa_second_annotator_blind_pack.csv`",
        ]
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    manifest = {
        "source": source_display,
        "sample_size": int(len(blind)),
        "seed": args.seed,
        "strata_counts": sampled["stratum"].value_counts().to_dict(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Created IAA pack at", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
