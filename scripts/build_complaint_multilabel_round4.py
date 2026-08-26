"""Build a Round-4 complaint multi-label pilot dataset.

This script does not replace the frozen single-label benchmark. It creates a
separate pilot dataset by combining:

- verified_complaint_topic as the primary label
- secondary_topic_optional as an optional second label

The output is intended for P2 / WQF7007 exploration of multi-label complaint
topic identification.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "complaint_gold_round4"
OUT_DIR = ROOT / "data" / "complaint_multilabel_round4"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
LABEL_SET = set(LABELS)
LANG_BUCKETS = {"en", "zh", "ms_related"}

SPLITS = {
    "train": "complaint_gold_neg_only_train.csv",
    "val": "complaint_gold_neg_only_val.csv",
    "test": "complaint_gold_neg_only_test.csv",
    "natural_audit": "complaint_gold_natural_audit_neg_only.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_secondary(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null", "-", "n/a"}:
        return []
    raw_parts = re.split(r"[;,|/]+", text)
    labels: list[str] = []
    for part in raw_parts:
        label = part.strip().replace(" ", "_")
        if label in LABEL_SET and label not in labels:
            labels.append(label)
    return labels


def build_split(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str)
    df["primary_label"] = df["verified_complaint_topic"].astype(str).str.strip().str.lower()
    df = df[df["primary_label"].isin(LABEL_SET)].copy()
    if "lang_group_final" in df.columns:
        df["lang_group_final"] = df["lang_group_final"].astype(str)
        df = df[df["lang_group_final"].isin(LANG_BUCKETS)].copy()

    rows: list[list[str]] = []
    for _, row in df.iterrows():
        labels = [row["primary_label"]]
        for secondary in parse_secondary(row.get("secondary_topic_optional")):
            if secondary not in labels:
                labels.append(secondary)
        rows.append(labels)

    df["multi_label_set"] = [";".join(labels) for labels in rows]
    df["label_count"] = [len(labels) for labels in rows]
    df["has_secondary_label"] = df["label_count"] > 1

    for label in LABELS:
        df[f"ml_{label}"] = [int(label in labels) for labels in rows]

    summary = {
        "n_rows": int(len(df)),
        "n_with_secondary_label": int(df["has_secondary_label"].sum()),
        "secondary_rate": float(df["has_secondary_label"].mean()) if len(df) else 0.0,
        "label_cardinality_mean": float(df["label_count"].mean()) if len(df) else 0.0,
        "label_cardinality_distribution": {
            str(k): int(v) for k, v in df["label_count"].value_counts().sort_index().items()
        },
        "positive_counts": {label: int(df[f"ml_{label}"].sum()) for label in LABELS},
    }
    return df, summary


def main() -> int:
    args = parse_args()
    if not args.data_dir.exists():
        raise FileNotFoundError(args.data_dir)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        "source_dir": str(args.data_dir),
        "out_dir": str(args.out_dir),
        "labels": LABELS,
        "splits": {},
        "note": (
            "Pilot multi-label dataset built from verified_complaint_topic plus "
            "secondary_topic_optional. It does not replace the frozen single-label benchmark."
        ),
    }

    for split, filename in SPLITS.items():
        source = args.data_dir / filename
        if not source.exists():
            raise FileNotFoundError(source)
        split_df, split_summary = build_split(source)
        summary["splits"][split] = split_summary
        out_path = args.out_dir / f"{split}.csv"
        if not args.dry_run:
            split_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(
            f"{split}: n={split_summary['n_rows']} secondary="
            f"{split_summary['n_with_secondary_label']} "
            f"rate={split_summary['secondary_rate']:.3f}"
        )

    summary_path = args.out_dir / "multilabel_summary.json"
    if not args.dry_run:
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote {summary_path}")
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
