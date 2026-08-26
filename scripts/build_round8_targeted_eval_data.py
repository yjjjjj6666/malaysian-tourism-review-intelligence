"""Build Round 8 targeted adjudicated evaluation data.

Round 8 labels come from originally held-out test and natural audit rows.
They must not be added back to train for the same evaluation.

This script keeps train and validation unchanged, then updates only test and
natural_audit labels for rows covered by Round 8 final gold.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
ML_COLUMNS = [f"ml_{label}" for label in LABELS]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=ROOT / "data" / "complaint_multilabel_round7_targeted_eval",
    )
    parser.add_argument(
        "--round8-gold",
        type=Path,
        default=ROOT / "data" / "p2_round8_targeted_repair" / "round8_final_gold_250.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "complaint_multilabel_round8_targeted_eval",
    )
    return parser.parse_args()


def parse_label_set(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    labels = []
    for part in str(value).replace(",", ";").split(";"):
        label = part.strip()
        if label in LABELS and label not in labels:
            labels.append(label)
    return labels


def label_string(labels: list[str]) -> str:
    label_set = set(labels)
    return ";".join(label for label in LABELS if label in label_set)


def load_round8(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "split",
        "row_num",
        "round8_final_multi_label_set",
        "round8_final_primary_label",
        "resolution_method",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Round 8 gold missing columns: {sorted(missing)}")
    df["row_num"] = df["row_num"].astype(int)
    return df


def copy_split(source_dir: Path, out_dir: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(source_dir / f"{split}.csv")
    df.to_csv(out_dir / f"{split}.csv", index=False, encoding="utf-8-sig")
    return df


def update_eval_split(split_df: pd.DataFrame, split: str, round8: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    df = split_df.copy()
    updates = round8[round8["split"].astype(str).eq(split)].copy()
    update_map = {int(row.row_num): row for row in updates.itertuples(index=False)}

    changed = 0
    applied = 0
    missing_or_empty = []
    if "round8_targeted_adjudicated" not in df.columns:
        df["round8_targeted_adjudicated"] = False
    if "previous_round7_multi_label_set" not in df.columns:
        df["previous_round7_multi_label_set"] = ""
    if "round8_resolution_method" not in df.columns:
        df["round8_resolution_method"] = ""
    if "round8_adjudication_notes" not in df.columns:
        df["round8_adjudication_notes"] = ""

    for idx, row in df.iterrows():
        row_num = int(row["row_num"])
        if row_num not in update_map:
            df.at[idx, "round8_targeted_adjudicated"] = False
            continue
        rec = update_map[row_num]
        labels = parse_label_set(rec.round8_final_multi_label_set)
        if not labels:
            missing_or_empty.append(row_num)
            df.at[idx, "round8_targeted_adjudicated"] = False
            continue

        old_label_set = str(row.get("multi_label_set", ""))
        new_label_set = label_string(labels)
        primary = rec.round8_final_primary_label if rec.round8_final_primary_label in LABELS else labels[0]
        df.at[idx, "previous_round7_multi_label_set"] = old_label_set
        df.at[idx, "multi_label_set"] = new_label_set
        df.at[idx, "primary_label"] = primary
        df.at[idx, "verified_complaint_topic"] = primary
        df.at[idx, "secondary_topic_optional"] = labels[1] if len(labels) > 1 else "no_secondary"
        df.at[idx, "label_count"] = len(labels)
        df.at[idx, "has_secondary_label"] = bool(len(labels) > 1)
        df.at[idx, "round8_targeted_adjudicated"] = True
        df.at[idx, "round8_resolution_method"] = rec.resolution_method
        df.at[idx, "round8_adjudication_notes"] = getattr(rec, "adjudication_notes", "")
        for label in LABELS:
            df.at[idx, f"ml_{label}"] = int(label in labels)
        applied += 1
        if new_label_set != old_label_set:
            changed += 1

    df["round8_targeted_adjudicated"] = (
        df["round8_targeted_adjudicated"].fillna(False).infer_objects(copy=False).astype(bool)
    )
    for col in ML_COLUMNS:
        df[col] = df[col].astype(int)

    summary = {
        "split": split,
        "rows": int(len(df)),
        "round8_rows_available": int(len(updates)),
        "round8_rows_applied": int(applied),
        "round8_rows_changed": int(changed),
        "round8_missing_or_empty": missing_or_empty,
        "mean_label_count": float(df[ML_COLUMNS].sum(axis=1).mean()),
        "label_positive_counts": {label: int(df[f"ml_{label}"].sum()) for label in LABELS},
        "language_distribution": df["lang_group_final"].value_counts(dropna=False).to_dict()
        if "lang_group_final" in df.columns
        else {},
        "domain_distribution": df["domain"].value_counts(dropna=False).to_dict() if "domain" in df.columns else {},
        "resolution_methods": updates["resolution_method"].value_counts(dropna=False).to_dict()
        if "resolution_method" in updates.columns
        else {},
    }
    return df, summary


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    round8 = load_round8(args.round8_gold)

    summary: dict[str, object] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dir": str(args.source_dir),
        "round8_gold": str(args.round8_gold),
        "out_dir": str(args.out_dir),
        "leakage_policy": "Train and validation are unchanged. Round 8 labels update only held-out test and natural_audit rows.",
    }

    for split in ["train", "val"]:
        df = copy_split(args.source_dir, args.out_dir, split)
        summary[split] = {
            "rows": int(len(df)),
            "mean_label_count": float(df[ML_COLUMNS].sum(axis=1).mean()),
            "language_distribution": df["lang_group_final"].value_counts(dropna=False).to_dict(),
            "domain_distribution": df["domain"].value_counts(dropna=False).to_dict(),
        }

    for split in ["test", "natural_audit"]:
        source_df = pd.read_csv(args.source_dir / f"{split}.csv")
        updated, split_summary = update_eval_split(source_df, split, round8)
        updated.to_csv(args.out_dir / f"{split}.csv", index=False, encoding="utf-8-sig")
        summary[split] = split_summary

    summary["round8_final_counts"] = {
        "total": int(len(round8)),
        "by_split": round8["split"].value_counts(dropna=False).to_dict(),
        "resolution_methods": round8["resolution_method"].value_counts(dropna=False).to_dict(),
        "multi_label_rows": int(round8["round8_final_is_multi_label"].eq("yes").sum())
        if "round8_final_is_multi_label" in round8.columns
        else None,
        "single_label_rows": int(round8["round8_final_is_multi_label"].eq("no").sum())
        if "round8_final_is_multi_label" in round8.columns
        else None,
    }
    (args.out_dir / "round8_targeted_eval_data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
