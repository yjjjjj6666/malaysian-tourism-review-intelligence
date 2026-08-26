"""Build Round 9 targeted adjudicated evaluation data.

Round 9 is another held-out label repair round. It updates only test and
natural_audit labels. Train and validation stay unchanged to avoid leakage.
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
        default=ROOT / "data" / "complaint_multilabel_round8_targeted_eval",
    )
    parser.add_argument(
        "--round9-gold",
        type=Path,
        default=ROOT / "data" / "p2_round9_targeted_repair" / "round9_final_gold_263.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "complaint_multilabel_round9_targeted_eval",
    )
    return parser.parse_args()


def parse_label_set(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    labels: list[str] = []
    for part in str(value).replace(",", ";").split(";"):
        label = part.strip()
        if label in LABELS and label not in labels:
            labels.append(label)
    return labels


def ordered_label_string(labels: list[str]) -> str:
    label_set = set(labels)
    return ";".join(label for label in LABELS if label in label_set)


def load_round9(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "split",
        "row_num",
        "final_multi_label_set",
        "final_primary_label",
        "resolution_method",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Round 9 gold missing columns: {sorted(missing)}")
    df["row_num"] = df["row_num"].astype(int)
    return df


def copy_split(source_dir: Path, out_dir: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(source_dir / f"{split}.csv")
    df.to_csv(out_dir / f"{split}.csv", index=False, encoding="utf-8-sig")
    return df


def summarize_split(df: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": int(len(df)),
        "mean_label_count": float(df[ML_COLUMNS].sum(axis=1).mean()),
        "label_positive_counts": {label: int(df[f"ml_{label}"].sum()) for label in LABELS},
        "language_distribution": df["lang_group_final"].value_counts(dropna=False).to_dict()
        if "lang_group_final" in df.columns
        else {},
        "domain_distribution": df["domain"].value_counts(dropna=False).to_dict()
        if "domain" in df.columns
        else {},
    }


def update_eval_split(split_df: pd.DataFrame, split: str, round9: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    df = split_df.copy()
    updates = round9[round9["split"].astype(str).eq(split)].copy()
    update_map = {int(row.row_num): row for row in updates.itertuples(index=False)}

    marker_col = "round9_targeted_adjudicated"
    if marker_col not in df.columns:
        df[marker_col] = False
    for col in [
        "previous_round8_multi_label_set",
        "round9_resolution_method",
        "round9_adjudication_notes",
    ]:
        if col not in df.columns:
            df[col] = ""

    applied = 0
    changed = 0
    missing_or_empty: list[int] = []
    for idx, row in df.iterrows():
        row_num = int(row["row_num"])
        if row_num not in update_map:
            df.at[idx, marker_col] = False
            continue
        rec = update_map[row_num]
        labels = parse_label_set(rec.final_multi_label_set)
        if not labels:
            missing_or_empty.append(row_num)
            df.at[idx, marker_col] = False
            continue

        old_label_set = str(row.get("multi_label_set", ""))
        new_label_set = ordered_label_string(labels)
        primary = rec.final_primary_label if rec.final_primary_label in LABELS else labels[0]

        df.at[idx, "previous_round8_multi_label_set"] = old_label_set
        df.at[idx, "multi_label_set"] = new_label_set
        df.at[idx, "primary_label"] = primary
        df.at[idx, "verified_complaint_topic"] = primary
        df.at[idx, "secondary_topic_optional"] = labels[1] if len(labels) > 1 else "no_secondary"
        df.at[idx, "label_count"] = len(labels)
        df.at[idx, "has_secondary_label"] = bool(len(labels) > 1)
        df.at[idx, marker_col] = True
        df.at[idx, "round9_resolution_method"] = rec.resolution_method
        df.at[idx, "round9_adjudication_notes"] = getattr(rec, "adjudication_notes", "")
        for label in LABELS:
            df.at[idx, f"ml_{label}"] = int(label in labels)
        applied += 1
        if new_label_set != old_label_set:
            changed += 1

    df[marker_col] = df[marker_col].fillna(False).infer_objects(copy=False).astype(bool)
    for col in ML_COLUMNS:
        df[col] = df[col].astype(int)

    summary = summarize_split(df)
    summary.update(
        {
            "split": split,
            "round9_rows_available": int(len(updates)),
            "round9_rows_applied": int(applied),
            "round9_rows_changed": int(changed),
            "round9_missing_or_empty": missing_or_empty,
            "resolution_methods": updates["resolution_method"].value_counts(dropna=False).to_dict()
            if "resolution_method" in updates.columns
            else {},
        }
    )
    return df, summary


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    round9 = load_round9(args.round9_gold)

    summary: dict[str, object] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dir": str(args.source_dir),
        "round9_gold": str(args.round9_gold),
        "out_dir": str(args.out_dir),
        "leakage_policy": "Train and validation are unchanged. Round 9 labels update only held-out test and natural_audit rows.",
    }

    for split in ["train", "val"]:
        df = copy_split(args.source_dir, args.out_dir, split)
        summary[split] = summarize_split(df)

    for split in ["test", "natural_audit"]:
        source_df = pd.read_csv(args.source_dir / f"{split}.csv")
        updated, split_summary = update_eval_split(source_df, split, round9)
        updated.to_csv(args.out_dir / f"{split}.csv", index=False, encoding="utf-8-sig")
        summary[split] = split_summary

    summary["round9_final_counts"] = {
        "total": int(len(round9)),
        "by_split": round9["split"].value_counts(dropna=False).to_dict(),
        "resolution_methods": round9["resolution_method"].value_counts(dropna=False).to_dict(),
        "multi_label_rows": int(round9["final_is_multi_label"].eq("yes").sum())
        if "final_is_multi_label" in round9.columns
        else None,
        "single_label_rows": int(round9["final_is_multi_label"].eq("no").sum())
        if "final_is_multi_label" in round9.columns
        else None,
        "label_positive_counts": {
            label: int(round9["final_multi_label_set"].fillna("").apply(lambda value: label in parse_label_set(value)).sum())
            for label in LABELS
        },
    }

    (args.out_dir / "round9_targeted_eval_data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
