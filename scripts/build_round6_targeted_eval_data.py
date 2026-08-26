"""Build Round 6 targeted adjudicated evaluation data.

This dataset keeps the Round 5 expanded-1500 training and validation splits
unchanged. It updates only test and natural_audit labels for rows covered by
the P2 targeted adjudication majority-vote file.

This avoids train/eval leakage while allowing a cleaner evaluation of the
existing and future multi-label complaint models.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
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
        default=ROOT / "data" / "complaint_multilabel_round5_expanded1500",
    )
    parser.add_argument(
        "--round6-gold",
        type=Path,
        default=ROOT
        / "data"
        / "p2_targeted_adjudication"
        / "round6_candidate_gold_2026-05-16"
        / "p2_targeted_round6_candidate_gold.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "complaint_multilabel_round6_targeted_eval",
    )
    return parser.parse_args()


def parse_label_set(value: object) -> list[str]:
    if pd.isna(value):
        return []
    labels = []
    for part in str(value).split(";"):
        label = part.strip()
        if label in LABELS and label not in labels:
            labels.append(label)
    return labels


def label_string(labels: list[str]) -> str:
    return ";".join(label for label in LABELS if label in set(labels))


def load_round6(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "source_split",
        "row_num",
        "round6_final_label_set",
        "round6_primary_label",
        "agreement_status",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Round 6 gold missing columns: {sorted(missing)}")
    df["row_num"] = df["row_num"].astype(int)
    return df


def update_split(split_df: pd.DataFrame, split: str, round6: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    df = split_df.copy()
    updates = round6[round6["source_split"] == split].copy()
    update_map = {int(row.row_num): row for row in updates.itertuples(index=False)}

    changed = 0
    missing = []
    for idx, row in df.iterrows():
        row_num = int(row["row_num"])
        if row_num not in update_map:
            df.at[idx, "round6_targeted_adjudicated"] = False
            continue
        rec = update_map[row_num]
        labels = parse_label_set(rec.round6_final_label_set)
        if not labels:
            missing.append(row_num)
            df.at[idx, "round6_targeted_adjudicated"] = False
            continue
        old_label_set = str(row.get("multi_label_set", ""))
        new_label_set = label_string(labels)
        df.at[idx, "previous_multi_label_set"] = old_label_set
        df.at[idx, "multi_label_set"] = new_label_set
        df.at[idx, "primary_label"] = rec.round6_primary_label if rec.round6_primary_label in LABELS else labels[0]
        df.at[idx, "verified_complaint_topic"] = df.at[idx, "primary_label"]
        df.at[idx, "secondary_topic_optional"] = labels[1] if len(labels) > 1 else "no_secondary"
        df.at[idx, "label_count"] = len(labels)
        df.at[idx, "has_secondary_label"] = bool(len(labels) > 1)
        df.at[idx, "round6_targeted_adjudicated"] = True
        df.at[idx, "round6_agreement_status"] = rec.agreement_status
        df.at[idx, "round6_human_vote_detail"] = rec.human_vote_detail
        for label in LABELS:
            df.at[idx, f"ml_{label}"] = int(label in labels)
        if new_label_set != old_label_set:
            changed += 1

    # Ensure columns exist for non-updated rows.
    if "previous_multi_label_set" not in df.columns:
        df["previous_multi_label_set"] = ""
    if "round6_agreement_status" not in df.columns:
        df["round6_agreement_status"] = ""
    if "round6_human_vote_detail" not in df.columns:
        df["round6_human_vote_detail"] = ""
    df["round6_targeted_adjudicated"] = (
        df["round6_targeted_adjudicated"].fillna(False).infer_objects(copy=False).astype(bool)
    )
    for col in ML_COLUMNS:
        df[col] = df[col].astype(int)

    summary = {
        "split": split,
        "rows": int(len(df)),
        "round6_rows_available": int(len(updates)),
        "round6_rows_applied": int(df["round6_targeted_adjudicated"].sum()),
        "round6_rows_changed": int(changed),
        "round6_missing_or_empty": missing,
        "mean_label_count": float(df[ML_COLUMNS].sum(axis=1).mean()),
        "label_positive_counts": {label: int(df[f"ml_{label}"].sum()) for label in LABELS},
        "language_distribution": df["lang_group_final"].value_counts(dropna=False).to_dict()
        if "lang_group_final" in df.columns
        else {},
        "domain_distribution": df["domain"].value_counts(dropna=False).to_dict() if "domain" in df.columns else {},
    }
    return df, summary


def copy_split(source_dir: Path, out_dir: Path, split: str) -> pd.DataFrame:
    df = pd.read_csv(source_dir / f"{split}.csv")
    df.to_csv(out_dir / f"{split}.csv", index=False, encoding="utf-8-sig")
    return df


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    round6 = load_round6(args.round6_gold)

    summary: dict[str, object] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dir": str(args.source_dir),
        "round6_gold": str(args.round6_gold),
        "out_dir": str(args.out_dir),
        "leakage_policy": "Train and validation are unchanged from Round 5 expanded-1500. Only test and natural_audit labels are updated for adjudicated rows.",
    }

    train = copy_split(args.source_dir, args.out_dir, "train")
    val = copy_split(args.source_dir, args.out_dir, "val")
    summary["train"] = {
        "rows": int(len(train)),
        "mean_label_count": float(train[ML_COLUMNS].sum(axis=1).mean()),
        "language_distribution": train["lang_group_final"].value_counts(dropna=False).to_dict(),
    }
    summary["val"] = {
        "rows": int(len(val)),
        "mean_label_count": float(val[ML_COLUMNS].sum(axis=1).mean()),
        "language_distribution": val["lang_group_final"].value_counts(dropna=False).to_dict(),
    }

    for split in ["test", "natural_audit"]:
        df = pd.read_csv(args.source_dir / f"{split}.csv")
        updated, split_summary = update_split(df, split, round6)
        updated.to_csv(args.out_dir / f"{split}.csv", index=False, encoding="utf-8-sig")
        summary[split] = split_summary

    summary["round6_candidate_counts"] = {
        "total": int(len(round6)),
        "by_split": round6["source_split"].value_counts(dropna=False).to_dict(),
        "agreement_status": round6["agreement_status"].value_counts(dropna=False).to_dict(),
    }
    (args.out_dir / "round6_targeted_eval_data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
