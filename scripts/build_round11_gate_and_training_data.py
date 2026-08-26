"""Build Round 11 gate data and multi-label training extension.

Round 11 is targeted at no-complaint boundary cases, "other" refinement,
location_access hard negatives, and weak label repairs. This script does not
modify Round 9 data. It writes new Round 11 data folders.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
ROUND9_DIR = ROOT / "data" / "complaint_multilabel_round9_targeted_eval"
ROUND10_EXTERNAL = ROOT / "data" / "new_audit_like_2026" / "annotation" / "round10_new_audit_like_eval_ready.csv"
ROUND11_GOLD = ROOT / "data" / "p2_round11_targeted_repair" / "round11_final_gold.csv"
MULTILABEL_OUT = ROOT / "data" / "complaint_multilabel_round11_train_extension"
GATE_OUT = ROOT / "data" / "no_complaint_gate_round11"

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
NO_COMPLAINT = "no_complaint"


def parse_label_set(value: object) -> list[str]:
    if value is None or pd.isna(value):
        return []
    labels = []
    for part in str(value).replace(",", ";").split(";"):
        label = part.strip()
        if label in LABELS and label not in labels:
            labels.append(label)
    return labels


def ordered_label_string(labels: list[str]) -> str:
    label_set = set(labels)
    return ";".join(label for label in LABELS if label in label_set)


def update_multilabel_row(df: pd.DataFrame, index: int, labels: list[str], source: str, notes: str) -> None:
    label_set = ordered_label_string(labels)
    primary = labels[0] if labels else ""
    df.at[index, "primary_label"] = primary
    df.at[index, "verified_complaint_topic"] = primary
    df.at[index, "secondary_topic_optional"] = labels[1] if len(labels) > 1 else "no_secondary"
    df.at[index, "multi_label_set"] = label_set
    df.at[index, "label_count"] = len(labels)
    df.at[index, "has_secondary_label"] = bool(len(labels) > 1)
    df.at[index, "round11_training_update_source"] = source
    df.at[index, "round11_adjudication_notes"] = notes
    for label in LABELS:
        df.at[index, f"ml_{label}"] = int(label in labels)


def build_new_multilabel_row(template_columns: list[str], rec: pd.Series, next_row_num: int) -> dict[str, object]:
    labels = parse_label_set(rec["resolved_multi_label_set"])
    row = {col: "" for col in template_columns}
    row["row_num"] = next_row_num
    row["text"] = rec.get("review_text", rec.get("text", ""))
    row["rating"] = rec.get("rating", "")
    row["source"] = rec.get("platform", "")
    row["domain"] = rec.get("domain", "")
    row["item_name"] = rec.get("source_item", rec.get("item_name", ""))
    row["lang_group_final"] = rec.get("lang_group_final", rec.get("language", ""))
    row["source_pool"] = "round11_new_unannotated_candidate"
    row["gold_round"] = "round11"
    row["primary_label"] = labels[0] if labels else ""
    row["verified_complaint_topic"] = labels[0] if labels else ""
    row["secondary_topic_optional"] = labels[1] if len(labels) > 1 else "no_secondary"
    row["multi_label_set"] = ordered_label_string(labels)
    row["label_count"] = len(labels)
    row["has_secondary_label"] = bool(len(labels) > 1)
    row["annotation_confidence"] = "round11_adjudicated"
    row["round11_id"] = rec["round11_id"]
    row["round11_training_update_source"] = "new_unannotated_candidate"
    row["round11_adjudication_notes"] = rec.get("final_adjudication_notes", "")
    row["round11_other_subtype"] = rec.get("final_other_subtype", rec.get("resolved_other_subtype", "no_other"))
    for label in LABELS:
        row[f"ml_{label}"] = int(label in labels)
    return row


def build_multilabel_extension(round11: pd.DataFrame) -> dict[str, object]:
    MULTILABEL_OUT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROUND9_DIR / "train.csv")
    val = pd.read_csv(ROUND9_DIR / "val.csv")
    test = pd.read_csv(ROUND9_DIR / "test.csv")
    natural_audit = pd.read_csv(ROUND9_DIR / "natural_audit.csv")

    for col in ["round11_training_update_source", "round11_adjudication_notes", "round11_other_subtype", "round11_id"]:
        if col not in train.columns:
            train[col] = ""

    existing = round11[round11["source_split"].eq("round9_train_existing_gold")].copy()
    row_num_to_index = {}
    for idx, row in train.iterrows():
        row_num = pd.to_numeric(pd.Series([row.get("row_num")]), errors="coerce").iloc[0]
        if not pd.isna(row_num):
            row_num_to_index[int(row_num)] = idx
    text_key_to_index = {
        str(row.text_key): idx
        for idx, row in train.iterrows()
        if "text_key" in train.columns and not pd.isna(row.get("text_key")) and str(row.get("text_key")).strip()
    }
    rows_to_remove: set[int] = set()
    updated_rows = 0
    removed_no_complaint = 0
    missing_existing = []

    for _, rec in existing.iterrows():
        idx = None
        row_num = pd.to_numeric(pd.Series([rec.get("row_num")]), errors="coerce").iloc[0]
        if not pd.isna(row_num) and int(row_num) in row_num_to_index:
            idx = row_num_to_index[int(row_num)]
        else:
            text_key = str(rec.get("text_key", "")).strip()
            if text_key and text_key in text_key_to_index:
                idx = text_key_to_index[text_key]
        if idx is None:
            missing_existing.append(rec["round11_id"])
            continue
        label_set = str(rec["resolved_multi_label_set"])
        if label_set == NO_COMPLAINT:
            rows_to_remove.add(idx)
            removed_no_complaint += 1
            continue
        labels = parse_label_set(label_set)
        update_multilabel_row(train, idx, labels, "round9_train_existing_gold_repaired", rec.get("final_adjudication_notes", ""))
        train.at[idx, "round11_id"] = rec["round11_id"]
        train.at[idx, "round11_other_subtype"] = rec.get("final_other_subtype", rec.get("resolved_other_subtype", "no_other"))
        updated_rows += 1

    if rows_to_remove:
        train = train.drop(index=sorted(rows_to_remove)).reset_index(drop=True)

    new_complaints = round11[
        round11["source_split"].eq("new_unannotated_candidate")
        & round11["resolved_multi_label_set"].ne(NO_COMPLAINT)
    ].copy()
    next_row_num = int(pd.to_numeric(train["row_num"], errors="coerce").max()) + 1
    new_rows = []
    for _, rec in new_complaints.iterrows():
        new_rows.append(build_new_multilabel_row(list(train.columns), rec, next_row_num))
        next_row_num += 1
    if new_rows:
        train = pd.concat([train, pd.DataFrame(new_rows)], ignore_index=True)

    for split_name, df in [("train", train), ("val", val), ("test", test), ("natural_audit", natural_audit)]:
        for col in ML_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        df.to_csv(MULTILABEL_OUT / f"{split_name}.csv", index=False, encoding="utf-8-sig")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_round9_dir": str(ROUND9_DIR.relative_to(ROOT)),
        "round11_gold": str(ROUND11_GOLD.relative_to(ROOT)),
        "leakage_policy": "Only Round 9 train is changed. Validation, controlled test, and natural audit remain copied from Round 9.",
        "train_rows_before": int(len(pd.read_csv(ROUND9_DIR / "train.csv"))),
        "train_rows_after": int(len(train)),
        "existing_train_rows_repaired": int(updated_rows),
        "existing_train_rows_removed_as_no_complaint": int(removed_no_complaint),
        "new_complaint_rows_appended": int(len(new_rows)),
        "missing_existing_ids": missing_existing,
        "label_positive_counts": {label: int(train[f"ml_{label}"].sum()) for label in LABELS},
        "mean_label_count_train": float(train[ML_COLUMNS].sum(axis=1).mean()),
    }
    (MULTILABEL_OUT / "round11_multilabel_train_extension_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def make_gate_row(row_id: str, text: str, is_complaint: int, split_source: str, **meta: object) -> dict[str, object]:
    out = {
        "gate_row_id": row_id,
        "text": text,
        "is_complaint": int(is_complaint),
        "split_source": split_source,
    }
    out.update(meta)
    return out


def build_gate_dataset(round11: pd.DataFrame) -> dict[str, object]:
    GATE_OUT.mkdir(parents=True, exist_ok=True)

    gate_rows = []
    for _, rec in round11.iterrows():
        label_set = str(rec["resolved_multi_label_set"])
        gate_rows.append(
            make_gate_row(
                str(rec["round11_id"]),
                str(rec.get("review_text", rec.get("text", ""))),
                0 if label_set == NO_COMPLAINT else 1,
                str(rec["source_split"]),
                platform=rec.get("platform", ""),
                source_item=rec.get("source_item", ""),
                rating=rec.get("rating", ""),
                lang_group_final=rec.get("lang_group_final", ""),
                domain=rec.get("domain", ""),
                multi_label_set=label_set,
                focus_reason=rec.get("focus_reason", ""),
            )
        )
    gate = pd.DataFrame(gate_rows)
    # Keep all Round 11 items as the controlled gate benchmark.
    stratify = gate["is_complaint"].astype(str) + "_" + gate["split_source"].astype(str)
    rare = stratify.value_counts()
    stratify_safe = stratify.where(stratify.map(rare).ge(2), gate["is_complaint"].astype(str))
    train_gate, temp_gate = train_test_split(
        gate,
        test_size=0.30,
        random_state=20260517,
        stratify=stratify_safe,
    )
    temp_stratify = temp_gate["is_complaint"].astype(str)
    val_gate, test_gate = train_test_split(
        temp_gate,
        test_size=0.50,
        random_state=20260517,
        stratify=temp_stratify,
    )

    # Add extra complaint-only training support from Round 9 train, excluding rows already represented by Round 11.
    round9_train = pd.read_csv(ROUND9_DIR / "train.csv")
    round11_existing_row_nums = set(
        pd.to_numeric(
            round11.loc[round11["source_split"].eq("round9_train_existing_gold"), "row_num"],
            errors="coerce",
        )
        .dropna()
        .astype(int)
        .tolist()
    )
    support_rows = []
    for _, row in round9_train.iterrows():
        row_num_value = pd.to_numeric(pd.Series([row.get("row_num")]), errors="coerce").iloc[0]
        row_num = int(row_num_value) if not pd.isna(row_num_value) else None
        if row_num in round11_existing_row_nums:
            continue
        support_rows.append(
            make_gate_row(
                f"round9_train_{row_num}",
                str(row["text"]),
                1,
                "round9_train_complaint_support",
                platform=row.get("source", ""),
                source_item=row.get("item_name", ""),
                rating=row.get("rating", ""),
                lang_group_final=row.get("lang_group_final", ""),
                domain=row.get("domain", ""),
                multi_label_set=row.get("multi_label_set", ""),
                focus_reason="complaint-only support from Round 9 train",
            )
        )
    support = pd.DataFrame(support_rows)
    # Keep the gate train set from becoming almost all complaint rows.
    max_support = min(len(support), int(train_gate["is_complaint"].eq(0).sum() * 3))
    if max_support > 0:
        support = support.sample(n=max_support, random_state=20260517).reset_index(drop=True)
        train_gate = pd.concat([train_gate, support], ignore_index=True)

    # Round 10 has only complaint-topic labels. It is useful only as complaint recall stress.
    if ROUND10_EXTERNAL.exists():
        round10 = pd.read_csv(ROUND10_EXTERNAL)
        external = pd.DataFrame(
            [
                make_gate_row(
                    str(row["row_num"]),
                    str(row["text"]),
                    1,
                    "round10_external_complaint_only",
                    platform=row.get("platform", ""),
                    source_item=row.get("source_item", ""),
                    rating=row.get("rating", ""),
                    lang_group_final=row.get("lang_group_final", ""),
                    domain=row.get("domain", ""),
                    multi_label_set=row.get("multi_label_set", ""),
                    focus_reason="external audit-like complaint sample; no no_complaint negatives",
                )
                for _, row in round10.iterrows()
            ]
        )
    else:
        external = test_gate.copy()

    for name, df in [
        ("train", train_gate),
        ("val", val_gate),
        ("test", test_gate),
        ("natural_audit", external),
    ]:
        df = df.sample(frac=1.0, random_state=20260517).reset_index(drop=True) if name == "train" else df.reset_index(drop=True)
        df.to_csv(GATE_OUT / f"{name}.csv", index=False, encoding="utf-8-sig")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "round11_gold": str(ROUND11_GOLD.relative_to(ROOT)),
        "task": "binary no_complaint gate; is_complaint=1 means route to complaint topic model",
        "train_rows": int(len(train_gate)),
        "val_rows": int(len(val_gate)),
        "test_rows": int(len(test_gate)),
        "natural_audit_rows": int(len(external)),
        "train_class_counts": train_gate["is_complaint"].value_counts().sort_index().to_dict(),
        "val_class_counts": val_gate["is_complaint"].value_counts().sort_index().to_dict(),
        "test_class_counts": test_gate["is_complaint"].value_counts().sort_index().to_dict(),
        "natural_audit_class_counts": external["is_complaint"].value_counts().sort_index().to_dict(),
        "extra_round9_support_rows": int(len(support)),
        "natural_audit_note": "Round 10 natural_audit is complaint-only, so it checks false negatives but not false positives.",
    }
    (GATE_OUT / "round11_no_complaint_gate_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    if not ROUND11_GOLD.exists():
        raise FileNotFoundError(ROUND11_GOLD)
    round11 = pd.read_csv(ROUND11_GOLD)
    multi_summary = build_multilabel_extension(round11)
    gate_summary = build_gate_dataset(round11)
    report = {
        "multilabel_extension": multi_summary,
        "no_complaint_gate": gate_summary,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
