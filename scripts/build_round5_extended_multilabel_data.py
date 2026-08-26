from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ROUND4_DIR = ROOT / "data" / "complaint_multilabel_round4"
FINAL_GOLD = ROOT / "data" / "round5_multilabel_annotation" / "final_gold_2026-05-12" / "round5_multilabel_final_gold_500.csv"
OUT_DIR = ROOT / "data" / "complaint_multilabel_round5_extended"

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


def text_hash(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def normalize_no_secondary(value: object) -> str:
    if pd.isna(value):
        return "no_secondary"
    value = str(value).strip().lower()
    return "no_secondary" if value in {"", "nan", "none", "no_secondary"} else value


def final_to_train_row(row: pd.Series, template_columns: list[str]) -> dict[str, object]:
    topics = [x for x in str(row["final_topic_set"]).split(";") if x]
    primary = topics[0] if topics else row["final_primary_topic"]
    secondary = topics[1] if len(topics) >= 2 else "no_secondary"

    out = {col: "" for col in template_columns}
    out.update(
        {
            "row_num": row["round5_id"],
            "complaint_lang_group": row["lang_group_final"],
            "detected_lang_v2": row["lang_group_final"],
            "weak_sent": row["final_sentiment"],
            "verified_lang": row.get("verified_lang", row["lang_group_final"]),
            "verified_sentiment": "neg" if row["final_sentiment"] == "negative" else "neu",
            "verified_complaint_topic": primary,
            "notes": f"Round5 final multi-label gold; source={row['final_source']}",
            "text": row["text"],
            "rating": row.get("rating", ""),
            "source": row.get("source", ""),
            "domain": row.get("domain", ""),
            "item_name": row.get("item_name", ""),
            "city": row.get("city", ""),
            "lang_hint": row["lang_group_final"],
            "country": "Malaysia",
            "source_pack": "round5_multilabel_final_gold",
            "lang_group_final": row["lang_group_final"],
            "gold_round": "round5",
            "secondary_topic_optional": secondary,
            "annotation_confidence": row["final_confidence"],
            "candidate_topic": primary,
            "candidate_reason": "final adjudicated multi-label gold",
            "source_pool": "round5_final_gold",
            "text_key": row["text_hash"],
            "round4_sheet": "ROUND5_FINAL_GOLD",
            "round4_local_id": row["round5_id"],
            "review_date": row.get("review_date", ""),
            "poi_name": row.get("poi_name", ""),
            "poi_ename": row.get("poi_ename", ""),
            "primary_label": primary,
            "multi_label_set": row["final_topic_set"],
            "label_count": int(row["final_label_count"]),
            "has_secondary_label": int(row["final_label_count"]) >= 2,
        }
    )
    for label in LABELS:
        out[f"ml_{label}"] = int(row[f"ml_{label}"])
    return out


def build_extended_data() -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROUND4_DIR / "train.csv", dtype=str).fillna("")
    val = pd.read_csv(ROUND4_DIR / "val.csv", dtype=str).fillna("")
    test = pd.read_csv(ROUND4_DIR / "test.csv", dtype=str).fillna("")
    audit = pd.read_csv(ROUND4_DIR / "natural_audit.csv", dtype=str).fillna("")
    final = pd.read_csv(FINAL_GOLD, dtype=str).fillna("")

    train["text_hash"] = train["text"].map(text_hash)
    final["text_hash"] = final["text"].map(text_hash)
    safe = final[final["safe_for_complaint_training"].astype(str).str.lower().eq("true")].copy()

    train_by_hash = train.set_index("text_hash", drop=False)
    update_rows = safe[safe["original_round4_split_by_text"].eq("train")].copy()
    append_rows = safe[safe["original_round4_split_by_text"].eq("not_in_round4_multilabel_split")].copy()

    updated_count = 0
    template_columns = [col for col in train.columns if col != "text_hash"]
    for _, row in update_rows.iterrows():
        h = row["text_hash"]
        if h not in train_by_hash.index:
            continue
        replacement = final_to_train_row(row, template_columns)
        for col, value in replacement.items():
            if col in train_by_hash.columns:
                train_by_hash.loc[h, col] = value
        updated_count += 1

    appended = pd.DataFrame([final_to_train_row(row, template_columns) for _, row in append_rows.iterrows()])
    extended_train = pd.concat(
        [train_by_hash.reset_index(drop=True).drop(columns=["text_hash"], errors="ignore"), appended],
        ignore_index=True,
    )

    for df in [extended_train, val, test, audit]:
        for col in ML_COLUMNS:
            df[col] = df[col].astype(int)

    extended_train.to_csv(OUT_DIR / "train.csv", index=False, encoding="utf-8-sig")
    val.to_csv(OUT_DIR / "val.csv", index=False, encoding="utf-8-sig")
    test.to_csv(OUT_DIR / "test.csv", index=False, encoding="utf-8-sig")
    audit.to_csv(OUT_DIR / "natural_audit.csv", index=False, encoding="utf-8-sig")

    summary = {
        "source_round4_dir": str(ROUND4_DIR.relative_to(ROOT)),
        "source_round5_final_gold": str(FINAL_GOLD.relative_to(ROOT)),
        "original_train_rows": int(len(train)),
        "round5_safe_complaint_training_rows": int(len(safe)),
        "round5_rows_updating_existing_train": int(len(update_rows)),
        "round5_rows_appended_new_train": int(len(append_rows)),
        "actual_updated_existing_train_rows": int(updated_count),
        "extended_train_rows": int(len(extended_train)),
        "val_rows": int(len(val)),
        "test_rows": int(len(test)),
        "natural_audit_rows": int(len(audit)),
        "train_language_distribution": extended_train["lang_group_final"].value_counts().sort_index().to_dict(),
        "train_domain_distribution": extended_train["domain"].value_counts().sort_index().to_dict(),
        "train_mean_label_count": float(extended_train[ML_COLUMNS].sum(axis=1).mean()),
        "train_label_positive_counts": {label: int(extended_train[f"ml_{label}"].sum()) for label in LABELS},
        "leakage_policy": "Original val/test/natural_audit overlap rows were excluded from training. Existing train rows were updated, not duplicated.",
    }
    (OUT_DIR / "round5_extended_data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    summary = build_extended_data()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
