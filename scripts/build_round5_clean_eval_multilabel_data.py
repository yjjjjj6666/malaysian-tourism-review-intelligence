from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
ROUND4_DIR = ROOT / "data" / "complaint_multilabel_round4"
FINAL_GOLD = ROOT / "data" / "round5_multilabel_annotation" / "final_gold_2026-05-12" / "round5_multilabel_final_gold_500.csv"
OUT_DIR = ROOT / "data" / "complaint_multilabel_round5_clean_eval"

SPLIT_SEED = 20260512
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


def final_to_model_row(row: pd.Series, template_columns: list[str]) -> dict[str, object]:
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
            "notes": f"Round5 clean-heldout final gold; source={row['final_source']}",
            "text": row["text"],
            "rating": row.get("rating", ""),
            "source": row.get("source", ""),
            "domain": row.get("domain", ""),
            "item_name": row.get("item_name", ""),
            "city": row.get("city", ""),
            "lang_hint": row["lang_group_final"],
            "country": "Malaysia",
            "source_pack": "round5_clean_heldout_final_gold",
            "lang_group_final": row["lang_group_final"],
            "gold_round": "round5_clean_eval",
            "secondary_topic_optional": secondary,
            "annotation_confidence": row["final_confidence"],
            "candidate_topic": primary,
            "candidate_reason": "final adjudicated multi-label gold; clean held-out split",
            "source_pool": "round5_clean_eval",
            "text_key": row["text_hash"],
            "round4_sheet": "ROUND5_CLEAN_EVAL",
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


def split_round5_negative_neutral(final: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    complaint = final[final["final_sentiment"].isin(["negative", "neutral"])].copy()
    positive_or_unclear = final[~final["final_sentiment"].isin(["negative", "neutral"])].copy()
    complaint["strat_key"] = complaint["lang_group_final"] + "|" + complaint["final_sentiment"]
    train_ext, temp = train_test_split(
        complaint,
        test_size=0.40,
        random_state=SPLIT_SEED,
        stratify=complaint["strat_key"],
    )
    temp = temp.copy()
    temp["strat_key"] = temp["lang_group_final"] + "|" + temp["final_sentiment"]
    val, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=SPLIT_SEED + 1,
        stratify=temp["strat_key"],
    )
    return train_ext.copy(), val.copy(), test.copy(), positive_or_unclear.copy()


def build_clean_eval_data() -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    round4_train = pd.read_csv(ROUND4_DIR / "train.csv", dtype=str).fillna("")
    round4_audit = pd.read_csv(ROUND4_DIR / "natural_audit.csv", dtype=str).fillna("")
    final = pd.read_csv(FINAL_GOLD, dtype=str).fillna("")

    final["text_hash"] = final["text"].map(text_hash)
    round4_train["text_hash"] = round4_train["text"].map(text_hash)

    train_ext, clean_val, clean_test, positive_or_unclear = split_round5_negative_neutral(final)
    heldout_hashes = set(clean_val["text_hash"]) | set(clean_test["text_hash"])

    train_no_leak = round4_train[~round4_train["text_hash"].isin(heldout_hashes)].copy()
    train_by_hash = train_no_leak.set_index("text_hash", drop=False)

    template_columns = [col for col in round4_train.columns if col != "text_hash"]
    updated_count = 0
    appended_rows: list[dict[str, object]] = []
    for _, row in train_ext.iterrows():
        replacement = final_to_model_row(row, template_columns)
        h = row["text_hash"]
        if h in train_by_hash.index:
            for col, value in replacement.items():
                if col in train_by_hash.columns:
                    train_by_hash.loc[h, col] = value
            updated_count += 1
        else:
            appended_rows.append(replacement)

    append_df = pd.DataFrame(appended_rows)
    train_extended = pd.concat(
        [train_by_hash.reset_index(drop=True).drop(columns=["text_hash"], errors="ignore"), append_df],
        ignore_index=True,
    )
    val_df = pd.DataFrame([final_to_model_row(row, template_columns) for _, row in clean_val.iterrows()])
    test_df = pd.DataFrame([final_to_model_row(row, template_columns) for _, row in clean_test.iterrows()])

    for df in [train_extended, val_df, test_df, round4_audit]:
        for col in ML_COLUMNS:
            df[col] = df[col].astype(int)

    train_extended.to_csv(OUT_DIR / "train.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(OUT_DIR / "val.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(OUT_DIR / "test.csv", index=False, encoding="utf-8-sig")
    round4_audit.to_csv(OUT_DIR / "natural_audit.csv", index=False, encoding="utf-8-sig")
    positive_or_unclear.to_csv(OUT_DIR / "round5_positive_or_unclear_not_used.csv", index=False, encoding="utf-8-sig")

    summary = {
        "source_round4_dir": str(ROUND4_DIR.relative_to(ROOT)),
        "source_round5_final_gold": str(FINAL_GOLD.relative_to(ROOT)),
        "split_seed": SPLIT_SEED,
        "round5_total_rows": int(len(final)),
        "round5_complaint_scope_negative_neutral_rows": int(len(final) - len(positive_or_unclear)),
        "round5_positive_or_unclear_not_used_rows": int(len(positive_or_unclear)),
        "round5_train_extension_split_rows": int(len(train_ext)),
        "round5_clean_val_rows": int(len(val_df)),
        "round5_clean_test_rows": int(len(test_df)),
        "round4_train_original_rows": int(len(round4_train)),
        "round4_train_rows_after_heldout_leak_removal": int(len(train_no_leak)),
        "round5_train_extension_updates_existing_train": int(updated_count),
        "round5_train_extension_appended_new_rows": int(len(appended_rows)),
        "final_train_rows": int(len(train_extended)),
        "natural_audit_rows": int(len(round4_audit)),
        "train_language_distribution": train_extended["lang_group_final"].value_counts().sort_index().to_dict(),
        "val_language_distribution": val_df["lang_group_final"].value_counts().sort_index().to_dict(),
        "test_language_distribution": test_df["lang_group_final"].value_counts().sort_index().to_dict(),
        "train_sentiment_distribution": train_extended["verified_sentiment"].value_counts().sort_index().to_dict(),
        "val_sentiment_distribution": val_df["verified_sentiment"].value_counts().sort_index().to_dict(),
        "test_sentiment_distribution": test_df["verified_sentiment"].value_counts().sort_index().to_dict(),
        "train_mean_label_count": float(train_extended[ML_COLUMNS].sum(axis=1).mean()),
        "val_mean_label_count": float(val_df[ML_COLUMNS].sum(axis=1).mean()),
        "test_mean_label_count": float(test_df[ML_COLUMNS].sum(axis=1).mean()),
        "test_label_positive_counts": {label: int(test_df[f"ml_{label}"].sum()) for label in LABELS},
        "leakage_policy": "Round5 clean validation/test rows are removed from training, including any overlap with original Round4 train.",
        "task_scope": "negative and neutral Round5 rows only; positive rows are excluded to keep complaint-topic scope.",
    }
    (OUT_DIR / "round5_clean_eval_data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    summary = build_clean_eval_data()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
