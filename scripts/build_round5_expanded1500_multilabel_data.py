from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ROUND4_DIR = ROOT / "data" / "complaint_multilabel_round4"
FINAL_GOLD_FILES = [
    ROOT / "data" / "round5_multilabel_annotation" / "final_gold_2026-05-12" / "round5_multilabel_final_gold_500.csv",
    ROOT / "data" / "round5_multilabel_annotation" / "expansion_final_gold_2026-05-13" / "round5_expansion_final_gold_1000.csv",
]
OUT_DIR = ROOT / "data" / "complaint_multilabel_round5_expanded1500"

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


def row_identifier(row: pd.Series) -> str:
    for col in ["round5_id", "round5_expansion_id"]:
        value = str(row.get(col, "")).strip()
        if value:
            return value
    return str(row.get("text_hash", ""))[:12]


def verified_sentiment(value: str) -> str:
    value = str(value).strip().lower()
    return "neg" if value == "negative" else "neu"


def final_to_train_row(row: pd.Series, template_columns: list[str], source_name: str) -> dict[str, object]:
    topics = [x for x in str(row["final_topic_set"]).split(";") if x]
    primary = topics[0] if topics else row["final_primary_topic"]
    secondary = topics[1] if len(topics) >= 2 else "no_secondary"
    row_id = row_identifier(row)

    out = {col: "" for col in template_columns}
    out.update(
        {
            "row_num": row_id,
            "complaint_lang_group": row["lang_group_final"],
            "detected_lang_v2": row["lang_group_final"],
            "weak_sent": row["final_sentiment"],
            "verified_lang": row.get("verified_lang", row["lang_group_final"]),
            "verified_sentiment": verified_sentiment(row["final_sentiment"]),
            "verified_complaint_topic": primary,
            "notes": f"Round5 expanded final multi-label gold; source={row['final_source']}",
            "text": row["text"],
            "rating": row.get("rating", ""),
            "source": row.get("source", ""),
            "domain": row.get("domain", ""),
            "item_name": row.get("item_name", ""),
            "city": row.get("city", ""),
            "lang_hint": row["lang_group_final"],
            "country": "Malaysia",
            "source_pack": source_name,
            "lang_group_final": row["lang_group_final"],
            "gold_round": "round5_expanded",
            "secondary_topic_optional": secondary,
            "annotation_confidence": row["final_confidence"],
            "candidate_topic": primary,
            "candidate_reason": "final adjudicated multi-label gold",
            "source_pool": source_name,
            "text_key": row["text_hash"],
            "round4_sheet": "ROUND5_EXPANDED_FINAL_GOLD",
            "round4_local_id": row_id,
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


def load_final_gold() -> pd.DataFrame:
    frames = []
    for path in FINAL_GOLD_FILES:
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, dtype=str).fillna("")
        df["source_gold_file"] = str(path.relative_to(ROOT)).replace("\\", "/")
        if "text_hash" not in df.columns:
            df["text_hash"] = df["text"].map(text_hash)
        frames.append(df)
    final = pd.concat(frames, ignore_index=True, sort=False)
    final = final.drop_duplicates("text_hash", keep="last").copy()
    return final


def build_data() -> dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROUND4_DIR / "train.csv", dtype=str).fillna("")
    val = pd.read_csv(ROUND4_DIR / "val.csv", dtype=str).fillna("")
    test = pd.read_csv(ROUND4_DIR / "test.csv", dtype=str).fillna("")
    audit = pd.read_csv(ROUND4_DIR / "natural_audit.csv", dtype=str).fillna("")
    final = load_final_gold()

    train["text_hash"] = train["text"].map(text_hash)
    safe = final[final["safe_for_complaint_training"].astype(str).str.lower().eq("true")].copy()
    safe = safe.drop_duplicates("text_hash", keep="last").copy()

    train_by_hash = train.set_index("text_hash", drop=False)
    update_rows = safe[safe["original_round4_split_by_text"].eq("train")].copy()
    append_rows = safe[safe["original_round4_split_by_text"].eq("not_in_round4_multilabel_split")].copy()

    template_columns = [col for col in train.columns if col != "text_hash"]
    updated_count = 0
    for _, row in update_rows.iterrows():
        h = row["text_hash"]
        if h not in train_by_hash.index:
            continue
        replacement = final_to_train_row(row, template_columns, row["source_gold_file"])
        for col, value in replacement.items():
            if col in train_by_hash.columns:
                train_by_hash.loc[h, col] = value
        updated_count += 1

    appended = pd.DataFrame(
        [final_to_train_row(row, template_columns, row["source_gold_file"]) for _, row in append_rows.iterrows()]
    )
    extended_train = pd.concat(
        [train_by_hash.reset_index(drop=True).drop(columns=["text_hash"], errors="ignore"), appended],
        ignore_index=True,
        sort=False,
    )

    for df in [extended_train, val, test, audit]:
        for col in ML_COLUMNS:
            df[col] = df[col].astype(int)

    extended_train.to_csv(OUT_DIR / "train.csv", index=False, encoding="utf-8-sig")
    val.to_csv(OUT_DIR / "val.csv", index=False, encoding="utf-8-sig")
    test.to_csv(OUT_DIR / "test.csv", index=False, encoding="utf-8-sig")
    audit.to_csv(OUT_DIR / "natural_audit.csv", index=False, encoding="utf-8-sig")

    by_gold_file = safe["source_gold_file"].value_counts().sort_index().to_dict()
    summary = {
        "source_round4_dir": str(ROUND4_DIR.relative_to(ROOT)),
        "source_final_gold_files": [str(path.relative_to(ROOT)) for path in FINAL_GOLD_FILES],
        "original_train_rows": int(len(train)),
        "final_gold_rows_total_after_dedup": int(len(final)),
        "safe_complaint_training_rows": int(len(safe)),
        "safe_rows_by_gold_file": by_gold_file,
        "rows_updating_existing_train": int(len(update_rows)),
        "rows_appended_new_train": int(len(append_rows)),
        "actual_updated_existing_train_rows": int(updated_count),
        "expanded_train_rows": int(len(extended_train)),
        "val_rows": int(len(val)),
        "test_rows": int(len(test)),
        "natural_audit_rows": int(len(audit)),
        "train_language_distribution": extended_train["lang_group_final"].value_counts().sort_index().to_dict(),
        "train_domain_distribution": extended_train["domain"].value_counts().sort_index().to_dict(),
        "train_mean_label_count": float(extended_train[ML_COLUMNS].sum(axis=1).mean()),
        "train_label_positive_counts": {label: int(extended_train[f"ml_{label}"].sum()) for label in LABELS},
        "leakage_policy": "Original val/test/natural_audit overlap rows were excluded from training. Existing train rows were updated, not duplicated.",
    }
    (OUT_DIR / "round5_expanded1500_data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    print(json.dumps(build_data(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
