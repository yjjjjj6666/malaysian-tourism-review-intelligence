from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    KAGGLE_GOOGLE_LANGUAGE_AUDIT_CSV,
    LANGUAGE_BALANCED_TRAIN_AUDIT_CSV,
    LANGUAGE_BALANCED_TRAIN_MANIFEST_JSON,
    PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_CSV,
    PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_PARQUET,
    PROCESSED_TRAIN_CSV,
    PROCESSED_TRAIN_LANGUAGE_BALANCED_CSV,
    PROCESSED_TRAIN_LANGUAGE_BALANCED_PARQUET,
    PROCESSED_TRAIN_PARQUET,
    PROCESSED_VAL_CSV,
    PROCESSED_TEST_CSV,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table, save_table


SPEC = PipelineSpec(
    name="15_build_language_balanced_train",
    description="Build a training-only language-balanced train split by augmenting the current train set with the Kaggle Google supplemental pool.",
    notebook_sections=(
        "Supplemental multilingual training support",
        "Language-balanced train construction without changing dashboard or held-out splits",
    ),
    inputs=(
        PROCESSED_TRAIN_CSV,
        PROCESSED_VAL_CSV,
        PROCESSED_TEST_CSV,
        PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_CSV,
    ),
    outputs=(
        PROCESSED_TRAIN_LANGUAGE_BALANCED_CSV,
        LANGUAGE_BALANCED_TRAIN_AUDIT_CSV,
        LANGUAGE_BALANCED_TRAIN_MANIFEST_JSON,
    ),
)


DEFAULT_TARGETS = {
    "ms": 1050,
    "zh": 840,
    "mixed": 350,
}

DEFAULT_NEUTRAL_LANGUAGE_TARGETS = {
    "mixed": 80,
}


def _parse_targets(value: str | None) -> dict[str, int]:
    if not value:
        return DEFAULT_TARGETS.copy()
    targets: dict[str, int] = {}
    for item in value.split(","):
        part = item.strip()
        if not part or "=" not in part:
            continue
        key, raw_value = part.split("=", 1)
        key = key.strip().lower()
        try:
            targets[key] = int(raw_value.strip())
        except ValueError:
            continue
    merged = DEFAULT_TARGETS.copy()
    merged.update(targets)
    return merged


def _parse_neutral_targets(value: str | None) -> dict[str, int]:
    if not value:
        return DEFAULT_NEUTRAL_LANGUAGE_TARGETS.copy()
    targets: dict[str, int] = {}
    for item in value.split(","):
        part = item.strip()
        if not part or "=" not in part:
            continue
        key, raw_value = part.split("=", 1)
        key = key.strip().lower()
        try:
            targets[key] = int(raw_value.strip())
        except ValueError:
            continue
    merged = DEFAULT_NEUTRAL_LANGUAGE_TARGETS.copy()
    merged.update(targets)
    return merged


def _sampling_audit(base_train: pd.DataFrame, supplemental_pool: pd.DataFrame, targets: dict[str, int], sampled_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    base_counts = base_train["final_lang"].astype(str).value_counts()
    supplemental_counts = supplemental_pool["final_lang"].astype(str).value_counts()
    sampled_counts = sampled_df["final_lang"].astype(str).value_counts()
    for language in ["en", "ms", "zh", "mixed"]:
        rows.append(
            {
                "final_lang": language,
                "base_train_rows": int(base_counts.get(language, 0)),
                "target_rows": int(targets.get(language, base_counts.get(language, 0))),
                "supplemental_pool_rows": int(supplemental_counts.get(language, 0)),
                "sampled_rows": int(sampled_counts.get(language, 0)),
                "final_balanced_rows": int(base_counts.get(language, 0) + sampled_counts.get(language, 0)),
            }
        )
    return pd.DataFrame(rows)


def _label_audit(base_train: pd.DataFrame, sampled_df: pd.DataFrame, balanced_train: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for label in ["neg", "neu", "pos"]:
        rows.append(
            {
                "label": label,
                "base_train_rows": int((base_train["label"].astype(str) == label).sum()),
                "sampled_rows": int((sampled_df["label"].astype(str) == label).sum()),
                "balanced_rows": int((balanced_train["label"].astype(str) == label).sum()),
            }
        )
    return pd.DataFrame(rows)


def _review_key_frame(df: pd.DataFrame) -> pd.Series:
    return df.apply(
        lambda row: " | ".join(
            (
                str(row.get("text", "")).strip().lower(),
                str(row.get("item_name", "")).strip().lower(),
                str(row.get("location", "")).strip().lower(),
                str(row.get("rating", "")),
            )
        ),
        axis=1,
    )


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--train-path",
        type=Path,
        default=PROCESSED_TRAIN_PARQUET if PROCESSED_TRAIN_PARQUET.exists() else PROCESSED_TRAIN_CSV,
        help="Current experiment train split path.",
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=PROCESSED_VAL_CSV,
        help="Current experiment validation split path. Used for anti-leakage deduplication only.",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=PROCESSED_TEST_CSV,
        help="Current experiment test split path. Used for anti-leakage deduplication only.",
    )
    parser.add_argument(
        "--supplemental-path",
        type=Path,
        default=PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_PARQUET if PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_PARQUET.exists() else PROCESSED_KAGGLE_GOOGLE_TRAINING_POOL_CSV,
        help="Supplemental Kaggle Google training pool path.",
    )
    parser.add_argument(
        "--targets",
        default="ms=1050,zh=840,mixed=350",
        help="Comma-separated train targets such as 'ms=1050,zh=840,mixed=350'. English stays unchanged.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic supplemental sampling.",
    )
    parser.add_argument(
        "--neutral-target",
        type=int,
        default=1200,
        help="Target total neutral rows in the training-only balanced split. Uses the supplemental pool to add unique neutral reviews.",
    )
    parser.add_argument(
        "--neutral-language-targets",
        default="mixed=80",
        help="Optional per-language neutral row floors inside the balanced split, such as 'mixed=80'.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    base_train = read_table(args.train_path).copy()
    val_df = read_table(args.val_path).copy()
    test_df = read_table(args.test_path).copy()
    supplemental_pool = read_table(args.supplemental_path).copy()
    base_train["text"] = base_train["text"].fillna("").astype(str)
    val_df["text"] = val_df["text"].fillna("").astype(str)
    test_df["text"] = test_df["text"].fillna("").astype(str)
    supplemental_pool["text"] = supplemental_pool["text"].fillna("").astype(str)
    base_train["final_lang"] = base_train["final_lang"].fillna("unk").astype(str)
    supplemental_pool["final_lang"] = supplemental_pool["final_lang"].fillna("unk").astype(str)
    base_train["label"] = base_train["label"].fillna("").astype(str)
    supplemental_pool["label"] = supplemental_pool["label"].fillna("").astype(str)
    targets = _parse_targets(args.targets)
    neutral_language_targets = _parse_neutral_targets(args.neutral_language_targets)

    train_keys = set(_review_key_frame(base_train))
    val_keys = set(_review_key_frame(val_df))
    test_keys = set(_review_key_frame(test_df))
    protected_keys = train_keys | val_keys | test_keys
    supplemental_pool["review_key"] = _review_key_frame(supplemental_pool)
    supplemental_pool = supplemental_pool[~supplemental_pool["review_key"].isin(protected_keys)].copy()
    sampled_parts: list[pd.DataFrame] = []
    base_counts = base_train["final_lang"].value_counts()
    sampled_keys: set[str] = set()
    for language, target_count in targets.items():
        current_count = int(base_counts.get(language, 0))
        need = max(int(target_count) - current_count, 0)
        if need <= 0:
            continue
        language_pool = supplemental_pool[supplemental_pool["final_lang"] == language].copy()
        if language_pool.empty:
            continue
        take = min(need, len(language_pool))
        sampled = language_pool.sample(n=take, random_state=args.seed)
        sampled_parts.append(sampled)
        sampled_keys.update(sampled["review_key"].astype(str).tolist())

    sampled_df = pd.concat(sampled_parts, ignore_index=True) if sampled_parts else supplemental_pool.iloc[0:0].copy()

    # Add extra unique neutral rows from the supplemental pool so the train split is not
    # forced to rely only on duplicate oversampling later during transformer fine-tuning.
    neutral_pool = supplemental_pool[
        (supplemental_pool["label"].astype(str) == "neu")
        & (~supplemental_pool["review_key"].astype(str).isin(sampled_keys))
    ].copy()
    neutral_additions: list[pd.DataFrame] = []
    projected_train = pd.concat([base_train, sampled_df], ignore_index=True)

    for language, target_count in neutral_language_targets.items():
        current_count = int(
            (
                (projected_train["label"].astype(str) == "neu")
                & (projected_train["final_lang"].astype(str) == language)
            ).sum()
        )
        need = max(int(target_count) - current_count, 0)
        if need <= 0:
            continue
        language_pool = neutral_pool[neutral_pool["final_lang"].astype(str) == language].copy()
        if language_pool.empty:
            continue
        take = min(need, len(language_pool))
        sampled = language_pool.sample(n=take, random_state=args.seed + 17)
        neutral_additions.append(sampled)
        sampled_keys.update(sampled["review_key"].astype(str).tolist())
        neutral_pool = neutral_pool[~neutral_pool["review_key"].astype(str).isin(sampled_keys)].copy()
        projected_train = pd.concat([projected_train, sampled], ignore_index=True)

    current_neutral_total = int((projected_train["label"].astype(str) == "neu").sum())
    remaining_neutral_need = max(int(args.neutral_target) - current_neutral_total, 0)
    if remaining_neutral_need > 0 and not neutral_pool.empty:
        take = min(remaining_neutral_need, len(neutral_pool))
        # Prefer non-English neutral rows first, then fall back to English because the
        # supplemental pool is overwhelmingly English.
        neutral_pool = neutral_pool.assign(
            neutral_priority=neutral_pool["final_lang"].astype(str).map(
                lambda value: 0 if value in {"mixed", "ms", "zh"} else 1
            )
        )
        sampled = (
            neutral_pool.sort_values(["neutral_priority", "final_lang", "review_key"])
            .head(take)
            .drop(columns=["neutral_priority"], errors="ignore")
        )
        neutral_additions.append(sampled)
        sampled_keys.update(sampled["review_key"].astype(str).tolist())
        projected_train = pd.concat([projected_train, sampled], ignore_index=True)

    if neutral_additions:
        sampled_df = pd.concat([sampled_df] + neutral_additions, ignore_index=True)

    sampled_df = sampled_df.drop(columns=["review_key"], errors="ignore")
    balanced_train = pd.concat([base_train, sampled_df], ignore_index=True)

    save_table(balanced_train, PROCESSED_TRAIN_LANGUAGE_BALANCED_CSV, PROCESSED_TRAIN_LANGUAGE_BALANCED_PARQUET)
    audit_df = _sampling_audit(base_train, supplemental_pool, targets, sampled_df)
    audit_df.to_csv(LANGUAGE_BALANCED_TRAIN_AUDIT_CSV, index=False)
    label_audit_df = _label_audit(base_train, sampled_df, balanced_train)

    manifest = {
        "base_train_rows": int(len(base_train)),
        "supplemental_pool_rows_after_dedup": int(len(supplemental_pool)),
        "sampled_rows": int(len(sampled_df)),
        "balanced_train_rows": int(len(balanced_train)),
        "targets": targets,
        "neutral_target": int(args.neutral_target),
        "neutral_language_targets": neutral_language_targets,
        "deduplication_scope": "Supplemental rows are removed if their normalized review key appears in train, validation, or test.",
        "kaggle_google_language_audit_path": str(KAGGLE_GOOGLE_LANGUAGE_AUDIT_CSV),
        "balanced_audit_path": str(LANGUAGE_BALANCED_TRAIN_AUDIT_CSV),
        "notes": "This file is training-only. Validation and test splits remain unchanged.",
    }
    LANGUAGE_BALANCED_TRAIN_MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Base train rows: {len(base_train)}")
    print(f"Supplemental pool after dedup: {len(supplemental_pool)}")
    print(f"Sampled rows added: {len(sampled_df)}")
    print(f"Balanced train rows: {len(balanced_train)}")
    if not audit_df.empty:
        print(audit_df.to_string(index=False))
    if not label_audit_df.empty:
        print(label_audit_df.to_string(index=False))
    print(f"Balanced train CSV: {PROCESSED_TRAIN_LANGUAGE_BALANCED_CSV}")
    print(f"Balanced audit CSV: {LANGUAGE_BALANCED_TRAIN_AUDIT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
