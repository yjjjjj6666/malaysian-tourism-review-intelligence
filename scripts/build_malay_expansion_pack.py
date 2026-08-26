#!/usr/bin/env python3
"""Build leakage-safe Malay expansion inputs without changing frozen gold data."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "data/path_ab_expanded_benchmark_20260806"
INTERNAL_MASTER = BENCHMARK_DIR / "internal_master_gold_with_split.csv"
PATH_B_FULL = BENCHMARK_DIR / "topic_model/path_b_full_for_end_to_end.csv"
TIER1_TRAIN = ROOT / "data/final/tier1_train.parquet"
OUTPUT_DIR = ROOT / "data/malay_expansion_2026"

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
RANDOM_SEED = 20260806
TRANSLATION_ROWS = 420
MIN_TRANSLATION_SUPPORT = 60


def normalize_text(value: object, *, alnum_only: bool = False) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    if alnum_only:
        text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def text_hash(value: object, *, alnum_only: bool = False) -> str:
    return hashlib.sha256(normalize_text(value, alnum_only=alnum_only).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_set(row: pd.Series) -> str:
    return ";".join(label for label, column in zip(LABELS, ML_COLUMNS) if int(row[column]) == 1)


def build_ms_related_qa(internal: pd.DataFrame) -> pd.DataFrame:
    qa = internal[internal["lang_group_final"].astype(str).eq("ms_related")].copy()
    if len(qa) != 179:
        raise ValueError(f"Expected 179 ms_related rows, found {len(qa)}")
    qa = qa.sort_values(["split", "source_origin", "source_record_id"]).reset_index(drop=True)
    qa.insert(0, "qa_id", [f"msqa_{index:04d}" for index in range(1, len(qa) + 1)])
    qa["language_verified"] = ""
    qa["include_in_target_languages"] = ""
    qa["review_complete"] = ""
    qa["reviewer_notes"] = ""
    keep = [
        "qa_id",
        "source_record_id",
        "split",
        "text",
        "source_origin",
        "domain",
        "lang_group_final",
        "normalized_text_sha256",
        "alnum_text_sha256",
        "language_verified",
        "include_in_target_languages",
        "review_complete",
        "reviewer_notes",
    ]
    return qa[keep]


def select_translation_sources(internal: pd.DataFrame) -> pd.DataFrame:
    candidates = internal[
        internal["split"].astype(str).eq("train")
        & internal["lang_group_final"].astype(str).eq("en")
        & internal["is_complaint"].astype(int).eq(1)
    ].copy()
    candidates = candidates[
        candidates["text"].astype(str).str.len().between(20, 1400)
    ].reset_index(drop=True)
    for column in ML_COLUMNS:
        candidates[column] = pd.to_numeric(candidates[column], errors="raise").astype(int)

    selected: list[int] = []
    selected_set: set[int] = set()
    support = Counter({label: 0 for label in LABELS})
    rng = np.random.default_rng(RANDOM_SEED)
    tie_break = {index: float(rng.random()) for index in candidates.index}

    while min(support.values()) < MIN_TRANSLATION_SUPPORT:
        deficits = {label: max(0, MIN_TRANSLATION_SUPPORT - support[label]) for label in LABELS}
        best_index = None
        best_score = None
        for index, row in candidates.iterrows():
            if index in selected_set:
                continue
            active = [label for label, column in zip(LABELS, ML_COLUMNS) if int(row[column]) == 1]
            score = sum(deficits[label] for label in active) + 0.15 * len(active) + tie_break[index] * 1e-4
            if best_score is None or score > best_score:
                best_score = score
                best_index = int(index)
        if best_index is None or not best_score or best_score <= 0:
            raise ValueError(f"Could not meet translation support target: {dict(support)}")
        selected.append(best_index)
        selected_set.add(best_index)
        row = candidates.loc[best_index]
        for label, column in zip(LABELS, ML_COLUMNS):
            support[label] += int(row[column])

    remaining = candidates.loc[~candidates.index.isin(selected)].copy()
    remaining["_weight"] = remaining[ML_COLUMNS].sum(axis=1).clip(lower=1)
    remaining["_domain_weight"] = remaining["domain"].map(
        {"hotel": 1.3, "attraction": 1.4, "restaurant": 1.0}
    ).fillna(1.0)
    remaining["_weight"] = remaining["_weight"] * remaining["_domain_weight"]
    fill_count = TRANSLATION_ROWS - len(selected)
    if fill_count < 0:
        raise ValueError(f"Quota selection already exceeds {TRANSLATION_ROWS} rows")
    if fill_count:
        fill = remaining.sample(
            n=fill_count,
            random_state=RANDOM_SEED,
            weights=remaining["_weight"],
            replace=False,
        ).index.tolist()
        selected.extend(int(index) for index in fill)

    output = candidates.loc[selected].copy().reset_index(drop=True)
    output.insert(0, "translation_id", [f"mstr_{index:04d}" for index in range(1, len(output) + 1)])
    output["source_language"] = "en"
    output["target_language"] = "ms"
    output["source_label_set"] = output.apply(label_set, axis=1)
    output["machine_translation_malay"] = ""
    output["human_corrected_malay"] = ""
    output["translation_status"] = ""
    output["meaning_preserved"] = ""
    output["labels_preserved"] = ""
    output["reviewer_notes"] = ""
    output["training_only"] = "yes"
    keep = [
        "translation_id",
        "source_record_id",
        "text",
        "source_language",
        "target_language",
        "domain",
        "source_label_set",
        *ML_COLUMNS,
        "machine_translation_malay",
        "human_corrected_malay",
        "translation_status",
        "meaning_preserved",
        "labels_preserved",
        "reviewer_notes",
        "training_only",
    ]
    return output[keep]


def build_local_candidates(internal: pd.DataFrame, path_b: pd.DataFrame) -> pd.DataFrame:
    tier1 = pd.read_parquet(TIER1_TRAIN)
    work = tier1[
        tier1["detected_lang"].astype(str).eq("ms")
        & tier1["detected_lang_v2"].astype(str).isin(["ms", "code_switched"])
    ].copy()
    work["rating_norm"] = pd.to_numeric(work["rating_norm"], errors="coerce")
    work = work[
        work["rating_norm"].le(4.0)
        & work["text"].astype(str).str.len().ge(15)
    ].copy()
    work["normalized_text_sha256"] = work["text"].map(text_hash)
    work["alnum_text_sha256"] = work["text"].map(lambda value: text_hash(value, alnum_only=True))
    exact_exclusions = set(internal["normalized_text_sha256"]) | set(path_b["normalized_text_sha256"])
    alnum_exclusions = set(internal["alnum_text_sha256"]) | set(path_b["alnum_text_sha256"])
    work = work[
        ~work["normalized_text_sha256"].isin(exact_exclusions)
        & ~work["alnum_text_sha256"].isin(alnum_exclusions)
    ].drop_duplicates("alnum_text_sha256")
    work = work.sort_values(["rating_norm", "domain", "source", "text"]).reset_index(drop=True)
    work.insert(0, "candidate_id", [f"mslocal_{index:04d}" for index in range(1, len(work) + 1)])
    work["language_verified"] = ""
    work["is_complaint"] = ""
    for column in ML_COLUMNS:
        work[column] = ""
    work["needs_discussion"] = ""
    work["review_complete"] = ""
    work["annotator_notes"] = ""
    keep = [
        "candidate_id",
        "text",
        "rating_norm",
        "source",
        "domain",
        "item_name",
        "city",
        "normalized_text_sha256",
        "alnum_text_sha256",
        "language_verified",
        "is_complaint",
        *ML_COLUMNS,
        "needs_discussion",
        "review_complete",
        "annotator_notes",
    ]
    return work[keep]


def build_native_collection_template(rows: int = 500) -> pd.DataFrame:
    output = pd.DataFrame({
        "native_id": [f"msnative_{index:04d}" for index in range(1, rows + 1)],
        "platform": [""] * rows,
        "source_url": [""] * rows,
        "venue_name": [""] * rows,
        "city": [""] * rows,
        "domain": [""] * rows,
        "review_date": [""] * rows,
        "rating": [""] * rows,
        "review_text": [""] * rows,
        "language_verified": [""] * rows,
        "is_complaint": [""] * rows,
    })
    for column in ML_COLUMNS:
        output[column] = ""
    output["needs_discussion"] = ""
    output["collection_complete"] = ""
    output["annotator_notes"] = ""
    return output


def main() -> int:
    for path in [INTERNAL_MASTER, PATH_B_FULL, TIER1_TRAIN]:
        if not path.exists():
            raise FileNotFoundError(path)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    internal = pd.read_csv(INTERNAL_MASTER, keep_default_na=False, encoding="utf-8-sig")
    path_b = pd.read_csv(PATH_B_FULL, keep_default_na=False, encoding="utf-8-sig")

    qa = build_ms_related_qa(internal)
    local = build_local_candidates(internal, path_b)
    translation = select_translation_sources(internal)
    native = build_native_collection_template()

    outputs = {
        "ms_related_language_qa": OUTPUT_DIR / "ms_related_language_qa_179.csv",
        "local_malay_related_candidates": OUTPUT_DIR / "local_malay_related_training_candidates.csv",
        "translation_source": OUTPUT_DIR / "malay_translation_source_420.csv",
        "native_collection_template": OUTPUT_DIR / "native_malay_collection_template_500.csv",
    }
    frames = {
        "ms_related_language_qa": qa,
        "local_malay_related_candidates": local,
        "translation_source": translation,
        "native_collection_template": native,
    }
    for key, path in outputs.items():
        frames[key].to_csv(path, index=False, encoding="utf-8-sig")
        (OUTPUT_DIR / f"{key}.json").write_text(
            json.dumps(frames[key].to_dict(orient="records"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    translation_support = {
        label: int(translation[column].astype(int).sum()) for label, column in zip(LABELS, ML_COLUMNS)
    }
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "Malay-language expansion inputs; frozen Path A/B gold is not modified",
        "counts": {
            "ms_related_language_qa": len(qa),
            "local_malay_related_candidates": len(local),
            "translation_source_training_only": len(translation),
            "native_collection_template_capacity": len(native),
        },
        "translation_label_support": translation_support,
        "leakage_rules": {
            "local_candidates_exact_or_alnum_overlap_with_internal_or_path_b": 0,
            "translation_sources": "Internal English training split only; translations must remain training-only",
            "native_collection": "Assign grouped source-disjoint splits later; locked test must never enter training, validation, threshold tuning, or TAPT",
        },
        "language_rules": {
            "ms": "Malay-dominant text",
            "mixed": "Meaningful Malay plus English or Chinese",
            "en": "English-dominant text with only names or isolated Malay words",
            "other": "Non-target language or unusable text",
            "do_not_merge": "Do not merge ms and mixed in primary per-language reporting",
        },
        "source_hashes": {
            "internal_master": file_sha256(INTERNAL_MASTER),
            "path_b_full": file_sha256(PATH_B_FULL),
            "tier1_train": file_sha256(TIER1_TRAIN),
        },
        "outputs": {key: str(path) for key, path in outputs.items()},
    }
    (OUTPUT_DIR / "malay_expansion_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
