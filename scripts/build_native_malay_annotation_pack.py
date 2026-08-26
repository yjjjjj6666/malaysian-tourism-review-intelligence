#!/usr/bin/env python3
"""Combine native Malay candidates and create blind annotation inputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GOOGLE_DIR = ROOT / "data/malay_expansion_2026/native_google_play_collection_20260806"
PUBLIC_DIR = ROOT / "data/malay_expansion_2026/native_public_collection_20260806"
TRANSLATION_PATH = (
    ROOT
    / "data/malay_expansion_2026/nllb_translation_draft_420_20260806/malay_translation_draft_420.csv"
)
OUTPUT_DIR = ROOT / "data/malay_expansion_2026/native_annotation_pack_20260806"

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
ANNOTATION_COLUMNS = [
    "language_verified",
    "is_complaint",
    *ML_COLUMNS,
    "needs_discussion",
    "annotation_complete",
    "annotator_notes",
]


def _load_google() -> pd.DataFrame:
    paths = [
        GOOGLE_DIR / "native_malay_google_play_training_candidates.csv",
        GOOGLE_DIR / "native_malay_google_play_permanent_heldout_candidates.csv",
    ]
    frames = [pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig") for path in paths]
    work = pd.concat(frames, ignore_index=True)
    work = work.rename(
        columns={
            "native_candidate_id": "candidate_id",
            "app_title": "source_name",
            "app_id": "source_identifier",
        }
    )
    work["source_kind"] = "google_play_app_review"
    work["city"] = "Malaysia locale"
    return work


def _load_public() -> pd.DataFrame:
    paths = [
        PUBLIC_DIR / "native_malay_training_candidates.csv",
        PUBLIC_DIR / "native_malay_permanent_heldout_candidates.csv",
    ]
    frames = [pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig") for path in paths]
    work = pd.concat(frames, ignore_index=True)
    work = work.rename(
        columns={
            "native_candidate_id": "candidate_id",
            "venue_name": "source_name",
            "venue_group": "source_group",
            "source_dataset_url": "source_url",
        }
    )
    work["source_identifier"] = work["source_name"]
    work["source_kind"] = "public_malaysia_restaurant_review"
    return work


def combine_candidates() -> pd.DataFrame:
    google = _load_google()
    public = _load_public()
    all_columns = sorted(set(google.columns) | set(public.columns))
    for frame in [google, public]:
        for column in all_columns:
            if column not in frame:
                frame[column] = ""
    combined = pd.concat([google[all_columns], public[all_columns]], ignore_index=True)
    if combined["candidate_id"].duplicated().any():
        raise ValueError("Candidate IDs are not unique")
    if combined["normalized_text_sha256"].duplicated().any():
        raise ValueError("Normalized review texts are not unique")

    train = combined[combined["candidate_role"].eq("training_candidate")]
    heldout = combined[combined["candidate_role"].eq("permanent_heldout_candidate")]
    if set(train["source_group"]) & set(heldout["source_group"]):
        raise ValueError("Source groups overlap between training and heldout candidates")
    if set(train["normalized_text_sha256"]) & set(heldout["normalized_text_sha256"]):
        raise ValueError("Text hashes overlap between training and heldout candidates")
    return combined


def blind_annotation_frame(combined: pd.DataFrame, seed: int) -> pd.DataFrame:
    keep = [
        "candidate_id",
        "platform",
        "source_kind",
        "source_name",
        "domain",
        "city",
        "review_date",
        "rating",
        "review_text",
        *ANNOTATION_COLUMNS,
    ]
    blind = combined[keep].copy()
    for column in ANNOTATION_COLUMNS:
        blind[column] = ""
    return blind.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def prepare_translation_review() -> pd.DataFrame:
    translation = pd.read_csv(TRANSLATION_PATH, keep_default_na=False, encoding="utf-8-sig")
    translation["source_text_length"] = translation["text"].astype(str).str.len()
    translation["draft_text_length"] = translation["machine_translation_malay"].astype(str).str.len()
    translation["draft_source_length_ratio"] = (
        translation["draft_text_length"]
        / translation["source_text_length"].replace(0, pd.NA)
    ).fillna(0.0)
    translation["translation_qa_flag"] = ""
    translation.loc[
        translation["draft_source_length_ratio"].lt(0.60), "translation_qa_flag"
    ] = "likely_truncated_or_incomplete"
    translation.loc[
        translation["draft_source_length_ratio"].between(0.60, 0.75, inclusive="left")
        & translation["translation_qa_flag"].eq(""),
        "translation_qa_flag",
    ] = "review_completeness_carefully"
    translation["human_corrected_malay"] = ""
    translation["translation_status"] = ""
    translation["meaning_preserved"] = ""
    translation["labels_preserved"] = ""
    translation["reviewer_notes"] = ""
    return translation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    combined = combine_candidates()
    annotator_a = blind_annotation_frame(combined, 202608061)
    annotator_b = blind_annotation_frame(combined, 202608062)
    translation = prepare_translation_review()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "internal_key": args.output_dir / "native_malay_internal_key.csv",
        "annotator_a": args.output_dir / "native_malay_blind_annotator_A.csv",
        "annotator_b": args.output_dir / "native_malay_blind_annotator_B.csv",
        "translation_review": args.output_dir / "malay_translation_420_human_review.csv",
    }
    combined.to_csv(paths["internal_key"], index=False, encoding="utf-8-sig")
    annotator_a.to_csv(paths["annotator_a"], index=False, encoding="utf-8-sig")
    annotator_b.to_csv(paths["annotator_b"], index=False, encoding="utf-8-sig")
    translation.to_csv(paths["translation_review"], index=False, encoding="utf-8-sig")

    train = combined[combined["candidate_role"].eq("training_candidate")]
    heldout = combined[combined["candidate_role"].eq("permanent_heldout_candidate")]
    report = {
        "native_candidates_total": int(len(combined)),
        "training_candidates": int(len(train)),
        "heldout_candidates": int(len(heldout)),
        "training_source_groups": int(train["source_group"].nunique()),
        "heldout_source_groups": int(heldout["source_group"].nunique()),
        "source_group_overlap": 0,
        "text_hash_overlap": 0,
        "platform_counts": Counter(combined["platform"]).most_common(),
        "role_counts": Counter(combined["candidate_role"]).most_common(),
        "translation_rows": int(len(translation)),
        "translation_likely_truncated": int(
            translation["translation_qa_flag"].eq("likely_truncated_or_incomplete").sum()
        ),
        "translation_review_completeness": int(
            translation["translation_qa_flag"].eq("review_completeness_carefully").sum()
        ),
        "annotation_policy": {
            "native": "two independent blind annotators; third adjudicator reviews conflicts",
            "heldout": "labels remain permanently excluded from training and model selection",
            "translation": "bilingual human acceptance/correction; accepted rows remain training-only",
        },
        "outputs": {key: str(path.relative_to(ROOT)) for key, path in paths.items()},
    }
    (args.output_dir / "native_malay_annotation_pack_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
