#!/usr/bin/env python3
"""Build leakage-safe native Malay review candidates from public Malaysia data."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from langdetect import DetectorFactory, LangDetectException, detect_langs


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data/external_sources/kaggle_malaysia_restaurant_review_datasets"
GOOGLE_PATH = SOURCE_DIR / "GoogleReview_data_cleaned.csv"
TRIPADVISOR_PATH = SOURCE_DIR / "TripAdvisor_data_cleaned.csv"
OUTPUT_DIR = ROOT / "data/malay_expansion_2026/native_public_collection_20260806"
DATASET_URL = "https://www.kaggle.com/datasets/choonkhonng/malaysia-restaurant-review-datasets"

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

MALAY_FUNCTION_WORDS = {
    "ada", "agak", "akan", "aku", "anda", "atau", "bagi", "bahawa", "baik", "belum",
    "boleh", "dah", "dalam", "dan", "dari", "daripada", "dengan", "dia", "kami", "kalau",
    "kerana", "kepada", "lagi", "macam", "memang", "mereka", "nak", "namun", "pada", "pun",
    "sahaja", "sangat", "saya", "sebab", "selepas", "semasa", "sudah", "tak", "tapi", "telah",
    "tidak", "untuk", "yang",
}

MALAY_DOMAIN_WORDS = {
    "aircond", "bayar", "berbaloi", "bilik", "harga", "hidangan", "kakitangan", "kedai", "kotor",
    "lambat", "layanan", "mahal", "makan", "makanan", "masin", "menu", "pelayan", "pekerja",
    "perkhidmatan", "pesan", "rosak", "servis", "tandas", "tempat", "tempahan", "tunggu",
}

NEGATIVE_CUES = {
    "bau", "bising", "buruk", "caj", "dingin", "gagal", "hambar", "kasar", "kecewa", "kecil",
    "kotor", "kurang", "lambat", "mahal", "masin", "mengecewakan", "penipu", "rosak", "salah",
    "sempit", "susah", "teruk", "tipu", "tunggu",
}

STRONG_MALAY_PHRASES = (
    "tak berbaloi",
    "tidak berbaloi",
    "tak puas hati",
    "tidak puas hati",
    "servis lambat",
    "layanan teruk",
    "makanan tak",
    "makanan tidak",
    "harga mahal",
    "terlalu mahal",
    "tempat kotor",
    "tandas kotor",
    "sangat kecewa",
    "lama menunggu",
)

INDONESIAN_RISK_WORDS = {
    "banget", "nggak", "gak", "pelayanannya", "makanannya", "tempatnya", "harganya", "enak",
    "murah", "sih", "udah",
}

DetectorFactory.seed = RANDOM_SEED


def normalize_text(value: object, *, alnum_only: bool = False) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    if alnum_only:
        text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def text_hash(value: object, *, alnum_only: bool = False) -> str:
    normalized = normalize_text(value, alnum_only=alnum_only)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def tokens(value: object) -> list[str]:
    return re.findall(r"[^\W\d_]+", normalize_text(value), flags=re.UNICODE)


def cue_scores(value: object) -> tuple[int, int, int, int, int]:
    normalized = normalize_text(value)
    token_set = set(tokens(normalized))
    function_score = len(token_set & MALAY_FUNCTION_WORDS)
    domain_score = len(token_set & MALAY_DOMAIN_WORDS)
    negative_score = len(token_set & NEGATIVE_CUES)
    phrase_score = sum(phrase in normalized for phrase in STRONG_MALAY_PHRASES)
    indonesian_score = len(token_set & INDONESIAN_RISK_WORDS)
    return function_score, domain_score, negative_score, phrase_score, indonesian_score


def detect_language(value: object) -> tuple[str, float]:
    text = normalize_text(value)
    if len(text) < 8:
        return "unknown", 0.0
    try:
        ranked = detect_langs(text)
    except LangDetectException:
        return "unknown", 0.0
    if not ranked:
        return "unknown", 0.0
    return str(ranked[0].lang), float(ranked[0].prob)


def _standardize_chunk(chunk: pd.DataFrame, platform: str, row_offset: int) -> pd.DataFrame:
    if platform == "google_reviews_public":
        frame = pd.DataFrame(
            {
                "source_row_number": range(row_offset + 2, row_offset + 2 + len(chunk)),
                "platform": platform,
                "venue_name": chunk["Restaurant"].fillna("").astype(str),
                "city": chunk["Location"].fillna("").astype(str),
                "review_date": "",
                "rating": pd.to_numeric(chunk["Rating"], errors="coerce"),
                "review_text": chunk["Review"].fillna("").astype(str),
            }
        )
    else:
        frame = pd.DataFrame(
            {
                "source_row_number": range(row_offset + 2, row_offset + 2 + len(chunk)),
                "platform": platform,
                "venue_name": chunk["Restaurant"].fillna("").astype(str),
                "city": chunk["Location"].fillna("").astype(str),
                "review_date": chunk["Dates"].fillna("").astype(str),
                "rating": pd.to_numeric(chunk["Rating"], errors="coerce"),
                "review_text": chunk["Review"].fillna("").astype(str),
            }
        )
    frame["domain"] = "restaurant"
    frame["source_dataset"] = "Malaysia Restaurant Review Datasets"
    frame["source_dataset_url"] = DATASET_URL
    return frame


def _prefilter(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["review_text"] = work["review_text"].map(normalize_text)
    work = work[
        work["rating"].between(1, 4, inclusive="both")
        & work["review_text"].str.len().between(15, 1600)
    ].copy()
    if work.empty:
        return work

    scores = work["review_text"].map(cue_scores)
    score_frame = pd.DataFrame(
        scores.tolist(),
        columns=[
            "malay_function_score",
            "malay_domain_score",
            "negative_cue_score",
            "strong_phrase_score",
            "indonesian_risk_score",
        ],
        index=work.index,
    )
    work = pd.concat([work, score_frame], axis=1)
    language_signal = (
        work["malay_function_score"].ge(2)
        | work["strong_phrase_score"].ge(1)
        | (work["malay_function_score"].ge(1) & work["malay_domain_score"].ge(2))
    )
    complaint_signal = work["rating"].le(3) | work["negative_cue_score"].ge(2)
    work = work[language_signal & complaint_signal].copy()
    if work.empty:
        return work

    detected = work["review_text"].map(detect_language)
    work[["auto_language", "auto_language_probability"]] = pd.DataFrame(
        detected.tolist(), index=work.index
    )
    keep = (
        work["auto_language"].isin(["id", "ms"])
        | work["malay_function_score"].ge(3)
        | work["strong_phrase_score"].ge(1)
    )
    return work[keep].copy()


def load_public_candidates() -> pd.DataFrame:
    sources = [
        (GOOGLE_PATH, "google_reviews_public"),
        (TRIPADVISOR_PATH, "tripadvisor_public"),
    ]
    frames: list[pd.DataFrame] = []
    for path, platform in sources:
        if not path.exists():
            raise FileNotFoundError(path)
        row_offset = 0
        for chunk in pd.read_csv(path, chunksize=50_000, low_memory=False):
            standardized = _standardize_chunk(chunk, platform, row_offset)
            selected = _prefilter(standardized)
            if not selected.empty:
                frames.append(selected)
            row_offset += len(chunk)
    if not frames:
        raise ValueError("No Malay candidates passed the public-source prefilter")
    return pd.concat(frames, ignore_index=True)


def _add_frame_hashes(path: Path, exact: set[str], alnum: set[str]) -> int:
    try:
        frame = pd.read_csv(path, low_memory=False)
    except Exception:
        return 0
    text_column = next((column for column in ["text", "review_text"] if column in frame), None)
    if not text_column:
        return 0
    values = frame[text_column].dropna().astype(str)
    exact.update(values.map(text_hash))
    alnum.update(values.map(lambda value: text_hash(value, alnum_only=True)))
    return len(values)


def load_exclusion_hashes() -> tuple[set[str], set[str], dict[str, int]]:
    exact: set[str] = set()
    alnum: set[str] = set()
    counts: dict[str, int] = {}

    csv_paths = list((ROOT / "data/path_ab_expanded_benchmark_20260806").rglob("*.csv"))
    csv_paths.extend(
        [
            ROOT / "data/gold_expansion_2026/gold_expansion_annotation_worksheet_v1.csv",
            ROOT / "data/malay_expansion_2026/local_malay_related_training_candidates.csv",
            ROOT / "data/new_audit_like_2026/candidates/google_play_new_audit_like_candidates.csv",
            ROOT / "data/new_audit_like_2026/raw/google_play_new_audit_like_raw.csv",
        ]
    )
    for path in csv_paths:
        if not path.exists():
            continue
        counts[str(path.relative_to(ROOT))] = _add_frame_hashes(path, exact, alnum)

    tapt_path = ROOT / "data/tapt_corpus.txt"
    if tapt_path.exists():
        tapt_rows = 0
        with tapt_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                exact.add(text_hash(text))
                alnum.add(text_hash(text, alnum_only=True))
                tapt_rows += 1
        counts[str(tapt_path.relative_to(ROOT))] = tapt_rows
    return exact, alnum, counts


def assign_candidate_roles(
    frame: pd.DataFrame,
    train_target: int,
    heldout_target: int,
    max_per_venue: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = frame.copy()
    work["venue_group"] = (
        work["platform"].astype(str)
        + "|"
        + work["venue_name"].map(normalize_text)
        + "|"
        + work["city"].map(normalize_text)
    )
    work["quality_score"] = (
        4 * work["strong_phrase_score"]
        + 2 * work["malay_function_score"]
        + work["malay_domain_score"]
        + work["negative_cue_score"]
        + (5 - work["rating"].clip(1, 4))
    )
    work = work.sort_values(
        ["venue_group", "quality_score", "rating", "auto_language_probability", "review_text"],
        ascending=[True, False, True, False, True],
        kind="stable",
    )
    work = work.groupby("venue_group", group_keys=False).head(max_per_venue).reset_index(drop=True)

    group_sizes = work.groupby(["platform", "venue_group"]).size().reset_index(name="rows")
    heldout_groups: set[str] = set()
    total_rows = len(work)
    desired_heldout = min(heldout_target, max(1, total_rows // 3))
    for platform, platform_groups in group_sizes.groupby("platform", sort=True):
        platform_rows = int(platform_groups["rows"].sum())
        platform_target = max(1, round(desired_heldout * platform_rows / total_rows))
        ordered = platform_groups.copy()
        ordered["group_order"] = ordered["venue_group"].map(
            lambda value: hashlib.sha256(f"{RANDOM_SEED}|{value}".encode("utf-8")).hexdigest()
        )
        accumulated = 0
        for _, row in ordered.sort_values("group_order").iterrows():
            if accumulated >= platform_target:
                break
            heldout_groups.add(str(row["venue_group"]))
            accumulated += int(row["rows"])

    heldout = work[work["venue_group"].isin(heldout_groups)].copy()
    train = work[~work["venue_group"].isin(heldout_groups)].copy()
    sort_columns = ["quality_score", "rating", "auto_language_probability", "review_text"]
    train = train.sort_values(sort_columns, ascending=[False, True, False, True]).head(train_target)
    heldout = heldout.sort_values(sort_columns, ascending=[False, True, False, True]).head(heldout_target)
    return train.reset_index(drop=True), heldout.reset_index(drop=True)


def annotation_frame(frame: pd.DataFrame, role: str, prefix: str) -> pd.DataFrame:
    output = frame.copy()
    output.insert(0, "native_candidate_id", [f"{prefix}_{index:04d}" for index in range(1, len(output) + 1)])
    output.insert(1, "candidate_role", role)
    output["language_risk"] = ""
    output.loc[output["indonesian_risk_score"].gt(0), "language_risk"] = "possible_indonesian"
    output.loc[
        output["malay_function_score"].lt(3) & output["language_risk"].eq(""),
        "language_risk",
    ] = "possible_code_mixed_or_short"
    output["language_verified"] = ""
    output["is_complaint"] = ""
    for column in ML_COLUMNS:
        output[column] = ""
    output["needs_discussion"] = ""
    output["annotation_complete"] = ""
    output["annotator_notes"] = ""
    output["heldout_lock"] = "yes" if role == "permanent_heldout_candidate" else "no"
    keep = [
        "native_candidate_id",
        "candidate_role",
        "platform",
        "source_dataset",
        "source_dataset_url",
        "source_row_number",
        "venue_group",
        "venue_name",
        "city",
        "domain",
        "review_date",
        "rating",
        "review_text",
        "normalized_text_sha256",
        "alnum_text_sha256",
        "auto_language",
        "auto_language_probability",
        "malay_function_score",
        "malay_domain_score",
        "negative_cue_score",
        "strong_phrase_score",
        "indonesian_risk_score",
        "language_risk",
        "language_verified",
        "is_complaint",
        *ML_COLUMNS,
        "needs_discussion",
        "annotation_complete",
        "annotator_notes",
        "heldout_lock",
    ]
    return output[keep]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--train-target", type=int, default=700)
    parser.add_argument("--heldout-target", type=int, default=260)
    parser.add_argument("--max-per-venue", type=int, default=15)
    args = parser.parse_args(argv)

    candidates = load_public_candidates()
    candidates["normalized_text_sha256"] = candidates["review_text"].map(text_hash)
    candidates["alnum_text_sha256"] = candidates["review_text"].map(
        lambda value: text_hash(value, alnum_only=True)
    )
    before_dedupe = len(candidates)
    candidates = candidates.drop_duplicates("alnum_text_sha256", keep="first").copy()

    exact_exclusions, alnum_exclusions, exclusion_counts = load_exclusion_hashes()
    before_exclusion = len(candidates)
    candidates = candidates[
        ~candidates["normalized_text_sha256"].isin(exact_exclusions)
        & ~candidates["alnum_text_sha256"].isin(alnum_exclusions)
    ].copy()

    train, heldout = assign_candidate_roles(
        candidates,
        train_target=args.train_target,
        heldout_target=args.heldout_target,
        max_per_venue=args.max_per_venue,
    )
    train_output = annotation_frame(train, "training_candidate", "mstrain")
    heldout_output = annotation_frame(heldout, "permanent_heldout_candidate", "mshold")

    train_groups = set(train_output["venue_group"])
    heldout_groups = set(heldout_output["venue_group"])
    if train_groups & heldout_groups:
        raise AssertionError("Venue groups overlap between train and heldout candidates")
    if set(train_output["normalized_text_sha256"]) & set(heldout_output["normalized_text_sha256"]):
        raise AssertionError("Text hashes overlap between train and heldout candidates")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "native_malay_training_candidates.csv"
    heldout_path = args.output_dir / "native_malay_permanent_heldout_candidates.csv"
    train_output.to_csv(train_path, index=False, encoding="utf-8-sig")
    heldout_output.to_csv(heldout_path, index=False, encoding="utf-8-sig")

    report = {
        "created_for": "native Malay complaint annotation; candidates are not gold until human verification",
        "source_dataset_url": DATASET_URL,
        "prefilter_candidates": int(before_dedupe),
        "after_normalized_dedupe": int(before_exclusion),
        "after_exclusion": int(len(candidates)),
        "removed_by_exclusion": int(before_exclusion - len(candidates)),
        "training_candidates": int(len(train_output)),
        "heldout_candidates": int(len(heldout_output)),
        "training_venue_groups": int(train_output["venue_group"].nunique()),
        "heldout_venue_groups": int(heldout_output["venue_group"].nunique()),
        "venue_group_overlap": 0,
        "text_hash_overlap": 0,
        "platform_counts_train": Counter(train_output["platform"]).most_common(),
        "platform_counts_heldout": Counter(heldout_output["platform"]).most_common(),
        "rating_counts_train": Counter(train_output["rating"].astype(str)).most_common(),
        "rating_counts_heldout": Counter(heldout_output["rating"].astype(str)).most_common(),
        "exclusion_source_rows": exclusion_counts,
        "rules": [
            "heldout role and venue groups were assigned before annotation",
            "all translated rows are excluded from heldout by design",
            "language_verified and topic labels require human annotation",
            "permanent heldout labels must never be used for training, threshold tuning, or model selection",
        ],
    }
    (args.output_dir / "native_malay_candidate_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
