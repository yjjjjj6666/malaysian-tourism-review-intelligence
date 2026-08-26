#!/usr/bin/env python3
"""Build a leakage-safe Path A internal benchmark with locked Path B evaluation.

The unified split is assigned once at normalized-text level. Topic-model splits
then keep complaint rows only, while gate splits retain both complaint and
no-complaint rows. Path B remains evaluation-only and never affects splitting.
"""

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
PATH_A = ROOT / "data/path_a_final_20260806/language_verified_20260806/path_a_multilabel_gold_language_verified_2085.csv"
ROUND11_TOPIC = ROOT / "data/complaint_multilabel_round11_train_extension"
ROUND11_GATE = ROOT / "data/no_complaint_gate_round11"
PATH_B = ROOT / "data/path_b_public_heldout_20260806/final_gold_20260806/path_b_public_heldout_final_gold_789.csv"
OUTPUT = ROOT / "data/path_ab_expanded_benchmark_20260806"
TOPIC_DIR = OUTPUT / "topic_model"
GATE_DIR = OUTPUT / "gate_model"
SUPPLEMENTARY_DIR = OUTPUT / "supplementary"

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
PATH_A_COLUMNS = [f"final_ml_{label}" for label in LABELS]
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_SEED = 20260806
MALAY_SCREENING_WORDS = {
    "akan", "atas", "baik", "dan", "dengan", "diberikan", "hebat", "ini",
    "ingin", "juga", "kembali", "lagi", "makanan", "makanannya", "memang",
    "murah", "oleh", "pengalaman", "perkhidmatan", "sangat", "saya", "sedap",
    "segar", "sini", "suasana", "untuk", "yang",
}


def normalize_text(text: object, *, alnum_only: bool = False) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    if alnum_only:
        value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def text_digest(text: object, *, alnum_only: bool = False) -> str:
    value = normalize_text(text, alnum_only=alnum_only)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def truthy(value: object) -> bool:
    return str(value or "").strip().casefold() in {"1", "true", "yes", "y"}


def clean_language(value: object) -> str:
    language = str(value or "").strip().casefold()
    aliases = {"cn": "zh", "chinese": "zh", "malay": "ms", "english": "en"}
    return aliases.get(language, language or "unknown")


def resolve_language(value: object, text: object) -> tuple[str, str]:
    language = clean_language(value)
    if language != "unknown":
        return language, "source_or_human_verified_metadata"
    normalized = unicodedata.normalize("NFKC", str(text or "")).casefold()
    if re.search(r"[\uac00-\ud7af]", normalized):
        raise ValueError("Unexpected Korean-script row in trilingual benchmark")
    if len(re.findall(r"[\u3400-\u9fff]", normalized)) >= 2:
        return "zh", "legacy_missing_metadata_manual_rule_chinese_script"
    tokens = re.findall(r"[a-z]+", normalized)
    malay_hits = {token for token in tokens if token in MALAY_SCREENING_WORDS}
    if len(malay_hits) >= 2:
        return "ms", "legacy_missing_metadata_manual_rule_malay_lexicon"
    if tokens:
        return "en", "legacy_missing_metadata_manual_screening_english"
    raise ValueError("Unresolved language in legacy row")


def labels_from_row(row: pd.Series, columns: list[str]) -> list[int]:
    return [int(pd.to_numeric(pd.Series([row.get(column, 0)]), errors="coerce").fillna(0).iloc[0]) for column in columns]


def label_metadata(record: dict[str, object]) -> None:
    active = [label for label, column in zip(LABELS, ML_COLUMNS) if int(record[column]) == 1]
    record["primary_label"] = active[0] if active else ""
    record["secondary_topic_optional"] = active[1] if len(active) > 1 else "no_secondary"
    record["multi_label_set"] = ";".join(active)
    record["label_count"] = len(active)
    record["has_secondary_label"] = bool(len(active) > 1)


def historical_quality(row: pd.Series, split: str) -> int:
    if str(row.get("round11_training_update_source", "")).strip():
        return 90
    adjudication_text = " ".join(
        str(row.get(column, "") or "").casefold()
        for column in ["candidate_reason", "notes", "source_pool", "annotation_confidence"]
    )
    if "final adjudicated" in adjudication_text or "manual_final_adjudication" in adjudication_text:
        return 88
    for column, score in [
        ("round9_targeted_adjudicated", 85),
        ("round8_targeted_adjudicated", 80),
        ("round7_targeted_adjudicated", 75),
        ("round6_targeted_adjudicated", 70),
    ]:
        if truthy(row.get(column, "")):
            return score
    return {"test": 62, "val": 61, "train": 60}[split]


def make_topic_record(row: pd.Series, split: str, index: int) -> dict[str, object]:
    text = str(row.get("text", "")).strip()
    labels = labels_from_row(row, ML_COLUMNS)
    if not text or sum(labels) < 1:
        raise ValueError(f"Round 11 topic row has no text or topic label: {split}:{index}")
    language, language_resolution = resolve_language(
        row.get("lang_group_final", row.get("verified_lang", "")), text
    )
    record: dict[str, object] = {
        "source_record_id": f"round11_topic_{split}_{index}",
        "source_origin": f"round11_topic_{split}",
        "source_quality_rank": historical_quality(row, split),
        "text": text,
        "is_complaint": 1,
        "lang_group_final": language,
        "language_resolution": language_resolution,
        "domain": str(row.get("domain", "") or "unknown").strip().casefold(),
        "normalized_text_sha256": text_digest(text),
        "alnum_text_sha256": text_digest(text, alnum_only=True),
        "path_a_item_id": "",
        "historical_split": split,
    }
    for column, value in zip(ML_COLUMNS, labels):
        record[column] = value
    label_metadata(record)
    return record


def make_path_a_record(row: pd.Series) -> dict[str, object]:
    text = str(row["review_text"]).strip()
    labels = labels_from_row(row, PATH_A_COLUMNS)
    is_complaint = int(str(row["final_is_complaint"]).strip().casefold() == "yes")
    if not text or (is_complaint and sum(labels) < 1) or (not is_complaint and sum(labels) != 0):
        raise ValueError(f"Invalid Path A complaint/topic logic for {row['path_a_item_id']}")
    language, language_resolution = resolve_language(row["final_language_verified"], text)
    record: dict[str, object] = {
        "source_record_id": str(row["path_a_item_id"]),
        "source_origin": "path_a_three_rater_gold",
        "source_quality_rank": 100,
        "text": text,
        "is_complaint": is_complaint,
        "lang_group_final": language,
        "language_resolution": language_resolution,
        "domain": str(row.get("domain", "") or "unknown").strip().casefold(),
        "normalized_text_sha256": text_digest(text),
        "alnum_text_sha256": text_digest(text, alnum_only=True),
        "path_a_item_id": str(row["path_a_item_id"]),
        "historical_split": "",
    }
    for column, value in zip(ML_COLUMNS, labels):
        record[column] = value
    label_metadata(record)
    return record


def same_labels(left: dict[str, object], right: dict[str, object]) -> bool:
    return all(int(left[column]) == int(right[column]) for column in ML_COLUMNS)


def same_decision(left: dict[str, object], right: dict[str, object]) -> bool:
    return int(left["is_complaint"]) == int(right["is_complaint"]) and same_labels(left, right)


def deduplicate_alnum(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    records = frame.to_dict(orient="records")
    grouped: dict[str, list[dict[str, object]]] = {}
    for record in records:
        grouped.setdefault(str(record["alnum_text_sha256"]), []).append(record)
    selected: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    for digest, group in grouped.items():
        ordered = sorted(group, key=lambda item: (-int(item["source_quality_rank"]), str(item["source_record_id"])))
        chosen = ordered[0]
        if len(ordered) > 1:
            top_rank = int(chosen["source_quality_rank"])
            top = [item for item in ordered if int(item["source_quality_rank"]) == top_rank]
            if any(not same_decision(chosen, other) for other in top[1:]):
                raise ValueError(
                    "Unresolved punctuation-insensitive duplicate conflict for "
                    f"{digest}: {[item['source_record_id'] for item in top]}"
                )
            events.append(
                {
                    "alnum_text_sha256": digest,
                    "status": "punctuation_insensitive_duplicate_collapsed",
                    "selected_source_id": chosen["source_record_id"],
                    "selected_decision": f"{chosen['is_complaint']}:{chosen['multi_label_set']}",
                    "source_ids": ";".join(str(item["source_record_id"]) for item in ordered),
                    "decisions": ";;".join(
                        f"{item['is_complaint']}:{item['multi_label_set']}" for item in ordered
                    ),
                }
            )
        selected.append(chosen)
    return pd.DataFrame(selected), events


def resolve_historical_topic(
    records: list[dict[str, object]], path_a_hashes: set[str]
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for record in records:
        grouped.setdefault(str(record["normalized_text_sha256"]), []).append(record)
    resolved: dict[str, dict[str, object]] = {}
    conflicts: list[dict[str, object]] = []
    for digest, group in grouped.items():
        if digest in path_a_hashes:
            continue
        ordered = sorted(group, key=lambda item: (-int(item["source_quality_rank"]), str(item["source_record_id"])))
        chosen = ordered[0]
        if any(not same_labels(chosen, other) for other in ordered[1:]):
            top_rank = int(chosen["source_quality_rank"])
            top = [item for item in ordered if int(item["source_quality_rank"]) == top_rank]
            if any(not same_labels(chosen, other) for other in top[1:]):
                conflicts.append(
                    {
                        "normalized_text_sha256": digest,
                        "status": "unresolved_equal_rank_conflict",
                        "source_ids": ";".join(str(item["source_record_id"]) for item in ordered),
                        "label_sets": ";;".join(str(item["multi_label_set"]) for item in ordered),
                    }
                )
                continue
            conflicts.append(
                {
                    "normalized_text_sha256": digest,
                    "status": "resolved_by_higher_quality_rank",
                    "selected_source_id": chosen["source_record_id"],
                    "selected_label_set": chosen["multi_label_set"],
                    "source_ids": ";".join(str(item["source_record_id"]) for item in ordered),
                    "label_sets": ";;".join(str(item["multi_label_set"]) for item in ordered),
                }
            )
        resolved[digest] = chosen
    return resolved, conflicts


def build_internal_master() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    path_a = pd.read_csv(PATH_A, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    path_a_records = [make_path_a_record(row) for _, row in path_a.iterrows()]
    path_a_by_hash = {str(row["normalized_text_sha256"]): row for row in path_a_records}
    if len(path_a_by_hash) != len(path_a_records):
        raise ValueError("Path A contains normalized-text duplicates")

    historical_records: list[dict[str, object]] = []
    historical_rows = 0
    for split in ["train", "val", "test"]:
        frame = pd.read_csv(ROUND11_TOPIC / f"{split}.csv", keep_default_na=False, encoding="utf-8-sig")
        historical_rows += len(frame)
        historical_records.extend(make_topic_record(row, split, index) for index, row in frame.iterrows())
    topic_by_hash, conflicts = resolve_historical_topic(historical_records, set(path_a_by_hash))
    unresolved = [row for row in conflicts if row["status"].startswith("unresolved")]
    if unresolved:
        OUTPUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(conflicts).to_csv(OUTPUT / "unresolved_historical_topic_conflicts.csv", index=False, encoding="utf-8-sig")
        raise ValueError(f"Unresolved historical topic conflicts: {len(unresolved)}")

    path_a_overrides = 0
    path_a_removed_historical_complaints = 0
    for digest, record in path_a_by_hash.items():
        if digest in {str(item["normalized_text_sha256"]) for item in historical_records}:
            path_a_overrides += 1
        if int(record["is_complaint"]) == 1:
            topic_by_hash[digest] = record
        elif digest in topic_by_hash:
            del topic_by_hash[digest]
            path_a_removed_historical_complaints += 1

    path_a_negatives = {
        digest: record for digest, record in path_a_by_hash.items() if int(record["is_complaint"]) == 0
    }
    gate_negative_candidates: dict[str, dict[str, object]] = {}
    for split in ["train", "val", "test"]:
        frame = pd.read_csv(ROUND11_GATE / f"{split}.csv", keep_default_na=False, encoding="utf-8-sig")
        frame["is_complaint"] = pd.to_numeric(frame["is_complaint"], errors="coerce").fillna(0).astype(int)
        for index, row in frame.loc[frame["is_complaint"].eq(0)].iterrows():
            text = str(row["text"]).strip()
            digest = text_digest(text)
            if digest in path_a_by_hash:
                continue
            language, language_resolution = resolve_language(row.get("lang_group_final", ""), text)
            record: dict[str, object] = {
                "source_record_id": str(row.get("gate_row_id", f"round11_gate_{split}_{index}")),
                "source_origin": f"round11_gate_negative_{split}",
                "source_quality_rank": 88,
                "text": text,
                "is_complaint": 0,
                "lang_group_final": language,
                "language_resolution": language_resolution,
                "domain": str(row.get("domain", "") or "unknown").strip().casefold(),
                "normalized_text_sha256": digest,
                "alnum_text_sha256": text_digest(text, alnum_only=True),
                "path_a_item_id": "",
                "historical_split": split,
            }
            for column in ML_COLUMNS:
                record[column] = 0
            label_metadata(record)
            gate_negative_candidates.setdefault(digest, record)

    gate_negative_topic_overrides = 0
    for digest in gate_negative_candidates:
        if digest in topic_by_hash:
            del topic_by_hash[digest]
            gate_negative_topic_overrides += 1

    topic = pd.DataFrame(list(topic_by_hash.values()))
    negatives = pd.DataFrame(list(path_a_negatives.values()) + list(gate_negative_candidates.values()))
    gate = pd.concat([topic, negatives], ignore_index=True, sort=False)
    gate, alnum_events = deduplicate_alnum(gate)
    topic = gate.loc[gate["is_complaint"].eq(1)].copy().reset_index(drop=True)
    if topic.empty or gate.empty:
        raise ValueError("Internal master is unexpectedly empty")
    if topic["normalized_text_sha256"].duplicated().any() or gate["normalized_text_sha256"].duplicated().any():
        raise ValueError("Duplicate normalized texts remain in internal master")
    if (topic[ML_COLUMNS].astype(int).sum(axis=1) < 1).any():
        raise ValueError("Topic master contains a row without a topic")
    if not (gate.loc[gate["is_complaint"].eq(0), ML_COLUMNS].astype(int).sum(axis=1) == 0).all():
        raise ValueError("Gate negative has a complaint topic")

    conflict_frame = pd.DataFrame(conflicts + alnum_events)
    summary = {
        "historical_topic_rows_loaded": int(historical_rows),
        "path_a_rows_loaded": int(len(path_a)),
        "path_a_overlapping_historical_rows": int(path_a_overrides),
        "path_a_no_complaint_rows_removing_historical_topic_rows": int(path_a_removed_historical_complaints),
        "round11_gate_negative_rows_added": int(len(gate_negative_candidates)),
        "round11_gate_negatives_overriding_historical_topic_rows": int(gate_negative_topic_overrides),
        "resolved_historical_conflicts": int(len(conflict_frame)),
        "punctuation_insensitive_duplicates_collapsed": int(len(alnum_events)),
        "topic_master_rows": int(len(topic)),
        "gate_master_rows": int(len(gate)),
        "gate_complaint_rows": int(gate["is_complaint"].eq(1).sum()),
        "gate_no_complaint_rows": int(gate["is_complaint"].eq(0).sum()),
    }
    return topic, gate, {"summary": summary, "conflicts": conflict_frame}


def build_feature_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    features: list[tuple[str, np.ndarray]] = [
        ("state_complaint", frame["is_complaint"].eq(1).to_numpy(dtype=int)),
        ("state_no_complaint", frame["is_complaint"].eq(0).to_numpy(dtype=int)),
    ]
    for column in ML_COLUMNS:
        features.append((column, frame[column].astype(int).to_numpy()))
    for prefix, column in [("lang", "lang_group_final"), ("domain", "domain"), ("source", "source_origin")]:
        counts = frame[column].fillna("unknown").astype(str).value_counts()
        for value in sorted(counts[counts >= 3].index):
            features.append((f"{prefix}_{value}", frame[column].fillna("unknown").astype(str).eq(value).to_numpy(dtype=int)))
    complaint_mask = frame["is_complaint"].eq(1)
    language_values = frame["lang_group_final"].fillna("unknown").astype(str)
    for value in sorted(language_values[complaint_mask].value_counts().loc[lambda counts: counts >= 3].index):
        features.append(
            (
                f"complaint_lang_{value}",
                (complaint_mask & language_values.eq(value)).to_numpy(dtype=int),
            )
        )
    names = [name for name, _ in features]
    matrix = np.column_stack([values for _, values in features]).astype(int)
    return matrix, names


def iterative_assign(frame: pd.DataFrame) -> np.ndarray:
    matrix, _ = build_feature_matrix(frame)
    count = len(frame)
    target_sizes = np.array(
        [round(count * RATIOS["train"]), round(count * RATIOS["val"]), 0], dtype=int
    )
    target_sizes[2] = count - int(target_sizes[0]) - int(target_sizes[1])
    split_ratios = target_sizes / count
    desired = np.outer(split_ratios, matrix.sum(axis=0).astype(float))
    capacity = target_sizes.copy()
    assignment = np.full(count, -1, dtype=int)
    rng = np.random.default_rng(SPLIT_SEED)
    tie_break = rng.random(count)

    while (assignment < 0).any():
        remaining = np.where(assignment < 0)[0]
        label_counts = matrix[remaining].sum(axis=0)
        positive_labels = np.where(label_counts > 0)[0]
        if len(positive_labels) == 0:
            label = None
            candidates = remaining
        else:
            rare_count = label_counts[positive_labels].min()
            rare_labels = positive_labels[label_counts[positive_labels] == rare_count]
            label = int(rare_labels[0])
            candidates = remaining[matrix[remaining, label] == 1]
        ordered = sorted(
            candidates.tolist(),
            key=lambda index: (-int(matrix[index].sum()), float(tie_break[index])),
        )
        for index in ordered:
            if assignment[index] >= 0:
                continue
            active = np.where(matrix[index] == 1)[0]
            available = np.where(capacity > 0)[0]
            if len(available) == 0:
                raise RuntimeError("No split capacity remains")
            scores = []
            for split_index in available:
                primary_need = (
                    max(0.0, float(desired[split_index, label])) if label is not None else 0.0
                )
                feature_need = (
                    float(np.maximum(desired[split_index, active], 0.0).sum())
                    if len(active)
                    else 0.0
                )
                size_need = float(capacity[split_index] / max(1, target_sizes[split_index]))
                scores.append((primary_need, feature_need, size_need, -split_index, split_index))
            chosen = max(scores)[4]
            assignment[index] = chosen
            capacity[chosen] -= 1
            desired[chosen] -= matrix[index]
    if capacity.sum() != 0:
        raise RuntimeError(f"Split capacity mismatch: {capacity.tolist()}")
    return assignment


def split_summary(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": int(len(frame)),
        "complaint_counts": frame["is_complaint"].value_counts().sort_index().to_dict(),
        "language_counts": frame["lang_group_final"].value_counts().sort_index().to_dict(),
        "domain_counts": frame["domain"].value_counts().sort_index().to_dict(),
        "label_counts": {label: int(frame[f"ml_{label}"].astype(int).sum()) for label in LABELS},
        "mean_label_count_all_rows": float(frame[ML_COLUMNS].astype(int).sum(axis=1).mean()),
    }


def build_path_b_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.read_csv(PATH_B, keep_default_na=False, encoding="utf-8-sig")
    rows: list[dict[str, object]] = []
    for index, row in source.iterrows():
        text = str(row["review_text"]).strip()
        is_complaint = int(str(row["final_is_complaint"]).strip().casefold() == "yes")
        language, language_resolution = resolve_language(row["final_language_verified"], text)
        record: dict[str, object] = {
            "row_num": index + 1,
            "public_id": row["public_id"],
            "source_record_id": row["public_id"],
            "source_origin": "path_b_locked_public_source_heldout",
            "text": text,
            "is_complaint": is_complaint,
            "lang_group_final": language,
            "language_resolution": language_resolution,
            "domain": "restaurant",
            "normalized_text_sha256": text_digest(text),
            "alnum_text_sha256": text_digest(text, alnum_only=True),
            "split_role": "evaluation_only_never_train_or_tune",
        }
        for label in LABELS:
            record[f"ml_{label}"] = int(row[f"final_ml_{label}"])
        label_metadata(record)
        if (is_complaint and record["label_count"] < 1) or (not is_complaint and record["label_count"] != 0):
            raise ValueError(f"Invalid Path B complaint/topic logic for {row['public_id']}")
        rows.append(record)
    full = pd.DataFrame(rows)
    complaints = full.loc[full["is_complaint"].eq(1)].copy().reset_index(drop=True)
    complaints["row_num"] = np.arange(1, len(complaints) + 1)
    return full, complaints


def add_row_numbers(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy().reset_index(drop=True)
    output.insert(0, "row_num", np.arange(1, len(output) + 1))
    return output


def overlap_count(left: pd.DataFrame, right: pd.DataFrame, column: str) -> int:
    return len(set(left[column].astype(str)) & set(right[column].astype(str)))


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    TOPIC_DIR.mkdir(parents=True, exist_ok=True)
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    SUPPLEMENTARY_DIR.mkdir(parents=True, exist_ok=True)

    topic_master, gate_master, build_details = build_internal_master()
    assignments = iterative_assign(gate_master)
    split_names = np.array(["train", "val", "test"])
    gate_master["split"] = split_names[assignments]

    path_b_full, path_b_complaints = build_path_b_frames()
    if overlap_count(gate_master, path_b_full, "normalized_text_sha256"):
        raise ValueError("Path B exact normalized leakage detected")
    if overlap_count(gate_master, path_b_full, "alnum_text_sha256"):
        raise ValueError("Path B punctuation-insensitive leakage detected")

    gate_master = gate_master.sort_values(["split", "normalized_text_sha256"]).reset_index(drop=True)
    gate_master.to_csv(OUTPUT / "internal_master_gold_with_split.csv", index=False, encoding="utf-8-sig")
    topic_hashes = set(topic_master["normalized_text_sha256"].astype(str))
    topic_with_split = gate_master.loc[gate_master["normalized_text_sha256"].isin(topic_hashes)].copy()
    topic_with_split = topic_with_split.loc[topic_with_split["is_complaint"].eq(1)].copy()

    split_reports: dict[str, object] = {}
    topic_reports: dict[str, object] = {}
    for split in ["train", "val", "test"]:
        gate_split = add_row_numbers(gate_master.loc[gate_master["split"].eq(split)].drop(columns=["split"]))
        topic_split = add_row_numbers(topic_with_split.loc[topic_with_split["split"].eq(split)].drop(columns=["split"]))
        gate_split.to_csv(GATE_DIR / f"{split}.csv", index=False, encoding="utf-8-sig")
        topic_split.to_csv(TOPIC_DIR / f"{split}.csv", index=False, encoding="utf-8-sig")
        split_reports[split] = split_summary(gate_split)
        topic_reports[split] = split_summary(topic_split)
        if len(topic_split) and (topic_split[ML_COLUMNS].astype(int).sum(axis=1) < 1).any():
            raise ValueError(f"Topic {split} contains a zero-label row")

    path_b_full.to_csv(GATE_DIR / "natural_audit.csv", index=False, encoding="utf-8-sig")
    path_b_complaints.to_csv(TOPIC_DIR / "natural_audit.csv", index=False, encoding="utf-8-sig")
    path_b_full.to_csv(TOPIC_DIR / "path_b_full_for_end_to_end.csv", index=False, encoding="utf-8-sig")
    path_b_complaints.to_csv(TOPIC_DIR / "path_b_complaint_only.csv", index=False, encoding="utf-8-sig")

    legacy_audit = pd.read_csv(ROUND11_TOPIC / "natural_audit.csv", keep_default_na=False, encoding="utf-8-sig")
    legacy_audit.to_csv(SUPPLEMENTARY_DIR / "legacy_round9_natural_audit.csv", index=False, encoding="utf-8-sig")

    internal_pairs = {}
    for first_index, first in enumerate(["train", "val", "test"]):
        first_frame = pd.read_csv(GATE_DIR / f"{first}.csv", keep_default_na=False, encoding="utf-8-sig")
        for second in ["train", "val", "test"][first_index + 1 :]:
            second_frame = pd.read_csv(GATE_DIR / f"{second}.csv", keep_default_na=False, encoding="utf-8-sig")
            internal_pairs[f"{first}__{second}_exact"] = overlap_count(first_frame, second_frame, "normalized_text_sha256")
            internal_pairs[f"{first}__{second}_alnum"] = overlap_count(first_frame, second_frame, "alnum_text_sha256")
    if any(internal_pairs.values()):
        raise ValueError(f"Cross-split leakage detected: {internal_pairs}")

    for split in ["val", "test"]:
        topic_split = pd.read_csv(TOPIC_DIR / f"{split}.csv")
        missing_labels = [label for label in LABELS if int(topic_split[f"ml_{label}"].sum()) == 0]
        if missing_labels:
            raise ValueError(f"Topic {split} is missing labels: {missing_labels}")
        gate_split = pd.read_csv(GATE_DIR / f"{split}.csv")
        if gate_split["is_complaint"].nunique() != 2:
            raise ValueError(f"Gate {split} does not contain both classes")

    if not build_details["conflicts"].empty:
        build_details["conflicts"].to_csv(
            OUTPUT / "historical_topic_conflicts_resolved_by_precedence.csv",
            index=False,
            encoding="utf-8-sig",
        )

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": "Path A expanded internal benchmark with locked Path B public held-out evaluation",
        "split_seed": SPLIT_SEED,
        "split_ratios": RATIOS,
        "label_order": LABELS,
        "source_precedence": [
            "Path A three-rater/adjudicated gold and language QA",
            "Round 11 targeted gate negative decisions",
            "Round 11/Round 9 adjudicated topic records",
            "Earlier historical topic records",
        ],
        "build": build_details["summary"],
        "gate_internal_splits": split_reports,
        "topic_internal_splits": topic_reports,
        "path_b_full": split_summary(path_b_full),
        "path_b_topic_complaints": split_summary(path_b_complaints),
        "leakage_audit": {
            "internal_cross_split": internal_pairs,
            "path_b_exact_overlap_with_internal": overlap_count(gate_master, path_b_full, "normalized_text_sha256"),
            "path_b_alnum_overlap_with_internal": overlap_count(gate_master, path_b_full, "alnum_text_sha256"),
            "status": "passed",
        },
        "usage_rules": {
            "path_b": "Evaluation only; never training, validation, threshold tuning, TAPT, or error-driven repair.",
            "topic_natural_audit": "Path B complaint-only rows for seven-topic model evaluation.",
            "gate_natural_audit": "All Path B rows for complaint-routing evaluation.",
            "end_to_end": "All Path B rows; combine gate and topic outputs after training.",
        },
        "source_hashes": {
            "path_a": file_sha256(PATH_A),
            "path_b": file_sha256(PATH_B),
        },
    }
    manifest_path = OUTPUT / "path_ab_expanded_benchmark_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report_lines = [
        "# Path A/B Expanded Benchmark Build Report",
        "",
        f"Date: {datetime.now().date().isoformat()}",
        "",
        "## Scientific roles",
        "",
        "- Path A contributes internal adjudicated training and controlled evaluation gold.",
        "- Path B is a locked same-domain public-source held-out test and remains evaluation-only.",
        "- The topic model trains only on complaint rows.",
        "- The binary gate trains on complaint and no-complaint rows.",
        "",
        "## Internal data",
        "",
        f"- Topic master rows: {len(topic_master):,}",
        f"- Gate master rows: {len(gate_master):,}",
        f"- Gate complaint rows: {int(gate_master['is_complaint'].eq(1).sum()):,}",
        f"- Gate no-complaint rows: {int(gate_master['is_complaint'].eq(0).sum()):,}",
        "",
        "## Locked public evaluation",
        "",
        f"- Path B full rows: {len(path_b_full):,}",
        f"- Path B complaint-only topic rows: {len(path_b_complaints):,}",
        "",
        "## Leakage audit",
        "",
        "- Internal train/validation/test exact and punctuation-insensitive overlap: 0.",
        "- Path B overlap with the rebuilt internal master: 0.",
        "",
        "## Reporting boundary",
        "",
        "Path B is not language-balanced and contains only one Chinese row. It supports a public-source same-domain robustness check, not a strong Chinese-only generalisation claim.",
        "",
    ]
    (OUTPUT / "PATH_AB_EXPANDED_BENCHMARK_BUILD_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
