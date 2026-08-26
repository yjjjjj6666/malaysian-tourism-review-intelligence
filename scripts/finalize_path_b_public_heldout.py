"""Freeze the final Path B public-source held-out gold dataset.

Path B is evaluation-only. It must never enter training, validation, TAPT,
threshold selection, or error-driven model repair.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "path_b_public_heldout_20260806"
PROCESSED = BASE / "processed_20260806"
RESIDUAL = BASE / "residual_qa_20260806"
OUTPUT = BASE / "final_gold_20260806"

PAIRED_PATH = PROCESSED / "path_b_paired_annotations.csv"
EXACT_PATH = PROCESSED / "path_b_exact_agreement_provisional_gold.csv"
CONFLICT_SOURCE_PATH = PROCESSED / "path_b_conflict_review_source.json"
ADJUDICATION_PATH = PROCESSED / "path_b_completed_232_extracted.json"
RESIDUAL_VALIDATION_PATH = RESIDUAL / "path_b_residual_qa_completed_validation.json"
CORE_EXCLUSIONS_PATH = BASE / "core_exclusions" / "path_b_core_exclusions_v2_1.csv"
LEAKAGE_EXCLUSIONS_PATH = BASE / "leakage_exclusions" / "path_b_leakage_exclusions_20260806.csv"
RETURNED_RESIDUAL_PATH = ROOT / "PATH_B_46_RESIDUAL_QA_FINAL_REVIEW.xlsx"
RETURNED_ADJUDICATION_PATH = ROOT / "PATH_B_232_CONFLICTS_FINAL_ADJUDICATION.xlsx"

FINAL_GOLD_PATH = OUTPUT / "path_b_public_heldout_final_gold_789.csv"
FINAL_EXCLUSIONS_PATH = OUTPUT / "path_b_public_heldout_final_exclusions_11.csv"
FINAL_MANIFEST_PATH = OUTPUT / "path_b_public_heldout_final_manifest.json"
FINAL_REPORT_PATH = OUTPUT / "PATH_B_PUBLIC_HELDOUT_FINAL_FREEZE_REPORT.md"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
TARGET_LANGUAGES = {"en", "ms", "zh", "mixed"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: object, *, alnum_only: bool = False) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    if alnum_only:
        value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def text_sha256(text: object, *, alnum_only: bool = False) -> str:
    return hashlib.sha256(normalize_text(text, alnum_only=alnum_only).encode("utf-8")).hexdigest()


def as_binary(value: object) -> int:
    if value in (0, "0"):
        return 0
    if value in (1, "1"):
        return 1
    raise ValueError(f"Expected binary value, found {value!r}")


def main() -> int:
    paired_rows = read_csv(PAIRED_PATH)
    exact_rows = read_csv(EXACT_PATH)
    conflict_source = json.loads(CONFLICT_SOURCE_PATH.read_text(encoding="utf-8"))
    completed = json.loads(ADJUDICATION_PATH.read_text(encoding="utf-8"))
    residual = json.loads(RESIDUAL_VALIDATION_PATH.read_text(encoding="utf-8"))
    core_exclusions = read_csv(CORE_EXCLUSIONS_PATH)
    leakage_exclusions = read_csv(LEAKAGE_EXCLUSIONS_PATH)

    if residual["validation_errors"]:
        raise ValueError(f"Residual QA has validation errors: {residual['validation_errors']}")
    if residual["immutable_changes"]:
        raise ValueError("Residual QA changed locked source fields")
    if completed["validation_errors"] or completed["immutable_changes"]:
        raise ValueError("Completed 232-row adjudication failed global validation")

    paired_by_id = {row["public_id"]: row for row in paired_rows}
    exact_by_id = {row["public_id"]: row for row in exact_rows}
    conflict_ids = {row["public_id"] for row in conflict_source}
    completed_by_id = {row["public_id"]: row for row in completed["rows"]}
    if len(paired_by_id) != 800:
        raise ValueError(f"Expected 800 paired rows, found {len(paired_by_id)}")
    if len(exact_by_id) != 565:
        raise ValueError(f"Expected 565 provisional exact rows, found {len(exact_by_id)}")
    if len(conflict_ids) != 226:
        raise ValueError(f"Expected 226 eligible conflict rows, found {len(conflict_ids)}")
    if set(exact_by_id) & conflict_ids:
        raise ValueError("Exact and conflict ID sets overlap")
    provisional_ids = set(exact_by_id) | conflict_ids
    if len(provisional_ids) != 791:
        raise ValueError(f"Expected 791 provisional core rows, found {len(provisional_ids)}")
    if not conflict_ids <= set(completed_by_id):
        raise ValueError("Completed adjudication is missing eligible conflict IDs")

    residual_included = {row["public_id"]: row for row in residual["included_rows"]}
    residual_excluded = {row["public_id"]: row for row in residual["excluded_rows"]}
    core_exclusion_by_id = {row["public_id"]: row for row in core_exclusions}
    leakage_exclusion_by_id = {row["public_id"]: row for row in leakage_exclusions}
    if set(core_exclusion_by_id) & set(residual_excluded):
        raise ValueError("Residual exclusion duplicates an earlier core exclusion")
    if (set(core_exclusion_by_id) | set(residual_excluded)) & set(leakage_exclusion_by_id):
        raise ValueError("Leakage exclusion duplicates an earlier exclusion")
    final_exclusion_ids = (
        set(core_exclusion_by_id) | set(residual_excluded) | set(leakage_exclusion_by_id)
    )
    if len(final_exclusion_ids) != 11:
        raise ValueError(f"Expected 11 final exclusions, found {len(final_exclusion_ids)}")

    decisions: dict[str, dict[str, object]] = {}
    for public_id, row in exact_by_id.items():
        decisions[public_id] = {
            "final_language_verified": row["final_language_verified"].strip().lower(),
            "final_is_complaint": row["final_is_complaint"].strip().lower(),
            **{f"final_ml_{label}": as_binary(row[f"final_ml_{label}"]) for label in LABELS},
            "resolution_method": row["resolution_method"],
            "adjudication_notes": "",
            "residual_qa_reviewed": "no",
            "residual_qa_notes": "",
        }
    for public_id in conflict_ids:
        row = completed_by_id[public_id]
        if row["extraction_validation_errors"]:
            raise ValueError(f"{public_id} has unresolved adjudication errors: {row['extraction_validation_errors']}")
        if row["review_complete"] != "yes":
            raise ValueError(f"{public_id} is not marked review_complete=yes")
        decisions[public_id] = {
            "final_language_verified": row["final_language_verified"],
            "final_is_complaint": row["final_is_complaint"],
            **{f"final_ml_{label}": as_binary(row[f"final_ml_{label}"]) for label in LABELS},
            "resolution_method": "third_adjudication",
            "adjudication_notes": row["adjudication_notes"],
            "residual_qa_reviewed": "no",
            "residual_qa_notes": "",
        }

    for public_id, qa_row in residual_included.items():
        if public_id not in decisions:
            raise ValueError(f"Residual QA included unknown core row {public_id}")
        decision = decisions[public_id]
        decision.update(
            {
                "final_language_verified": qa_row["final_language_verified"],
                "final_is_complaint": qa_row["final_is_complaint"],
                **{f"final_ml_{label}": as_binary(qa_row[f"final_ml_{label}"]) for label in LABELS},
                "resolution_method": f"{decision['resolution_method']}_residual_qa",
                "residual_qa_reviewed": "yes",
                "residual_qa_notes": qa_row["qa_notes"],
            }
        )

    for public_id in final_exclusion_ids:
        decisions.pop(public_id, None)
    final_ids = set(decisions)
    if len(final_ids) != 789:
        raise ValueError(f"Expected 789 final core rows, found {len(final_ids)}")
    if final_ids | final_exclusion_ids != set(paired_by_id):
        missing = set(paired_by_id) - (final_ids | final_exclusion_ids)
        unexpected = (final_ids | final_exclusion_ids) - set(paired_by_id)
        raise ValueError(f"800-row accounting failed; missing={sorted(missing)}, unexpected={sorted(unexpected)}")

    final_rows: list[dict[str, object]] = []
    errors: list[str] = []
    for public_id in sorted(final_ids):
        meta = paired_by_id[public_id]
        decision = decisions[public_id]
        language = str(decision["final_language_verified"]).strip().lower()
        complaint = str(decision["final_is_complaint"]).strip().lower()
        label_values = {label: as_binary(decision[f"final_ml_{label}"]) for label in LABELS}
        label_count = sum(label_values.values())
        if language not in TARGET_LANGUAGES:
            errors.append(f"{public_id}: invalid target language {language}")
        if complaint not in {"yes", "no"}:
            errors.append(f"{public_id}: invalid complaint state {complaint}")
        if complaint == "no" and label_count != 0:
            errors.append(f"{public_id}: no complaint but {label_count} labels")
        if complaint == "yes" and label_count < 1:
            errors.append(f"{public_id}: complaint yes but no labels")
        final_rows.append(
            {
                "public_id": public_id,
                "gx_id": meta["gx_id"],
                "platform": meta["platform"],
                "source_item": meta["source_item"],
                "location": meta["location"],
                "rating": meta["rating"],
                "lang_detected": meta["lang_detected"],
                "source_review_text_hash": meta["review_text_hash"],
                "normalized_text_sha256": text_sha256(meta["review_text"]),
                "alnum_text_sha256": text_sha256(meta["review_text"], alnum_only=True),
                "sampling_weight": meta["sampling_weight"],
                "split_role": "locked_public_source_same_domain_heldout_test",
                "selection_seed": meta["selection_seed"],
                "review_text": meta["review_text"],
                "final_language_verified": language,
                "final_is_complaint": complaint,
                **{f"final_ml_{label}": label_values[label] for label in LABELS},
                "final_label_count": label_count,
                "resolution_method": decision["resolution_method"],
                "adjudication_notes": decision["adjudication_notes"],
                "residual_qa_reviewed": decision["residual_qa_reviewed"],
                "residual_qa_notes": decision["residual_qa_notes"],
            }
        )
    if errors:
        raise ValueError("Final gold validation failed:\n" + "\n".join(errors))

    exact_hashes = [row["normalized_text_sha256"] for row in final_rows]
    alnum_hashes = [row["alnum_text_sha256"] for row in final_rows]
    if len(set(exact_hashes)) != len(exact_hashes):
        raise ValueError("Duplicate normalized text detected inside final core")
    if len(set(alnum_hashes)) != len(alnum_hashes):
        raise ValueError("Duplicate alphanumeric-normalized text detected inside final core")

    exclusion_rows: list[dict[str, object]] = []
    for public_id in sorted(final_exclusion_ids):
        meta = paired_by_id[public_id]
        if public_id in core_exclusion_by_id:
            item = core_exclusion_by_id[public_id]
            reason = item["exclusion_reason"]
            evidence = item["evidence"]
            stage = "codebook_v2_1_core_scope_review"
        elif public_id in residual_excluded:
            item = residual_excluded[public_id]
            reason = item["exclusion_reason"]
            evidence = item["qa_notes"]
            stage = "residual_qa_before_final_freeze"
        else:
            item = leakage_exclusion_by_id[public_id]
            reason = item["exclusion_reason"]
            evidence = item["evidence"]
            stage = "independent_cross_dataset_leakage_audit"
        exclusion_rows.append(
            {
                "public_id": public_id,
                "gx_id": meta["gx_id"],
                "platform": meta["platform"],
                "source_item": meta["source_item"],
                "location": meta["location"],
                "rating": meta["rating"],
                "lang_detected": meta["lang_detected"],
                "source_review_text_hash": meta["review_text_hash"],
                "normalized_text_sha256": text_sha256(meta["review_text"]),
                "review_text": meta["review_text"],
                "exclusion_reason": reason,
                "evidence": evidence,
                "exclusion_stage": stage,
            }
        )

    gold_fields = [
        "public_id", "gx_id", "platform", "source_item", "location", "rating",
        "lang_detected", "source_review_text_hash", "normalized_text_sha256",
        "alnum_text_sha256", "sampling_weight", "split_role", "selection_seed",
        "review_text", "final_language_verified", "final_is_complaint",
        *[f"final_ml_{label}" for label in LABELS], "final_label_count",
        "resolution_method", "adjudication_notes", "residual_qa_reviewed", "residual_qa_notes",
    ]
    exclusion_fields = [
        "public_id", "gx_id", "platform", "source_item", "location", "rating",
        "lang_detected", "source_review_text_hash", "normalized_text_sha256", "review_text",
        "exclusion_reason", "evidence", "exclusion_stage",
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(FINAL_GOLD_PATH, final_rows, gold_fields)
    write_csv(FINAL_EXCLUSIONS_PATH, exclusion_rows, exclusion_fields)

    language_counts = Counter(str(row["final_language_verified"]) for row in final_rows)
    complaint_counts = Counter(str(row["final_is_complaint"]) for row in final_rows)
    label_counts = {
        label: sum(int(row[f"final_ml_{label}"]) for row in final_rows) for label in LABELS
    }
    resolution_counts = Counter(str(row["resolution_method"]) for row in final_rows)
    exclusion_counts = Counter(str(row["exclusion_reason"]) for row in exclusion_rows)
    returned_hashes = {
        "completed_232_adjudication_sha256": sha256_file(RETURNED_ADJUDICATION_PATH),
        "completed_46_residual_qa_sha256": sha256_file(RETURNED_RESIDUAL_PATH),
    }
    manifest = {
        "dataset_name": "Path B public-source same-domain held-out test",
        "freeze_date": "2026-08-06",
        "selected_rows": 800,
        "final_core_rows": len(final_rows),
        "final_excluded_rows": len(exclusion_rows),
        "unique_public_ids": len(final_ids),
        "unique_normalized_texts": len(set(exact_hashes)),
        "unique_alnum_normalized_texts": len(set(alnum_hashes)),
        "language_counts": dict(sorted(language_counts.items())),
        "complaint_counts": dict(sorted(complaint_counts.items())),
        "label_counts": label_counts,
        "resolution_method_counts": dict(sorted(resolution_counts.items())),
        "exclusion_reason_counts": dict(sorted(exclusion_counts.items())),
        "residual_qa": {
            "reviewed_rows": residual["row_count"],
            "included_rows": residual["included_count"],
            "excluded_rows": residual["excluded_count"],
            "changed_rows": residual["changed_row_count"],
        },
        "independent_pre_adjudication_iaa": {
            "metric": "Krippendorff alpha with MASI distance",
            "point_estimate": 0.5965,
            "bootstrap_95_ci": [0.5475, 0.6405],
            "reporting_rule": "Do not recompute from adjudicated gold or claim that adjudication improved IAA.",
        },
        "usage_rule": "Evaluation only. Never use for training, validation, TAPT, threshold selection, or error-driven repair.",
        "scientific_scope": "Same-domain public-source held-out test; not a cross-domain test.",
        "source_workbook_hashes": returned_hashes,
        "final_gold_sha256": sha256_file(FINAL_GOLD_PATH),
        "final_exclusions_sha256": sha256_file(FINAL_EXCLUSIONS_PATH),
        "leakage_audit_status": "pending independent cross-dataset audit",
    }
    FINAL_MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Path B Public-Source Held-out Final Freeze Report

Date: 2026-08-06

## Decision

Path B is frozen as a **same-domain public-source held-out test**. It contains {len(final_rows):,}
eligible rows and {len(exclusion_rows)} documented exclusions from the original 800-row locked sample.
It is not a cross-domain benchmark and must not enter any training or model-selection step.

## Final accounting

- Original locked sample: 800 rows
- Final core test set: {len(final_rows)} rows
- Final exclusion audit: {len(exclusion_rows)} rows
- Unique public IDs in the core: {len(final_ids)}
- Unique normalized texts in the core: {len(set(exact_hashes))}
- Duplicate normalized texts inside the core: 0

## Human-review provenance

- Independent double annotation preceded adjudication.
- Independent pre-adjudication MASI alpha: 0.5965; bootstrap 95% CI [0.5475, 0.6405].
- Conflict decisions were completed in the 232-row adjudication workbook.
- Codebook v2.1 produced 9 scope exclusions.
- A final targeted residual QA reviewed 46 rows, retained 45, excluded 1, and changed 24 rows.
- Agreement is not recomputed from adjudicated gold.

## Language and label profile

- Languages: {dict(sorted(language_counts.items()))}
- Complaint states: {dict(sorted(complaint_counts.items()))}
- Topic-positive rows: {label_counts}

## Usage boundary

Path B is locked for evaluation only. Do not use it for training, validation, TAPT, threshold
selection, calibration, prompt design, model-driven label repair, or repeated optimization. The final
leakage matrix is produced separately before any GPU experiment is packaged.
"""
    FINAL_REPORT_PATH.write_text(report, encoding="utf-8")

    archive_dir = BASE / "returned_annotations_20260806"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for source in (RETURNED_RESIDUAL_PATH, RETURNED_ADJUDICATION_PATH):
        target = archive_dir / source.name
        if not target.exists():
            shutil.copy2(source, target)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
