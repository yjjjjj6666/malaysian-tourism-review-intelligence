#!/usr/bin/env python3
"""Append adjudicated native Malay training gold without changing frozen evaluations."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/path_ab_expanded_benchmark_20260806"
NATIVE = ROOT / "data/malay_expansion_2026/native_final_gold_20260807"
OUTPUT = ROOT / "data/path_ab_native_malay_expanded_benchmark_20260807"
TOPIC_OUTPUT = OUTPUT / "topic_model"
GATE_OUTPUT = OUTPUT / "gate_model"
SUPPLEMENTARY_OUTPUT = OUTPUT / "supplementary"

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
UNCHANGED_FILES = [
    "topic_model/val.csv",
    "topic_model/test.csv",
    "topic_model/natural_audit.csv",
    "topic_model/path_b_full_for_end_to_end.csv",
    "topic_model/path_b_complaint_only.csv",
    "gate_model/val.csv",
    "gate_model/test.csv",
    "gate_model/natural_audit.csv",
    "supplementary/legacy_round9_natural_audit.csv",
]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def label_metadata(record: dict[str, object]) -> None:
    active = [label for label, column in zip(LABELS, ML_COLUMNS) if int(record[column]) == 1]
    record["primary_label"] = active[0] if active else ""
    record["secondary_topic_optional"] = active[1] if len(active) > 1 else "no_secondary"
    record["multi_label_set"] = ";".join(active)
    record["label_count"] = len(active)
    record["has_secondary_label"] = bool(len(active) > 1)


def native_record(row: pd.Series, *, split_role: str) -> dict[str, object]:
    record: dict[str, object] = {
        "source_record_id": str(row["candidate_id"]),
        "source_origin": "native_malay_adjudicated_20260807",
        "source_quality_rank": 105,
        "text": str(row["review_text"]),
        "is_complaint": int(str(row["is_complaint"]).casefold() == "yes"),
        "lang_group_final": "ms",
        "language_resolution": "human_verified_native_malay",
        "domain": str(row["domain"]),
        "normalized_text_sha256": str(row["normalized_text_sha256"]),
        "alnum_text_sha256": str(row["alnum_text_sha256"]),
        "path_a_item_id": "",
        "historical_split": "",
        "split_role": split_role,
        "native_candidate_role": str(row["candidate_role"]),
        "native_adjudication_source": str(row["adjudication_source"]),
        "present_in_prior_tapt": int(row.get("present_in_prior_tapt", 0)),
    }
    for column in ML_COLUMNS:
        record[column] = int(row[column])
    label_metadata(record)
    return record


def native_frame(path: Path, *, split_role: str) -> pd.DataFrame:
    source = read_csv(path)
    frame = pd.DataFrame(
        [native_record(row, split_role=split_role) for _, row in source.iterrows()]
    )
    if frame.empty:
        raise ValueError(f"Native Malay source is empty: {path}")
    return frame


def add_row_numbers(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy().reset_index(drop=True)
    if "row_num" in output.columns:
        output = output.drop(columns=["row_num"])
    output.insert(0, "row_num", np.arange(1, len(output) + 1))
    return output


def overlap(left: pd.DataFrame, right: pd.DataFrame, column: str) -> int:
    return len(set(left[column].astype(str)) & set(right[column].astype(str)))


def split_summary(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": int(len(frame)),
        "complaint_counts": frame["is_complaint"].astype(int).value_counts().sort_index().to_dict(),
        "language_counts": frame["lang_group_final"].value_counts().sort_index().to_dict(),
        "label_support": {
            label: int(pd.to_numeric(frame[f"ml_{label}"], errors="coerce").fillna(0).sum())
            for label in LABELS
        },
    }


def audit_pair(
    output: dict[str, int], name: str, left: pd.DataFrame, right: pd.DataFrame
) -> None:
    output[f"{name}_exact"] = overlap(left, right, "normalized_text_sha256")
    output[f"{name}_alnum"] = overlap(left, right, "alnum_text_sha256")


def main() -> int:
    required = [
        BASE / "topic_model/train.csv",
        BASE / "gate_model/train.csv",
        NATIVE / "native_malay_topic_training_extension.csv",
        NATIVE / "native_malay_gate_training_extension.csv",
        NATIVE / "native_malay_topic_heldout_complaints.csv",
        NATIVE / "native_malay_primary_heldout_150.csv",
        NATIVE / "native_malay_final_gold_manifest.json",
        *[BASE / relative for relative in UNCHANGED_FILES],
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    TOPIC_OUTPUT.mkdir(parents=True)
    GATE_OUTPUT.mkdir(parents=True)
    SUPPLEMENTARY_OUTPUT.mkdir(parents=True)

    for relative in UNCHANGED_FILES:
        destination = OUTPUT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE / relative, destination)

    base_topic_train = read_csv(BASE / "topic_model/train.csv")
    base_gate_train = read_csv(BASE / "gate_model/train.csv")
    native_topic_train = native_frame(
        NATIVE / "native_malay_topic_training_extension.csv",
        split_role="training_only_native_malay_extension",
    )
    native_gate_train = native_frame(
        NATIVE / "native_malay_gate_training_extension.csv",
        split_role="training_only_native_malay_extension",
    )
    native_topic_heldout = native_frame(
        NATIVE / "native_malay_topic_heldout_complaints.csv",
        split_role="permanent_native_malay_evaluation_only",
    )
    native_gate_heldout = native_frame(
        NATIVE / "native_malay_primary_heldout_150.csv",
        split_role="permanent_native_malay_evaluation_only",
    )

    for frame, name in [
        (native_topic_train, "native topic train"),
        (native_gate_train, "native gate train"),
        (native_topic_heldout, "native topic heldout"),
        (native_gate_heldout, "native gate heldout"),
    ]:
        if frame["normalized_text_sha256"].duplicated().any() or frame[
            "alnum_text_sha256"
        ].duplicated().any():
            raise ValueError(f"Duplicate text remains in {name}")

    if not native_topic_train["is_complaint"].eq(1).all():
        raise ValueError("Native topic training contains a no-complaint row")
    if not native_topic_heldout["is_complaint"].eq(1).all():
        raise ValueError("Native topic heldout contains a no-complaint row")
    if native_gate_heldout["is_complaint"].nunique() != 2:
        raise ValueError("Native gate heldout must contain both complaint classes")
    if int(native_gate_heldout["present_in_prior_tapt"].sum()) != 0:
        raise ValueError("Native Malay permanent heldout contains prior TAPT text")

    combined_topic_train = add_row_numbers(
        pd.concat([base_topic_train, native_topic_train], ignore_index=True, sort=False).fillna("")
    )
    combined_gate_train = add_row_numbers(
        pd.concat([base_gate_train, native_gate_train], ignore_index=True, sort=False).fillna("")
    )
    combined_topic_train.to_csv(
        TOPIC_OUTPUT / "train.csv", index=False, encoding="utf-8-sig"
    )
    combined_gate_train.to_csv(GATE_OUTPUT / "train.csv", index=False, encoding="utf-8-sig")
    add_row_numbers(native_topic_heldout).to_csv(
        TOPIC_OUTPUT / "native_malay_heldout.csv", index=False, encoding="utf-8-sig"
    )
    add_row_numbers(native_gate_heldout).to_csv(
        GATE_OUTPUT / "native_malay_heldout.csv", index=False, encoding="utf-8-sig"
    )

    base_master = read_csv(BASE / "internal_master_gold_with_split.csv")
    native_master = native_gate_train.copy()
    native_master["split"] = "train"
    combined_master = pd.concat([base_master, native_master], ignore_index=True, sort=False).fillna("")
    combined_master.to_csv(
        OUTPUT / "internal_master_gold_with_split.csv", index=False, encoding="utf-8-sig"
    )
    conflict_file = BASE / "historical_topic_conflicts_resolved_by_precedence.csv"
    if conflict_file.exists():
        shutil.copy2(conflict_file, OUTPUT / conflict_file.name)

    leakage: dict[str, int | str] = {}
    audit_sets = {
        "internal_val": read_csv(OUTPUT / "gate_model/val.csv"),
        "internal_test": read_csv(OUTPUT / "gate_model/test.csv"),
        "path_b_public": read_csv(OUTPUT / "gate_model/natural_audit.csv"),
        "native_malay_heldout": native_gate_heldout,
    }
    for name, frame in audit_sets.items():
        audit_pair(leakage, f"combined_train_vs_{name}", combined_gate_train, frame)
    audit_pair(
        leakage,
        "native_training_extension_vs_native_malay_heldout",
        native_gate_train,
        native_gate_heldout,
    )
    audit_pair(
        leakage,
        "native_malay_heldout_vs_path_b_public",
        native_gate_heldout,
        audit_sets["path_b_public"],
    )
    if any(value for value in leakage.values() if isinstance(value, int)):
        raise ValueError(f"Leakage detected: {leakage}")
    leakage["status"] = "passed"

    unchanged_hashes = {}
    for relative in UNCHANGED_FILES:
        source_hash = file_sha256(BASE / relative)
        output_hash = file_sha256(OUTPUT / relative)
        unchanged_hashes[relative] = {
            "base_sha256": source_hash,
            "v2_sha256": output_hash,
            "byte_identical": source_hash == output_hash,
        }
    if not all(item["byte_identical"] for item in unchanged_hashes.values()):
        raise ValueError("A frozen evaluation file changed while building v2")

    supported_labels = [
        label
        for label in LABELS
        if int(native_topic_heldout[f"ml_{label}"].sum()) > 0
    ]
    unsupported_labels = sorted(set(LABELS) - set(supported_labels))
    native_manifest = json.loads(
        (NATIVE / "native_malay_final_gold_manifest.json").read_text(encoding="utf-8")
    )
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": "Path A/B benchmark plus adjudicated native Malay training extension",
        "design": {
            "base_benchmark": BASE.name,
            "training_change": "Append strict native Malay adjudicated rows to training only.",
            "frozen_internal_val_test": True,
            "frozen_path_b_public_heldout": True,
            "native_malay_heldout_role": "Permanent evaluation only; never tune on this split.",
            "mixed_language_rows_used": False,
        },
        "topic_model": {
            "base_train": split_summary(base_topic_train),
            "native_train_extension": split_summary(native_topic_train),
            "combined_train": split_summary(combined_topic_train),
            "native_malay_heldout": split_summary(native_topic_heldout),
            "native_heldout_supported_labels": supported_labels,
            "native_heldout_unsupported_labels": unsupported_labels,
        },
        "gate_model": {
            "base_train": split_summary(base_gate_train),
            "native_train_extension": split_summary(native_gate_train),
            "combined_train": split_summary(combined_gate_train),
            "native_malay_heldout": split_summary(native_gate_heldout),
        },
        "leakage_audit": leakage,
        "frozen_evaluation_hashes": unchanged_hashes,
        "native_gold_resolution": native_manifest["resolution"],
        "reporting_rules": {
            "experiment": "Compare v2 against the frozen v1 benchmark under the same seeds and hyperparameters.",
            "native_macro_f1": "Report both fixed seven-label macro-F1 and supported-label macro-F1 because cleanliness has zero positive support.",
            "claim": "Do not claim improvement until five-seed paired confidence intervals are available.",
            "iaa": "Keep raw pre-adjudication MASI alpha separate from final adjudicated gold quality.",
        },
    }
    (OUTPUT / "path_ab_native_malay_benchmark_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = f"""# Path A/B + Native Malay Benchmark Build Report

## Controlled change

- Topic training: {len(base_topic_train):,} -> {len(combined_topic_train):,} rows.
- Gate training: {len(base_gate_train):,} -> {len(combined_gate_train):,} rows.
- Internal validation, internal test, and Path B public heldout are byte-identical to v1.
- New permanent native Malay heldout: {len(native_gate_heldout)} gate rows and {len(native_topic_heldout)} complaint-topic rows.

## Evaluation boundary

The native Malay topic heldout supports {', '.join(supported_labels)}. It has no positive support for {', '.join(unsupported_labels)}. Report the fixed seven-label macro-F1 for consistency and the supported-label macro-F1 for interpretability. Do not tune thresholds or repair labels from this heldout after inspecting predictions.

## Leakage audit

All exact and punctuation-insensitive overlaps between combined training, frozen validation/test, Path B, and native Malay heldout are zero. The 150-row native Malay heldout also has zero overlap with prior TAPT corpora.
"""
    (OUTPUT / "PATH_AB_NATIVE_MALAY_BENCHMARK_BUILD_REPORT.md").write_text(
        report, encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
