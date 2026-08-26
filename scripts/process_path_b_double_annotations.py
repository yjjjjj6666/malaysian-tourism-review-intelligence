"""Validate and compare two independent Path B annotation returns.

The script preserves the locked Path B role. It never assigns unresolved gold labels and never
uses Path B for model training, validation, threshold selection, or error-driven repair.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from compute_multilabel_iaa import (
    bootstrap_alpha_ci,
    fleiss_kappa_binary,
    krippendorff_alpha,
    masi_distance,
    nltk_alpha_crosscheck,
)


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
ALLOWED_LANGUAGES = {"en", "ms", "zh", "mixed", "other"}
LANGUAGE_ALIASES = {"ko": "other"}
TRUE_VALUES = {"1", "1.0", "yes", "y", "true", "x"}
FALSE_VALUES = {"0", "0.0", "no", "n", "false"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotator-a-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--annotator-b",
        type=Path,
        default=Path("pathB_public_annotatorB_batch01-04_filled.csv"),
    )
    parser.add_argument(
        "--annotator-b-correction",
        type=Path,
        default=Path(
            "data/path_b_public_heldout_20260806/corrections/"
            "pathB_0674_annotatorB_correction.csv"
        ),
    )
    parser.add_argument(
        "--internal-key",
        type=Path,
        default=Path(
            "data/path_b_public_heldout_20260806/"
            "path_b_public_heldout_internal_key_DO_NOT_SHARE.csv"
        ),
    )
    parser.add_argument(
        "--scope-exclusions",
        type=Path,
        default=Path(
            "data/path_b_public_heldout_20260806/core_exclusions/"
            "path_b_core_exclusions_v2_1.csv"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/path_b_public_heldout_20260806/processed_20260806"),
    )
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("data/path_b_public_heldout_20260806/returned_annotations_20260806"),
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binary(value: object, *, field: str, annotator: str, public_id: str) -> int:
    normalized = str(value).strip().lower()
    if normalized in TRUE_VALUES:
        return 1
    if normalized in FALSE_VALUES:
        return 0
    raise ValueError(
        f"Annotator {annotator}, {public_id}: invalid or missing {field}={value!r}"
    )


def normalize_language(value: object, *, annotator: str, public_id: str) -> tuple[str, str]:
    language = str(value).strip().lower()
    if language in ALLOWED_LANGUAGES:
        return language, language
    if language in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[language], language
    if language not in ALLOWED_LANGUAGES:
        raise ValueError(
            f"Annotator {annotator}, {public_id}: invalid language_verified={value!r}"
        )
    return language, language


def read_annotator_a(directory: Path) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    frames: list[pd.DataFrame] = []
    manifest: list[dict[str, object]] = []
    for batch in range(1, 5):
        path = directory / f"pathB_public_annotatorA_batch{batch:02d}_filled.xlsx"
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_excel(
            path,
            sheet_name="annotations",
            dtype=str,
            keep_default_na=False,
        )
        frame["source_file"] = path.name
        frames.append(frame)
        manifest.append(
            {
                "annotator": "A",
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
                "rows": int(len(frame)),
            }
        )
    return pd.concat(frames, ignore_index=True), manifest


def read_annotator_b(path: Path) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    frame["source_file"] = path.name
    return frame, [
        {
            "annotator": "B",
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": file_sha256(path),
            "rows": int(len(frame)),
        }
    ]


def apply_annotator_b_correction(
    frame: pd.DataFrame,
    correction_path: Path,
    key: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if not correction_path.exists():
        raise FileNotFoundError(correction_path)
    correction = pd.read_csv(
        correction_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    editable = [
        "language_verified",
        "is_complaint",
        *ML_COLUMNS,
        "needs_discussion",
        "notes",
    ]
    required = {"public_id", "review_text", *editable, "correction_complete"}
    missing = sorted(required - set(correction.columns))
    if missing:
        raise ValueError(f"Annotator B correction is missing columns {missing}")
    if correction.empty or correction["public_id"].duplicated().any():
        raise ValueError("Annotator B correction must contain unique completed rows")
    if not correction["correction_complete"].str.strip().str.lower().eq("yes").all():
        raise ValueError("Annotator B correction contains incomplete rows")
    frame_ids = set(frame["public_id"])
    if not set(correction["public_id"]) <= frame_ids:
        raise ValueError("Annotator B correction contains unknown public_id values")

    correction_with_key = correction.merge(
        key[["public_id", "review_text"]],
        on="public_id",
        how="left",
        validate="one_to_one",
        suffixes=("_returned", "_key"),
    )
    changed_text = correction_with_key.loc[
        correction_with_key["review_text_returned"]
        != correction_with_key["review_text_key"]
    ]
    if len(changed_text):
        raise ValueError("Annotator B correction changed immutable review_text")

    corrected = frame.copy()
    corrected = corrected.set_index("public_id", drop=False)
    for row in correction.to_dict(orient="records"):
        public_id = str(row["public_id"]).strip()
        for column in editable:
            corrected.at[public_id, column] = row[column]
    corrected = corrected.reset_index(drop=True)
    return corrected, {
        "annotator": "B-correction",
        "file": correction_path.name,
        "bytes": correction_path.stat().st_size,
        "sha256": file_sha256(correction_path),
        "rows": int(len(correction)),
        "corrected_public_ids": correction["public_id"].tolist(),
    }


def read_scope_exclusions(
    path: Path,
    key_ids: set[str],
) -> tuple[pd.DataFrame, dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"public_id", "exclusion_reason", "evidence"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Scope exclusion file is missing columns {missing}")
    if frame["public_id"].eq("").any() or frame["public_id"].duplicated().any():
        raise ValueError("Scope exclusions require unique nonblank public_id values")
    if not set(frame["public_id"]) <= key_ids:
        raise ValueError("Scope exclusions contain unknown public_id values")
    if frame["exclusion_reason"].eq("").any() or frame["evidence"].eq("").any():
        raise ValueError("Scope exclusions require a reason and evidence")
    return frame, {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "rows": int(len(frame)),
        "public_ids": frame["public_id"].tolist(),
    }


def normalize_annotations(frame: pd.DataFrame, annotator: str) -> pd.DataFrame:
    required = {
        "public_id",
        "language_verified",
        "is_complaint",
        *ML_COLUMNS,
        "needs_discussion",
        "notes",
        "source_file",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Annotator {annotator}: missing columns {missing}")
    if len(frame) != 800:
        raise ValueError(f"Annotator {annotator}: expected 800 rows, found {len(frame)}")
    if frame["public_id"].eq("").any():
        raise ValueError(f"Annotator {annotator}: blank public_id values")
    if frame["public_id"].duplicated().any():
        duplicate_ids = frame.loc[
            frame["public_id"].duplicated(keep=False), "public_id"
        ].tolist()
        raise ValueError(f"Annotator {annotator}: duplicate public_id values {duplicate_ids[:10]}")

    rows: list[dict[str, object]] = []
    errors: list[str] = []
    for row in frame.to_dict(orient="records"):
        public_id = str(row["public_id"]).strip()
        try:
            language, language_raw = normalize_language(
                row["language_verified"], annotator=annotator, public_id=public_id
            )
            complaint = binary(
                row["is_complaint"],
                field="is_complaint",
                annotator=annotator,
                public_id=public_id,
            )
            labels = {
                column: binary(
                    row[column],
                    field=column,
                    annotator=annotator,
                    public_id=public_id,
                )
                for column in ML_COLUMNS
            }
            discussion = binary(
                row["needs_discussion"],
                field="needs_discussion",
                annotator=annotator,
                public_id=public_id,
            )
            label_count = sum(labels.values())
            if complaint == 0 and label_count:
                raise ValueError(
                    f"Annotator {annotator}, {public_id}: is_complaint=no but one or more "
                    "topic labels are positive"
                )
            if complaint == 1 and label_count == 0:
                raise ValueError(
                    f"Annotator {annotator}, {public_id}: is_complaint=yes but no topic "
                    "label is positive"
                )
        except ValueError as error:
            errors.append(str(error))
            continue
        rows.append(
            {
                "public_id": public_id,
                f"language_verified_{annotator.lower()}": language,
                f"language_verified_raw_{annotator.lower()}": language_raw,
                f"is_complaint_{annotator.lower()}": "yes" if complaint else "no",
                **{
                    f"{column}_{annotator.lower()}": value
                    for column, value in labels.items()
                },
                f"needs_discussion_{annotator.lower()}": discussion,
                f"notes_{annotator.lower()}": str(row["notes"]).strip(),
                f"source_file_{annotator.lower()}": str(row["source_file"]).strip(),
            }
        )
    if errors:
        raise ValueError(
            f"Annotator {annotator} has {len(errors)} invalid rows:\n"
            + "\n".join(errors[:20])
        )
    return pd.DataFrame(rows)


def label_set(row: pd.Series, suffix: str) -> frozenset[str]:
    return frozenset(
        label for label in LABELS if int(row[f"ml_{label}_{suffix}"]) == 1
    )


def fleiss_summary(positive_counts: list[int]) -> dict[str, object]:
    kappa = fleiss_kappa_binary(positive_counts, 2)
    agreement = sum(count in {0, 2} for count in positive_counts) / len(positive_counts)
    positive_rate = sum(positive_counts) / (2 * len(positive_counts))
    return {
        "fleiss_kappa": round(kappa, 4) if kappa is not None else None,
        "percent_agreement": round(agreement, 4),
        "positive_rate": round(positive_rate, 4),
    }


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.archive_dir.mkdir(parents=True, exist_ok=True)

    raw_a, manifest_a = read_annotator_a(args.annotator_a_dir)
    raw_b, manifest_b = read_annotator_b(args.annotator_b)
    key = pd.read_csv(
        args.internal_key,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    if len(key) != 800 or key["public_id"].nunique() != 800:
        raise ValueError("Internal Path B key must contain 800 unique public_id values")
    corrected_b, correction_manifest = apply_annotator_b_correction(
        raw_b,
        args.annotator_b_correction,
        key,
    )
    normalized_a = normalize_annotations(raw_a, "A")
    normalized_b = normalize_annotations(corrected_b, "B")
    key_ids = set(key["public_id"])
    scope_exclusions, scope_manifest = read_scope_exclusions(
        args.scope_exclusions,
        key_ids,
    )
    for annotator, frame in [("A", normalized_a), ("B", normalized_b)]:
        ids = set(frame["public_id"])
        if ids != key_ids:
            missing = sorted(key_ids - ids)
            extra = sorted(ids - key_ids)
            raise ValueError(
                f"Annotator {annotator} ID mismatch; missing={missing[:10]}, extra={extra[:10]}"
            )

    immutable_a = raw_a.merge(
        key[["public_id", "lang_detected", "review_text"]],
        on="public_id",
        how="left",
        validate="one_to_one",
        suffixes=("_returned", "_key"),
    )
    changed_language = immutable_a.loc[
        immutable_a["language_detected"].str.strip()
        != immutable_a["lang_detected"].str.strip()
    ]
    changed_text = immutable_a.loc[
        immutable_a["review_text_returned"] != immutable_a["review_text_key"]
    ]
    if len(changed_language) or len(changed_text):
        raise ValueError(
            "Annotator A changed immutable fields: "
            f"language={len(changed_language)}, review_text={len(changed_text)}"
        )

    paired = (
        key.merge(normalized_a, on="public_id", validate="one_to_one")
        .merge(normalized_b, on="public_id", validate="one_to_one")
        .sort_values("public_id")
        .reset_index(drop=True)
    )
    paired["labels_a"] = paired.apply(lambda row: ";".join(sorted(label_set(row, "a"))), axis=1)
    paired["labels_b"] = paired.apply(lambda row: ";".join(sorted(label_set(row, "b"))), axis=1)
    paired["language_agreement"] = paired["language_verified_a"].eq(
        paired["language_verified_b"]
    )
    paired["complaint_agreement"] = paired["is_complaint_a"].eq(
        paired["is_complaint_b"]
    )
    paired["label_set_agreement"] = paired["labels_a"].eq(paired["labels_b"])
    paired["exact_decision_agreement"] = (
        paired["complaint_agreement"] & paired["label_set_agreement"]
    )
    paired["discussion_flag"] = (
        paired["needs_discussion_a"].astype(int).eq(1)
        | paired["needs_discussion_b"].astype(int).eq(1)
    )
    paired["manual_review_required"] = (
        ~paired["language_agreement"]
        | ~paired["exact_decision_agreement"]
        | paired["discussion_flag"]
    )

    def reasons(row: pd.Series) -> str:
        values: list[str] = []
        if not bool(row["language_agreement"]):
            values.append("language")
        if not bool(row["complaint_agreement"]):
            values.append("is_complaint")
        for label in LABELS:
            if int(row[f"ml_{label}_a"]) != int(row[f"ml_{label}_b"]):
                values.append(f"ml_{label}")
        if bool(row["discussion_flag"]):
            values.append("needs_discussion")
        return ";".join(values)

    paired["review_reasons"] = paired.apply(reasons, axis=1)

    exclusion_reason = scope_exclusions.set_index("public_id")["exclusion_reason"].to_dict()
    paired["scope_exclusion_reason"] = paired["public_id"].map(exclusion_reason).fillna("")
    paired["core_scope_included"] = paired["scope_exclusion_reason"].eq("")
    core = paired.loc[paired["core_scope_included"]].copy()
    if len(core) + len(scope_exclusions) != len(paired):
        raise ValueError("Scope inclusion accounting mismatch")

    units = [[label_set(row, "a"), label_set(row, "b")] for _, row in core.iterrows()]
    alpha = krippendorff_alpha(units, masi_distance)
    alpha_ci = bootstrap_alpha_ci(units, n_bootstrap=1000, seed=20260806)
    nltk_check = nltk_alpha_crosscheck(units)
    if nltk_check.get("available") and alpha is not None:
        nltk_check["matches_from_scratch"] = (
            abs(float(nltk_check["alpha"]) - round(alpha, 4)) <= 0.01
        )

    complaint_positive = [
        int(row["is_complaint_a"] == "yes") + int(row["is_complaint_b"] == "yes")
        for _, row in core.iterrows()
    ]
    per_label = {}
    for label in LABELS:
        positive_counts = [
            int(row[f"ml_{label}_a"]) + int(row[f"ml_{label}_b"])
            for _, row in core.iterrows()
        ]
        per_label[label] = fleiss_summary(positive_counts)

    summary = {
        "dataset_role": "locked public-source same-domain held-out test",
        "n_items_selected": int(len(paired)),
        "n_items": int(len(core)),
        "input_manifest": [*manifest_a, *manifest_b, correction_manifest],
        "scope_exclusions": {
            **scope_manifest,
            "policy": (
                "Core evaluation includes only eligible restaurant or tourism reviews in en, ms, "
                "zh, or mixtures of those target languages, with sufficient text and an in-scope "
                "seven-label complaint topic."
            ),
        },
        "validation": {
            "unique_ids_a": int(normalized_a["public_id"].nunique()),
            "unique_ids_b": int(normalized_b["public_id"].nunique()),
            "id_set_matches_internal_key": True,
            "immutable_language_changes_a": int(len(changed_language)),
            "immutable_review_text_changes_a": int(len(changed_text)),
            "logical_errors_a": 0,
            "logical_errors_b": 0,
            "annotator_b_correction_rows": int(correction_manifest["rows"]),
            "language_alias_normalizations_a": int(
                normalized_a["language_verified_a"].ne(
                    normalized_a["language_verified_raw_a"]
                ).sum()
            ),
            "language_alias_normalizations_b": int(
                normalized_b["language_verified_b"].ne(
                    normalized_b["language_verified_raw_b"]
                ).sum()
            ),
        },
        "agreement": {
            "krippendorff_alpha_masi": round(alpha, 4) if alpha is not None else None,
            "krippendorff_alpha_masi_bootstrap_95ci": alpha_ci,
            "nltk_crosscheck": nltk_check,
            "is_complaint": fleiss_summary(complaint_positive),
            "per_label": per_label,
            "language_agreement_rate": round(float(core["language_agreement"].mean()), 4),
            "complaint_agreement_rate": round(float(core["complaint_agreement"].mean()), 4),
            "exact_label_set_agreement_rate": round(
                float(core["label_set_agreement"].mean()), 4
            ),
            "exact_decision_agreement_rate": round(
                float(core["exact_decision_agreement"].mean()), 4
            ),
        },
        "resolution": {
            "automatic_exact_agreement_rows": int((~core["manual_review_required"]).sum()),
            "manual_review_rows": int(core["manual_review_required"].sum()),
            "discussion_flag_rows": int(core["discussion_flag"].sum()),
        },
        "usage_rule": (
            "Path B remains locked from training, validation, TAPT, threshold selection, "
            "and error-driven repair."
        ),
    }

    exact = core.loc[~core["manual_review_required"]].copy()
    exact_gold = exact[
        [
            "public_id",
            "gx_id",
            "platform",
            "source_item",
            "location",
            "rating",
            "lang_detected",
            "review_text_hash",
            "sampling_weight",
            "split_role",
            "selection_seed",
            "review_text",
        ]
    ].copy()
    exact_gold["final_language_verified"] = exact["language_verified_a"].values
    exact_gold["final_is_complaint"] = exact["is_complaint_a"].values
    for label in LABELS:
        exact_gold[f"final_ml_{label}"] = exact[f"ml_{label}_a"].astype(int).values
    exact_gold["resolution_method"] = "independent_double_exact_agreement"

    conflict = core.loc[core["manual_review_required"]].copy()
    conflict_output = conflict[
        [
            "public_id",
            "lang_detected",
            "review_text",
            "language_verified_raw_a",
            "language_verified_raw_b",
            "language_verified_a",
            "language_verified_b",
            "is_complaint_a",
            "is_complaint_b",
            "labels_a",
            "labels_b",
            *[column for label in LABELS for column in (f"ml_{label}_a", f"ml_{label}_b")],
            "needs_discussion_a",
            "needs_discussion_b",
            "notes_a",
            "notes_b",
            "review_reasons",
        ]
    ].copy()
    conflict_output["final_language_verified"] = conflict.apply(
        lambda row: row["language_verified_a"]
        if row["language_verified_a"] == row["language_verified_b"]
        else "",
        axis=1,
    )
    conflict_output["final_is_complaint"] = conflict.apply(
        lambda row: row["is_complaint_a"]
        if row["is_complaint_a"] == row["is_complaint_b"]
        else "",
        axis=1,
    )
    for label in LABELS:
        conflict_output[f"final_ml_{label}"] = conflict.apply(
            lambda row, current=label: int(row[f"ml_{current}_a"])
            if int(row[f"ml_{current}_a"]) == int(row[f"ml_{current}_b"])
            else "",
            axis=1,
        )
    conflict_output["review_complete"] = ""
    conflict_output["adjudication_notes"] = ""

    paired.to_csv(
        args.out_dir / "path_b_paired_annotations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    paired.loc[~paired["core_scope_included"]].to_csv(
        args.out_dir / "path_b_scope_excluded_rows.csv",
        index=False,
        encoding="utf-8-sig",
    )
    exact_gold.to_csv(
        args.out_dir / "path_b_exact_agreement_provisional_gold.csv",
        index=False,
        encoding="utf-8-sig",
    )
    conflict_output.to_csv(
        args.out_dir / "path_b_conflict_review_source.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (args.out_dir / "path_b_conflict_review_source.json").write_text(
        json.dumps(conflict_output.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    corrected_b.to_csv(
        args.out_dir / "path_b_annotator_b_corrected_working_copy.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (args.out_dir / "path_b_double_annotation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report_lines = [
        "# Path B Double-Annotation Audit\n",
        "Path B is a locked public-source same-domain held-out evaluation set. It is not training data.\n",
        "## Validation\n",
        f"- Selected items: {summary['n_items_selected']}\n",
        f"- Core eligible trilingual items: {summary['n_items']}\n",
        f"- Core eligibility exclusions: {summary['scope_exclusions']['rows']}\n",
        "- Both annotators cover the exact 800-item internal key: yes\n",
        "- Duplicate IDs: 0\n",
        "- Logical annotation errors: 0\n",
        "- Annotator A immutable text/language changes: 0\n",
        "## Agreement\n",
        f"- Krippendorff alpha with MASI distance: {summary['agreement']['krippendorff_alpha_masi']}\n",
        f"- Bootstrap 95% CI: {alpha_ci['ci_low']} to {alpha_ci['ci_high']}\n",
        f"- is_complaint kappa: {summary['agreement']['is_complaint']['fleiss_kappa']}\n",
        f"- Exact complaint/topic decision agreement: {summary['agreement']['exact_decision_agreement_rate']}\n",
        f"- Automatic exact-agreement rows: {summary['resolution']['automatic_exact_agreement_rows']}\n",
        f"- Rows requiring expert review: {summary['resolution']['manual_review_rows']}\n",
        "\n| Label | Kappa | Agreement | Positive rate |\n",
        "|---|---:|---:|---:|\n",
    ]
    for label in LABELS:
        item = per_label[label]
        report_lines.append(
            f"| {label} | {item['fleiss_kappa']} | {item['percent_agreement']} | "
            f"{item['positive_rate']} |\n"
        )
    report_lines.extend(
        [
            "\n## Freeze boundary\n",
            "Exact-agreement rows are provisional until the expert conflict workbook is complete. "
            f"After adjudication, all {summary['n_items']} core trilingual rows can be frozen as "
            "Path B gold. Scope-excluded rows remain in the audit log only. Path B must remain "
            "excluded from training, validation, TAPT, threshold selection, and error-driven repair.\n",
        ]
    )
    (args.out_dir / "PATH_B_DOUBLE_ANNOTATION_AUDIT.md").write_text(
        "".join(report_lines), encoding="utf-8"
    )

    for item in [*manifest_a, *manifest_b, correction_manifest]:
        source = (
            args.annotator_a_dir / str(item["file"])
            if item["annotator"] == "A"
            else args.annotator_b
            if item["annotator"] == "B"
            else args.annotator_b_correction
        )
        shutil.copy2(source, args.archive_dir / source.name)
    shutil.copy2(args.scope_exclusions, args.archive_dir / args.scope_exclusions.name)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
