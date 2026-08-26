#!/usr/bin/env python3
"""Lock the native Malay gold after three-rater review and final adjudication."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "data/malay_expansion_2026/native_annotation_results_20260807"
INTERNAL_KEY = (
    ROOT
    / "data/malay_expansion_2026/native_annotation_pack_20260806/native_malay_internal_key.csv"
)
MAJORITY_FILE = RESULT_DIR / "three_rater_majority_all_697.csv"
MAPPING_FILE = RESULT_DIR / "native_malay_final_residual_internal_mapping.csv"
FINAL_FILE = RESULT_DIR / "filled_final_adjudication_83.json"
RAW_AUDIT = ROOT / "analysis/MALAY_NATIVE_THREE_RATER_FULL_AUDIT_2026-08-07.json"
OUTPUT = ROOT / "data/malay_expansion_2026/native_final_gold_20260807"
EXISTING_BENCHMARK = ROOT / "data/path_ab_expanded_benchmark_20260806"
TAPT_FILES = [ROOT / "data/tapt_corpus.txt", ROOT / "data/tapt_corpus_val.txt"]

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
ALLOWED_LANGUAGES = {"ms", "mixed", "en", "zh", "id", "other", "unusable"}
PRIMARY_HELDOUT_SIZE = 150


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def normalize_text(text: object, *, alnum_only: bool = False) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    if alnum_only:
        value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def text_digest(text: object, *, alnum_only: bool = False) -> str:
    normalized = normalize_text(text, alnum_only=alnum_only)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_labels(value: object) -> set[str]:
    text = str(value or "").strip().casefold()
    if text in {"", "none", "no_label", "no labels"}:
        return set()
    labels = {item.strip().removeprefix("ml_") for item in re.split(r"[,;|]", text)}
    labels.discard("")
    unknown = labels - set(LABELS)
    if unknown:
        raise ValueError(f"Unknown final labels: {sorted(unknown)}")
    return labels


def parse_final_rows() -> pd.DataFrame:
    payload = json.loads(FINAL_FILE.read_text(encoding="utf-8"))
    rows = pd.DataFrame(payload["rows"], dtype=str).fillna("")
    required = {
        "case_id",
        "review_text",
        "final_language",
        "final_is_complaint",
        "final_labels",
        "final_full",
    }
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"Final adjudication JSON is missing columns: {sorted(missing)}")
    if len(rows) != 83 or rows["case_id"].nunique() != 83:
        raise ValueError("Expected 83 unique final adjudication rows")

    normalized_rows = []
    for row in rows.to_dict(orient="records"):
        language = str(row["final_language"]).strip().casefold()
        complaint = str(row["final_is_complaint"]).strip().casefold()
        labels = parse_labels(row["final_labels"])
        if language not in ALLOWED_LANGUAGES:
            raise ValueError(f"{row['case_id']}: invalid language {language!r}")
        if complaint not in {"yes", "no"}:
            raise ValueError(f"{row['case_id']}: invalid complaint state {complaint!r}")
        if complaint == "yes" and not labels:
            raise ValueError(f"{row['case_id']}: complaint=yes without a topic")
        if complaint == "no" and labels:
            raise ValueError(f"{row['case_id']}: complaint=no with topics {sorted(labels)}")

        full_parts = [part.strip() for part in str(row["final_full"]).split("/")]
        if len(full_parts) != 3:
            raise ValueError(f"{row['case_id']}: malformed final_full")
        full_labels = parse_labels(full_parts[2])
        if full_parts[0].casefold() != language or full_parts[1].casefold() != complaint:
            raise ValueError(f"{row['case_id']}: final_full state does not match final fields")
        if full_labels != labels:
            raise ValueError(f"{row['case_id']}: final_full labels do not match final_labels")

        normalized_rows.append(
            {
                **row,
                "final_language": language,
                "final_is_complaint": complaint,
                **{f"final_ml_{label}": int(label in labels) for label in LABELS},
            }
        )
    return pd.DataFrame(normalized_rows)


def overlap(left: pd.DataFrame, right: pd.DataFrame, column: str) -> int:
    return len(set(left[column].astype(str)) & set(right[column].astype(str)))


def distribution(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": int(len(frame)),
        "language": frame["language_verified"].value_counts().sort_index().to_dict(),
        "complaint": frame["is_complaint"].value_counts().sort_index().to_dict(),
        "candidate_role": frame["candidate_role"].value_counts().sort_index().to_dict(),
        "label_support": {label: int(frame[f"ml_{label}"].astype(int).sum()) for label in LABELS},
    }


def write_csv(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(OUTPUT / name, index=False, encoding="utf-8-sig")


def main() -> int:
    majority = read_csv(MAJORITY_FILE)
    mapping = read_csv(MAPPING_FILE)
    internal = read_csv(INTERNAL_KEY)
    final = parse_final_rows()

    if len(majority) != 697 or majority["candidate_id"].nunique() != 697:
        raise ValueError("Expected 697 unique majority rows")
    if len(mapping) != 83 or mapping["case_id"].nunique() != 83:
        raise ValueError("Expected 83 unique residual mappings")
    if set(mapping["case_id"]) != set(final["case_id"]):
        raise ValueError("Final adjudication case IDs do not match the protected mapping")
    if set(majority["candidate_id"]) != set(internal["candidate_id"]):
        raise ValueError("Majority and internal-key candidate sets differ")
    if int(majority["requires_final_adjudication"].eq("yes").sum()) != 83:
        raise ValueError("Majority file does not contain exactly 83 residual rows")

    final = final.merge(mapping, on="case_id", how="left", validate="one_to_one")
    merged = majority.merge(
        internal,
        on="candidate_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_internal"),
    )
    final_by_candidate = final.set_index("candidate_id")
    for index, row in merged.loc[merged["requires_final_adjudication"].eq("yes")].iterrows():
        decision = final_by_candidate.loc[row["candidate_id"]]
        if text_digest(row["review_text"]) != str(decision["normalized_text_sha256"]):
            raise ValueError(f"{decision['case_id']}: protected text hash mismatch")
        merged.at[index, "language_verified"] = decision["final_language"]
        merged.at[index, "is_complaint"] = decision["final_is_complaint"]
        for label in LABELS:
            merged.at[index, f"ml_{label}"] = str(int(decision[f"final_ml_{label}"]))
        merged.at[index, "adjudication_source"] = "lead_researcher_final_adjudication"
        merged.at[index, "final_case_id"] = decision["case_id"]
    merged.loc[merged["requires_final_adjudication"].eq("no"), "adjudication_source"] = (
        "three_rater_conservative_majority"
    )
    merged.loc[merged["requires_final_adjudication"].eq("no"), "final_case_id"] = ""

    merged["review_text"] = merged["review_text_internal"].where(
        merged["review_text_internal"].ne(""), merged["review_text"]
    )
    merged["normalized_text_sha256"] = merged["review_text"].map(text_digest)
    merged["alnum_text_sha256"] = merged["review_text"].map(
        lambda value: text_digest(value, alnum_only=True)
    )
    for column in ML_COLUMNS:
        merged[column] = pd.to_numeric(merged[column], errors="raise").astype(int)

    label_count = merged[ML_COLUMNS].sum(axis=1)
    bad_logic = merged.loc[
        (merged["is_complaint"].eq("yes") & label_count.eq(0))
        | (merged["is_complaint"].eq("no") & label_count.ne(0))
        | ~merged["is_complaint"].isin(["yes", "no"])
        | ~merged["language_verified"].isin(ALLOWED_LANGUAGES)
    ]
    if not bad_logic.empty:
        raise ValueError(f"Invalid final logic remains for {len(bad_logic)} rows")
    if merged["normalized_text_sha256"].duplicated().any():
        raise ValueError("Final 697 contains normalized-text duplicates")

    metadata_columns = [
        "candidate_id",
        "candidate_role",
        "heldout_lock",
        "language_verified",
        "is_complaint",
        *ML_COLUMNS,
        "adjudication_source",
        "final_case_id",
        "platform",
        "source_name",
        "source_group",
        "source_kind",
        "source_identifier",
        "source_url",
        "domain",
        "city",
        "rating",
        "review_date",
        "review_text",
        "normalized_text_sha256",
        "alnum_text_sha256",
    ]
    final_all = merged[metadata_columns].sort_values("candidate_id").reset_index(drop=True)
    strict_ms = final_all.loc[final_all["language_verified"].eq("ms")].copy()
    mixed = final_all.loc[final_all["language_verified"].eq("mixed")].copy()
    excluded = final_all.loc[~final_all["language_verified"].isin(["ms", "mixed"])].copy()

    training = strict_ms.loc[strict_ms["candidate_role"].eq("training_candidate")].copy()
    topic_training = training.loc[training["is_complaint"].eq("yes")].copy()
    heldout_pool = strict_ms.loc[
        strict_ms["candidate_role"].eq("permanent_heldout_candidate")
    ].sort_values("normalized_text_sha256")
    if len(heldout_pool) < PRIMARY_HELDOUT_SIZE:
        raise ValueError(
            f"Only {len(heldout_pool)} strict-Malay heldout candidates remain; need {PRIMARY_HELDOUT_SIZE}"
        )
    primary_heldout = heldout_pool.iloc[:PRIMARY_HELDOUT_SIZE].copy()
    reserve_heldout = heldout_pool.iloc[PRIMARY_HELDOUT_SIZE:].copy()
    topic_heldout = primary_heldout.loc[primary_heldout["is_complaint"].eq("yes")].copy()
    if primary_heldout["is_complaint"].nunique() != 2:
        raise ValueError("Primary native Malay heldout does not contain both gate classes")

    role_train = final_all.loc[final_all["candidate_role"].eq("training_candidate")]
    role_heldout = final_all.loc[
        final_all["candidate_role"].eq("permanent_heldout_candidate")
    ]
    role_audit = {
        "exact_text_overlap": overlap(role_train, role_heldout, "normalized_text_sha256"),
        "alnum_text_overlap": overlap(role_train, role_heldout, "alnum_text_sha256"),
        "source_group_overlap": len(set(role_train["source_group"]) & set(role_heldout["source_group"])),
    }
    if any(role_audit.values()):
        raise ValueError(f"Training/heldout role leakage detected: {role_audit}")

    benchmark_frames = []
    for relative in [
        "gate_model/train.csv",
        "gate_model/val.csv",
        "gate_model/test.csv",
        "gate_model/natural_audit.csv",
    ]:
        frame = read_csv(EXISTING_BENCHMARK / relative)
        benchmark_frames.append(frame[["normalized_text_sha256", "alnum_text_sha256"]])
    existing = pd.concat(benchmark_frames, ignore_index=True).drop_duplicates()
    benchmark_audit = {
        "exact_overlap": overlap(final_all, existing, "normalized_text_sha256"),
        "alnum_overlap": overlap(final_all, existing, "alnum_text_sha256"),
    }
    if any(benchmark_audit.values()):
        raise ValueError(f"Native Malay candidates overlap the existing benchmark: {benchmark_audit}")

    tapt_exact: set[str] = set()
    tapt_alnum: set[str] = set()
    for path in TAPT_FILES:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.strip():
                    tapt_exact.add(text_digest(line))
                    tapt_alnum.add(text_digest(line, alnum_only=True))
    tapt_mask = final_all["normalized_text_sha256"].isin(tapt_exact) | final_all[
        "alnum_text_sha256"
    ].isin(tapt_alnum)
    final_all["present_in_prior_tapt"] = tapt_mask.astype(int)
    tapt_overlap = final_all.loc[tapt_mask]
    tapt_heldout_overlap = tapt_overlap.loc[
        tapt_overlap["candidate_role"].eq("permanent_heldout_candidate")
    ]
    tapt_audit = {
        "all_candidate_overlap": int(len(tapt_overlap)),
        "training_candidate_overlap": int(
            tapt_overlap["candidate_role"].eq("training_candidate").sum()
        ),
        "permanent_heldout_candidate_overlap": int(len(tapt_heldout_overlap)),
        "candidate_ids": sorted(tapt_overlap["candidate_id"].astype(str).tolist()),
    }
    if not tapt_heldout_overlap.empty:
        raise ValueError(
            "Permanent native Malay heldout candidates overlap TAPT: "
            f"{tapt_heldout_overlap['candidate_id'].tolist()}"
        )

    # Preserve the contamination audit flag in every derived output.
    tapt_exact_ids = set(tapt_overlap["candidate_id"].astype(str))
    for frame in [training, topic_training, primary_heldout, topic_heldout, reserve_heldout, mixed, excluded]:
        frame["present_in_prior_tapt"] = frame["candidate_id"].isin(tapt_exact_ids).astype(int)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(final_all, "native_malay_all_697_adjudicated.csv")
    write_csv(training, "native_malay_gate_training_extension.csv")
    write_csv(topic_training, "native_malay_topic_training_extension.csv")
    write_csv(primary_heldout, "native_malay_primary_heldout_150.csv")
    write_csv(topic_heldout, "native_malay_topic_heldout_complaints.csv")
    write_csv(reserve_heldout, "native_malay_heldout_reserve_locked.csv")
    write_csv(mixed, "native_malay_mixed_language_supplementary.csv")
    write_csv(excluded, "native_malay_non_ms_excluded.csv")

    raw_audit = json.loads(RAW_AUDIT.read_text(encoding="utf-8"))
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_name": "Native Malay complaint and no-complaint adjudicated extension",
        "label_order": LABELS,
        "source_rows": 697,
        "resolution": {
            "three_rater_conservative_majority": int(
                final_all["adjudication_source"].eq("three_rater_conservative_majority").sum()
            ),
            "lead_researcher_final_adjudication": int(
                final_all["adjudication_source"].eq("lead_researcher_final_adjudication").sum()
            ),
            "raw_multilabel_alpha_masi": raw_audit["full_three_rater_agreement"][
                "multilabel_krippendorff_alpha_masi"
            ],
            "raw_alpha_95ci": raw_audit["full_three_rater_agreement"][
                "multilabel_alpha_bootstrap_95ci"
            ],
            "reporting_rule": "Raw pre-adjudication agreement remains the IAA result; adjudication is not agreement.",
        },
        "final_all": distribution(final_all),
        "strict_native_malay": distribution(strict_ms),
        "training_gate": distribution(training),
        "training_topic": distribution(topic_training),
        "primary_heldout_gate": distribution(primary_heldout),
        "primary_heldout_topic": distribution(topic_heldout),
        "locked_heldout_reserve": distribution(reserve_heldout),
        "mixed_supplementary": distribution(mixed),
        "non_ms_excluded": distribution(excluded),
        "heldout_selection": {
            "rule": "First 150 strict-ms permanent-heldout candidates sorted by precomputed normalized-text SHA-256.",
            "label_independent": True,
            "locked_before_model_training": True,
        },
        "leakage_audit": {
            "training_vs_permanent_heldout": role_audit,
            "native_candidates_vs_existing_path_ab_benchmark": benchmark_audit,
            "native_candidates_vs_prior_tapt_corpora": tapt_audit,
            "status": "passed",
        },
        "usage_rules": {
            "training_extension": "May be appended to training only. Do not move into validation or controlled test.",
            "primary_heldout": "Permanent evaluation only; never training, validation, threshold tuning, TAPT, or error-driven repair.",
            "heldout_reserve": "Locked reserve for one future confirmatory analysis; not for current tuning.",
            "mixed_supplementary": "Report separately; do not count as strict native Malay gold.",
        },
        "source_hashes": {
            "majority_csv": file_sha256(MAJORITY_FILE),
            "residual_mapping_csv": file_sha256(MAPPING_FILE),
            "final_adjudication_json": file_sha256(FINAL_FILE),
            "source_workbook": file_sha256(
                ROOT / "83条最终裁决结果（最终版，food 2_value 23_mixed 5）.xlsx"
            ),
        },
    }
    (OUTPUT / "native_malay_final_gold_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = f"""# Native Malay Final Gold Build Report

## Final resolution

- Total candidates: 697.
- Conservative three-rater majority: {manifest['resolution']['three_rater_conservative_majority']}.
- Lead-researcher final adjudication: {manifest['resolution']['lead_researcher_final_adjudication']}.
- Strict native Malay rows: {len(strict_ms)}.
- Mixed-language supplementary rows: {len(mixed)}; these are not counted as native Malay gold.

## Experimental roles

- Gate training extension: {len(training)} strict-Malay rows.
- Topic training extension: {len(topic_training)} strict-Malay complaint rows.
- Permanent native Malay heldout: {len(primary_heldout)} rows, including {len(topic_heldout)} complaint rows.
- Locked heldout reserve: {len(reserve_heldout)} rows.

The permanent heldout was selected by a precomputed text hash before model training and without using complaint or topic labels. It must not be used for training, validation, threshold selection, TAPT, or repeated error-driven repair.

## Agreement boundary

Raw pre-adjudication multi-label Krippendorff alpha with MASI distance remains {manifest['resolution']['raw_multilabel_alpha_masi']}. Final adjudication improves label completeness but must not be reported as stronger inter-annotator agreement.

## Leakage audit

- Training versus permanent-heldout exact, punctuation-insensitive, and source-group overlap: 0.
- Overlap with the existing Path A/B benchmark: 0.
- Prior TAPT overlap: {len(tapt_overlap)} training candidates and 0 permanent-heldout candidates.
"""
    (OUTPUT / "NATIVE_MALAY_FINAL_GOLD_BUILD_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
