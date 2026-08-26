#!/usr/bin/env python3
"""Build a provenance-aware four-rater consensus for the 400-row IAA pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = ROOT / "data" / "iaa_pilot_2026"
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
DEFAULT_ANNOTATORS = [
    PILOT_DIR / "send_packages" / "第一个人.csv",
    PILOT_DIR / "send_packages" / "annotator2_corrected_full.csv",
    PILOT_DIR / "send_packages" / "第三个人的.csv",
    PILOT_DIR / "send_packages" / "annotator4_corrected_full.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotators", type=Path, nargs=4, default=DEFAULT_ANNOTATORS)
    parser.add_argument(
        "--internal-key", type=Path, default=PILOT_DIR / "iaa_pilot_internal_key.csv"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PILOT_DIR / "consensus_resolution_20260806",
    )
    return parser.parse_args()


def norm(value: object) -> str:
    return " ".join(str(value or "").replace("\ufeff", "").split()).strip()


def binary(value: object, field: str, file: Path, row_id: str) -> int:
    text = norm(value).lower()
    if field == "is_complaint":
        if text in {"yes", "y", "1", "1.0", "true"}:
            return 1
        if text in {"no", "n", "0", "0.0", "false"}:
            return 0
    else:
        if text in {"1", "1.0", "yes", "y", "true", "x"}:
            return 1
        if text in {"", "0", "0.0", "no", "n", "false"}:
            return 0
    raise ValueError(f"{file}: {row_id}: invalid {field}={value!r}")


def read_annotator(path: Path, suffix: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = {"pilot_id", "is_complaint", *ML_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    frame["pilot_id"] = frame["pilot_id"].map(norm)
    if len(frame) != 400 or frame["pilot_id"].nunique() != 400:
        raise ValueError(f"{path}: expected 400 unique pilot_id rows")
    output = pd.DataFrame({"pilot_id": frame["pilot_id"]})
    for index, row in frame.iterrows():
        row_id = output.at[index, "pilot_id"]
        complaint = binary(row["is_complaint"], "is_complaint", path, row_id)
        labels = {column: binary(row[column], column, path, row_id) for column in ML_COLUMNS}
        if complaint == 0 and sum(labels.values()) != 0:
            raise ValueError(f"{path}: {row_id}: no complaint with positive topic")
        if complaint == 1 and sum(labels.values()) == 0:
            raise ValueError(f"{path}: {row_id}: complaint without a topic")
        output.at[index, f"is_complaint_{suffix}"] = complaint
        for column, value in labels.items():
            output.at[index, f"{column}_{suffix}"] = value
    return output


def main() -> int:
    args = parse_args()
    annotators = [read_annotator(path, suffix) for path, suffix in zip(args.annotators, "abcd")]
    id_sets = [set(frame["pilot_id"]) for frame in annotators]
    if any(ids != id_sets[0] for ids in id_sets[1:]):
        raise ValueError("The four annotator files do not contain the same pilot_id set")

    key = pd.read_csv(args.internal_key, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    key["pilot_id"] = key["pilot_id"].map(norm)
    if len(key) != 400 or key["pilot_id"].nunique() != 400 or set(key["pilot_id"]) != id_sets[0]:
        raise ValueError("Internal pilot key does not match the four annotator files")

    audit = key.copy()
    for frame in annotators:
        audit = audit.merge(frame, on="pilot_id", how="left", validate="one_to_one")

    audit["complaint_votes"] = sum(audit[f"is_complaint_{suffix}"].astype(int) for suffix in "abcd")
    audit["majority_is_complaint"] = audit["complaint_votes"].map(
        lambda count: "yes" if count >= 3 else ("no" if count <= 1 else "")
    )
    for column in ML_COLUMNS:
        votes = f"votes_{column}"
        majority = f"majority_{column}"
        audit[votes] = sum(audit[f"{column}_{suffix}"].astype(int) for suffix in "abcd")
        audit[majority] = audit[votes].map(lambda count: "1" if count >= 3 else ("0" if count <= 1 else ""))

    residual_reasons: list[str] = []
    for _, row in audit.iterrows():
        reasons: list[str] = []
        if int(row["complaint_votes"]) == 2:
            reasons.append("two_two_complaint_tie")
        tied_labels = [label for label in LABELS if int(row[f"votes_ml_{label}"]) == 2]
        if tied_labels:
            reasons.append("two_two_label_tie:" + ";".join(tied_labels))
        majority_complaint = row["majority_is_complaint"]
        positive_majority = sum(row[f"majority_ml_{label}"] == "1" for label in LABELS)
        if majority_complaint == "yes" and positive_majority == 0:
            reasons.append("majority_complaint_without_majority_topic")
        if majority_complaint == "no" and positive_majority > 0:
            reasons.append("majority_no_complaint_with_majority_topic")
        residual_reasons.append("|".join(reasons))
    audit["residual_reasons"] = residual_reasons
    audit["residual_review_required"] = audit["residual_reasons"].ne("")

    audit["final_is_complaint"] = audit["majority_is_complaint"]
    for column in ML_COLUMNS:
        audit[f"final_{column}"] = audit[f"majority_{column}"]
    audit["review_complete"] = audit["residual_review_required"].map(
        lambda required: "" if required else "yes"
    )
    audit["adjudication_notes"] = ""

    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.out_dir / "iaa_pilot_four_rater_vote_audit.csv"
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
    residual = audit.loc[audit["residual_review_required"]].copy()
    for suffix in "abcd":
        residual[f"complaint_{suffix}"] = residual[f"is_complaint_{suffix}"].map(
            {1: "yes", 0: "no"}
        )
        residual[f"labels_{suffix}"] = residual.apply(
            lambda row, current=suffix: ";".join(
                label for label in LABELS if int(row[f"ml_{label}_{current}"]) == 1
            ),
            axis=1,
        )
    residual_columns = [
        "pilot_id",
        "language",
        "domain",
        "review_text",
        "is_blank_topic_seed",
        "ref_primary",
        "ref_secondary",
        *[item for suffix in "abcd" for item in (f"complaint_{suffix}", f"labels_{suffix}")],
        "complaint_votes",
        *[f"votes_ml_{label}" for label in LABELS],
        "majority_is_complaint",
        *[f"majority_ml_{label}" for label in LABELS],
        "residual_reasons",
        "final_is_complaint",
        *[f"final_ml_{label}" for label in LABELS],
        "review_complete",
        "adjudication_notes",
    ]
    residual[residual_columns].to_csv(
        args.out_dir / "iaa_pilot_residual_adjudication_for_user.csv",
        index=False,
        encoding="utf-8-sig",
    )
    provisional = audit.loc[~audit["residual_review_required"]].copy()
    provisional.to_csv(
        args.out_dir / "iaa_pilot_consensus_non_residual.csv",
        index=False,
        encoding="utf-8-sig",
    )

    blank_control = audit["is_blank_topic_seed"].map(norm).str.lower().eq("yes")
    summary = {
        "n_items": int(len(audit)),
        "n_path_a_candidates": int((~blank_control).sum()),
        "n_no_complaint_controls": int(blank_control.sum()),
        "n_non_residual_consensus": int((~audit["residual_review_required"]).sum()),
        "n_residual_review": int(audit["residual_review_required"].sum()),
        "n_two_two_complaint_ties": int((audit["complaint_votes"] == 2).sum()),
        "two_two_label_ties": {
            label: int((audit[f"votes_ml_{label}"] == 2).sum()) for label in LABELS
        },
        "status": "needs_residual_adjudication" if len(residual) else "consensus_complete",
    }
    (args.out_dir / "iaa_pilot_consensus_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
