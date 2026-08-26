"""Build a deterministic residual QA list for Path B before the final gold freeze."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/path_b_public_heldout_20260806/processed_20260806"
SNAPSHOT = PROCESSED / "pre_v2_1_exclusion_snapshot"
OUTPUT_DIR = ROOT / "data/path_b_public_heldout_20260806/residual_qa_20260806"
LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
CONFLICT_FOLLOW_UP = {
    "pathB_0398": (
        "human_note_requests_consensus_override",
        "Recheck whether explicit dirty-place evidence requires cleanliness.",
    ),
    "pathB_0536": (
        "human_note_requests_consensus_override",
        "Recheck whether only certain dishes are worth trying requires food.",
    ),
    "pathB_0758": (
        "mild_negative_boundary",
        "Decide whether just ok is neutral or an explicit food complaint; rating is not decisive.",
    ),
    "pathB_0154": (
        "three_label_cap_removed",
        "Recheck facility_condition for the explicitly stuffy indoor environment.",
    ),
    "pathB_0192": (
        "three_label_cap_removed",
        "Recheck value for explicit premium-price and value-for-money criticism.",
    ),
}
STRONG_CUES = re.compile(
    r"\b(?:worst|terrible|horrible|awful|rude|dirty|filthy|overpriced|pricey|expensive|"
    r"not worth|disappointed|disappointing|poor service|bad service|slow service|waited|"
    r"waiting|grouse|complaint|problem|broken|not working|hard to find|no parking|"
    r"small portion|not fresh|undercooked|raw|sucked|sucks|thumbs down|too loud|"
    r"too salty|bland|tasteless|refund|charged|hidden fee)\b",
    flags=re.IGNORECASE,
)
WEAK_CUES = re.compile(
    r"\b(?:so[- ]?so|just ok|average|mediocre|could be better|not great|not nice|not good|"
    r"only certain|limited|crowded|cramped|stuffy|bit high|high side|a bit pricey|"
    r"little pricey|quite pricey|lack|lacks|lacked|lacking|too small|slow|hassle|grouse|"
    r"off the beaten|tucked away|traffic)\b",
    flags=re.IGNORECASE,
)


def labels_from_record(record: dict[str, object], prefix: str = "final_ml_") -> str:
    return ";".join(
        label for label in LABELS if int(record.get(f"{prefix}{label}", 0) or 0) == 1
    )


def build() -> list[dict[str, object]]:
    exact = pd.read_csv(PROCESSED / "path_b_exact_agreement_provisional_gold.csv")
    paired = pd.read_csv(PROCESSED / "path_b_paired_annotations.csv", keep_default_na=False)
    paired_by_id = paired.set_index("public_id").to_dict(orient="index")
    snapshot = json.loads(
        (SNAPSHOT / "path_b_completed_adjudication_validation.json").read_text(
            encoding="utf-8"
        )
    )
    selected_by_id = {row["id"]: row for row in snapshot["selected_rows"]}
    candidates: list[dict[str, object]] = []

    for _, row in exact.iterrows():
        if str(row["final_is_complaint"]).strip().lower() != "no":
            continue
        review_text = str(row["review_text"])
        reasons: list[str] = []
        if STRONG_CUES.search(review_text):
            reasons.append("strong_negative_text_cue")
        if WEAK_CUES.search(review_text):
            reasons.append("weak_or_context_sensitive_text_cue")
        if float(row.get("rating", 5)) <= 2:
            reasons.append("low_rating_consensus_check_only")
        if not reasons:
            continue
        candidates.append(
            {
                "public_id": row["public_id"],
                "candidate_group": "exact_agreement_qa",
                "qa_reason": ";".join(reasons),
                "review_focus": (
                    "Check whether the cue is a true complaint, a negated phrase, or a positive "
                    "comparison. Do not use rating alone."
                ),
                "platform": row.get("platform", ""),
                "source_item": row.get("source_item", ""),
                "location": row.get("location", ""),
                "rating": row.get("rating", ""),
                "review_text": review_text,
                "current_language": row["final_language_verified"],
                "current_is_complaint": row["final_is_complaint"],
                "current_labels": labels_from_record(row.to_dict()),
                "prior_adjudication_note": "",
            }
        )

    for public_id, (reason, focus) in CONFLICT_FOLLOW_UP.items():
        row = selected_by_id[public_id]
        metadata = paired_by_id[public_id]
        candidates.append(
            {
                "public_id": public_id,
                "candidate_group": "conflict_followup",
                "qa_reason": reason,
                "review_focus": focus,
                "platform": metadata.get("platform", ""),
                "source_item": metadata.get("source_item", ""),
                "location": metadata.get("location", ""),
                "rating": metadata.get("rating", ""),
                "review_text": row["review_text"],
                "current_language": row["final_language_verified"],
                "current_is_complaint": row["final_is_complaint"],
                "current_labels": ";".join(row["final_labels"]),
                "prior_adjudication_note": row["adjudication_notes"],
            }
        )

    candidates.sort(key=lambda item: str(item["public_id"]))
    if len({item["public_id"] for item in candidates}) != len(candidates):
        raise ValueError("Residual QA candidates contain duplicate public_id values")
    return candidates


def main() -> int:
    candidates = build()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "path_b_residual_qa_candidates.json"
    csv_path = OUTPUT_DIR / "path_b_residual_qa_candidates.csv"
    json_path.write_text(
        json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(candidates).to_csv(csv_path, index=False, encoding="utf-8-sig")
    summary = {
        "candidate_rows": len(candidates),
        "exact_agreement_qa": sum(
            item["candidate_group"] == "exact_agreement_qa" for item in candidates
        ),
        "conflict_followup": sum(
            item["candidate_group"] == "conflict_followup" for item in candidates
        ),
        "selection_rule": (
            "Deterministic text-cue and low-rating screening of exact no-complaint agreements, "
            "plus five human-noted conflict follow-ups. Screening identifies rows for human QA "
            "and does not assign labels automatically."
        ),
    }
    (OUTPUT_DIR / "path_b_residual_qa_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
