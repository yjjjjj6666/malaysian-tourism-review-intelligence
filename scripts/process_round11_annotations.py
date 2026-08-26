from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ROUND_DIR = ROOT / "data" / "p2_round11_targeted_repair"
SOURCE_WORKSHEET = ROUND_DIR / "round11_targeted_annotation_for_annotators.csv"
INTERNAL_KEYS = ROUND_DIR / "round11_targeted_annotation_internal_keys.csv"
RAW_ARCHIVE_DIR = ROUND_DIR / "raw_annotator_submissions"

LABEL_ORDER = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
VALID_LABELS = set(LABEL_ORDER)
NO_COMPLAINT = "no_complaint"
VALID_LABELS_WITH_NO = VALID_LABELS | {NO_COMPLAINT}
NO_SECONDARY_VALUES = {
    "",
    "nan",
    "none",
    "no",
    "n/a",
    "na",
    "no_secondary",
    "no secondary",
    "no-secondary",
    "not_applicable",
    "not applicable",
}
BOOLEAN_YES = {"yes", "y", "true", "1", "是", "有", "complaint"}
BOOLEAN_NO = {"no", "n", "false", "0", "否", "无", "not_applicable", "not applicable", "nan", ""}
OTHER_SUBTYPES = {
    "no_other",
    "booking_issue",
    "refund_or_payment_issue",
    "policy_or_rule_issue",
    "app_or_platform_issue",
    "safety_or_trust_issue",
    "photo_or_listing_mismatch",
    "crowd_or_queue_issue",
    "weather_or_external_issue",
    "mixed_unclear_issue",
    "true_other",
}


def clean_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize_label(value: Any) -> str:
    text = clean_text(value).lower().replace("-", "_").replace(" ", "_")
    if text in NO_SECONDARY_VALUES:
        return ""
    aliases = {
        "no_complaints": NO_COMPLAINT,
        "not_complaint": NO_COMPLAINT,
        "non_complaint": NO_COMPLAINT,
        "not_a_complaint": NO_COMPLAINT,
        "facility": "facility_condition",
        "facilities": "facility_condition",
        "facility_conditions": "facility_condition",
        "facilitycondition": "facility_condition",
        "location": "location_access",
        "access": "location_access",
        "transport": "location_access",
        "parking": "location_access",
        "locationaccess": "location_access",
        "clean": "cleanliness",
        "hygiene": "cleanliness",
        "price": "value",
        "pricing": "value",
        "cost": "value",
        "money": "value",
        "staff": "service",
        "queue": "service",
        "waiting": "service",
    }
    text = aliases.get(text, text)
    return text if text in VALID_LABELS_WITH_NO else text


def normalize_bool(value: Any) -> str:
    text = clean_text(value).lower().replace("-", "_")
    if text in BOOLEAN_YES:
        return "yes"
    if text in BOOLEAN_NO:
        return "no"
    return text


def normalize_other_subtype(value: Any) -> str:
    text = clean_text(value).lower().replace("-", "_").replace(" ", "_")
    if text in {"", "nan", "none", "no", "n/a", "na"}:
        return "no_other"
    aliases = {
        "booking": "booking_issue",
        "refund": "refund_or_payment_issue",
        "payment": "refund_or_payment_issue",
        "ticket": "refund_or_payment_issue",
        "policy": "policy_or_rule_issue",
        "rule": "policy_or_rule_issue",
        "app": "app_or_platform_issue",
        "platform": "app_or_platform_issue",
        "photo": "photo_or_listing_mismatch",
        "listing": "photo_or_listing_mismatch",
        "safety": "safety_or_trust_issue",
        "trust": "safety_or_trust_issue",
        "weather": "weather_or_external_issue",
        "queue": "crowd_or_queue_issue",
        "crowd": "crowd_or_queue_issue",
        "mixed": "mixed_unclear_issue",
        "unclear": "mixed_unclear_issue",
        "general": "true_other",
    }
    return aliases.get(text, text)


def normalize_label_set(row: pd.Series) -> tuple[str, list[str]]:
    labels: list[str] = []
    invalid: list[str] = []

    def add(raw: Any) -> None:
        text = clean_text(raw)
        if not text:
            return
        for part in re.split(r"[;,|/]+", text):
            label = normalize_label(part)
            if not label:
                continue
            if label in VALID_LABELS_WITH_NO:
                if label not in labels:
                    labels.append(label)
            else:
                invalid.append(part.strip())

    add(row.get("round11_multi_label_set", ""))
    add(row.get("round11_primary_label", ""))
    add(row.get("round11_secondary_label", ""))
    add(row.get("round11_third_label", ""))

    if NO_COMPLAINT in labels:
        if len(labels) > 1:
            invalid.append("no_complaint_mixed_with_complaint_label")
        return NO_COMPLAINT, invalid

    ordered = [label for label in LABEL_ORDER if label in labels]
    return ";".join(ordered), invalid


def discover_annotation_files() -> list[tuple[str, Path]]:
    candidates = [
        path
        for path in ROOT.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".xlsx", ".csv", ".txt"}
        and any(ord(ch) > 127 for ch in path.name)
        and "round" not in path.name.lower()
    ]
    order_markers = {
        "第一个": "annotator_1",
        "第二个": "annotator_2",
        "第三个": "annotator_3",
        "第四个": "annotator_4",
        "第五个": "annotator_5",
    }
    latest_by_annotator: dict[str, Path] = {}
    for path in sorted(candidates, key=lambda item: item.stat().st_mtime, reverse=True):
        annotator_id = next((value for marker, value in order_markers.items() if marker in path.name), "")
        if annotator_id and annotator_id not in latest_by_annotator:
            latest_by_annotator[annotator_id] = path
    if len(latest_by_annotator) == 5:
        return sorted(latest_by_annotator.items(), key=lambda pair: pair[0])

    candidates = sorted(candidates, key=lambda item: item.name)
    if len(candidates) < 5:
        raise FileNotFoundError(f"Expected 5 Round 11 annotation files, found {len(candidates)}: {[p.name for p in candidates]}")
    return [(f"annotator_{idx}", path) for idx, path in enumerate(candidates[:5], start=1)]


def read_annotation_file(annotator_id: str, path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        xls = pd.ExcelFile(path)
        sheet_name = "round11_annotation" if "round11_annotation" in xls.sheet_names else xls.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet_name)
    elif path.suffix.lower() == ".csv":
        last_error: Exception | None = None
        for encoding in ["utf-8-sig", "utf-8", "gb18030"]:
            try:
                df = pd.read_csv(path, encoding=encoding)
                break
            except Exception as exc:  # pragma: no cover - diagnostic fallback
                last_error = exc
        else:
            raise last_error or ValueError(f"Cannot read {path}")
    else:
        df = pd.read_csv(path, encoding="utf-8-sig")

    required = [
        "round11_id",
        "is_complaint",
        "round11_primary_label",
        "round11_secondary_label",
        "round11_third_label",
        "round11_multi_label_set",
        "other_subtype",
        "location_access_is_real_complaint",
        "cleanliness_present",
        "facility_condition_present",
        "annotation_confidence",
        "annotator_notes",
    ]
    for col in required:
        if col not in df.columns:
            df[col] = ""

    rows = []
    for _, row in df.iterrows():
        round11_id = clean_text(row.get("round11_id"))
        if not round11_id.startswith("R11-"):
            continue
        label_set, invalid = normalize_label_set(row)
        is_complaint = normalize_bool(row.get("is_complaint"))
        if label_set == NO_COMPLAINT:
            is_complaint = "no"
        elif label_set:
            is_complaint = "yes"

        other_subtype = normalize_other_subtype(row.get("other_subtype"))
        if "other" not in label_set.split(";"):
            other_subtype = "no_other"
        if other_subtype not in OTHER_SUBTYPES:
            invalid.append(f"other_subtype:{other_subtype}")

        location_real = normalize_bool(row.get("location_access_is_real_complaint"))
        cleanliness_present = normalize_bool(row.get("cleanliness_present"))
        facility_present = normalize_bool(row.get("facility_condition_present"))
        confidence = clean_text(row.get("annotation_confidence")).lower()
        confidence = {
            "5": "high",
            "4": "high",
            "3": "medium",
            "2": "low",
            "1": "low",
        }.get(confidence, confidence)

        rows.append(
            {
                "annotator_id": annotator_id,
                "source_file": path.name,
                "round11_id": round11_id,
                "is_complaint_norm": is_complaint,
                "primary_label_raw": clean_text(row.get("round11_primary_label")),
                "secondary_label_raw": clean_text(row.get("round11_secondary_label")),
                "third_label_raw": clean_text(row.get("round11_third_label")),
                "multi_label_set_raw": clean_text(row.get("round11_multi_label_set")),
                "multi_label_set_norm": label_set,
                "label_count_norm": 0 if label_set == NO_COMPLAINT or not label_set else len(label_set.split(";")),
                "other_subtype_norm": other_subtype,
                "location_access_is_real_complaint_norm": location_real,
                "cleanliness_present_norm": cleanliness_present,
                "facility_condition_present_norm": facility_present,
                "annotation_confidence_norm": confidence,
                "annotator_notes": clean_text(row.get("annotator_notes")),
                "invalid_labels": ";".join([item for item in invalid if item]),
                "auto_keyword_note": "yes" if "auto-annotated" in clean_text(row.get("annotator_notes")).lower() else "no",
            }
        )
    return pd.DataFrame(rows)


def majority_value(values: list[str], empty_default: str = "") -> tuple[str, int, dict[str, int]]:
    values = [value for value in values if value != ""]
    if not values:
        return empty_default, 0, {}
    counts = Counter(values)
    value, count = counts.most_common(1)[0]
    return value, int(count), dict(counts)


def resolve_item(group: pd.DataFrame) -> dict[str, Any]:
    label_sets = [clean_text(value) for value in group["multi_label_set_norm"].tolist() if clean_text(value)]
    top_set, top_set_count, set_counts = majority_value(label_sets)

    is_complaint_values = [clean_text(value) for value in group["is_complaint_norm"].tolist()]
    is_complaint, is_complaint_count, is_complaint_counts = majority_value(is_complaint_values, empty_default="")

    label_votes: Counter[str] = Counter()
    for label_set in label_sets:
        if label_set == NO_COMPLAINT:
            continue
        for label in label_set.split(";"):
            if label in VALID_LABELS:
                label_votes[label] += 1

    majority_labels = [label for label in LABEL_ORDER if label_votes[label] >= 3]
    resolved_set = top_set if top_set_count >= 3 else ";".join(majority_labels)
    resolution_method = "exact_majority" if top_set_count >= 3 else "label_level_majority"
    if is_complaint == "no" and is_complaint_count >= 3:
        resolved_set = NO_COMPLAINT
        resolution_method = "no_complaint_majority" if top_set_count < 3 else resolution_method
    elif not resolved_set and label_votes:
        top_label, top_label_count = label_votes.most_common(1)[0]
        resolved_set = top_label
        resolution_method = f"weak_top_label_{top_label_count}_votes"

    labels = [] if resolved_set == NO_COMPLAINT or not resolved_set else resolved_set.split(";")
    primary = NO_COMPLAINT if resolved_set == NO_COMPLAINT else (labels[0] if labels else "")
    secondary = labels[1] if len(labels) >= 2 else "no_secondary"
    third = labels[2] if len(labels) >= 3 else "no_secondary"
    resolved_is_multi_label = "yes" if len(labels) >= 2 else "no"
    resolved_is_complaint = "no" if resolved_set == NO_COMPLAINT else ("yes" if labels else "")

    other_values = [clean_text(value) for value in group["other_subtype_norm"].tolist()]
    other_subtype, other_subtype_count, other_counts = majority_value(other_values, empty_default="no_other")
    if "other" not in labels:
        other_subtype = "no_other"

    loc_values = [clean_text(value) for value in group["location_access_is_real_complaint_norm"].tolist()]
    loc_value, loc_count, loc_counts = majority_value(loc_values, empty_default="")
    clean_values = [clean_text(value) for value in group["cleanliness_present_norm"].tolist()]
    clean_value, clean_count, clean_counts = majority_value(clean_values, empty_default="")
    fac_values = [clean_text(value) for value in group["facility_condition_present_norm"].tolist()]
    fac_value, fac_count, fac_counts = majority_value(fac_values, empty_default="")

    invalid_vote_count = int(group["invalid_labels"].fillna("").astype(str).str.len().gt(0).sum())
    auto_keyword_vote_count = int(group["auto_keyword_note"].eq("yes").sum())
    weak_complaint_vote = is_complaint_count == 3
    weak_exact_vote = 0 < top_set_count < 3
    no_resolved_set = not resolved_set
    needs_review = bool(invalid_vote_count or weak_exact_vote or no_resolved_set or weak_complaint_vote)

    return {
        "resolved_is_complaint": resolved_is_complaint,
        "resolved_primary_label": primary,
        "resolved_secondary_label": secondary,
        "resolved_third_label": third,
        "resolved_multi_label_set": resolved_set,
        "resolved_is_multi_label": resolved_is_multi_label,
        "resolved_other_subtype": other_subtype,
        "resolved_location_access_is_real_complaint": loc_value,
        "resolved_cleanliness_present": clean_value,
        "resolved_facility_condition_present": fac_value,
        "resolution_method": resolution_method,
        "needs_human_adjudication": needs_review,
        "top_exact_set": top_set,
        "top_exact_set_count": top_set_count,
        "is_complaint_vote": is_complaint,
        "is_complaint_vote_count": is_complaint_count,
        "is_complaint_vote_counts": json.dumps(is_complaint_counts, ensure_ascii=False),
        "label_vote_counts": json.dumps(dict(label_votes), ensure_ascii=False),
        "exact_set_counts": json.dumps(set_counts, ensure_ascii=False),
        "other_subtype_vote_counts": json.dumps(other_counts, ensure_ascii=False),
        "location_access_vote_counts": json.dumps(loc_counts, ensure_ascii=False),
        "cleanliness_vote_counts": json.dumps(clean_counts, ensure_ascii=False),
        "facility_condition_vote_counts": json.dumps(fac_counts, ensure_ascii=False),
        "invalid_vote_count": invalid_vote_count,
        "auto_keyword_vote_count": auto_keyword_vote_count,
    }


def write_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, index=False, sheet_name=sheet_name[:31])
            ws = writer.book[sheet_name[:31]]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True)
            for col_cells in ws.columns:
                header = str(col_cells[0].value or "")
                width = min(max(len(header) + 2, 14), 60)
                if header in {"review_text", "annotator_notes", "focus_reason"}:
                    width = 55
                ws.column_dimensions[col_cells[0].column_letter].width = width
            ws.auto_filter.ref = ws.dimensions


def main() -> None:
    ROUND_DIR.mkdir(parents=True, exist_ok=True)
    if not SOURCE_WORKSHEET.exists() or not INTERNAL_KEYS.exists():
        raise FileNotFoundError("Round 11 source worksheet or internal keys are missing.")

    files = discover_annotation_files()
    frames = [read_annotation_file(annotator_id, path) for annotator_id, path in files]
    normalized = pd.concat(frames, ignore_index=True)
    normalized.to_csv(ROUND_DIR / "round11_annotations_normalized_all.csv", index=False, encoding="utf-8-sig")

    source = pd.read_csv(SOURCE_WORKSHEET)
    internal = pd.read_csv(INTERNAL_KEYS)
    source["round11_id"] = source["round11_id"].astype(str)
    internal["round11_id"] = internal["round11_id"].astype(str)

    rows: list[dict[str, Any]] = []
    for round11_id, group in normalized.groupby("round11_id", sort=True):
        base = source[source["round11_id"].eq(str(round11_id))]
        if base.empty:
            continue
        row = base.iloc[0].to_dict()
        internal_row = internal[internal["round11_id"].eq(str(round11_id))]
        if not internal_row.empty:
            for col in internal_row.columns:
                if col not in row:
                    row[col] = internal_row.iloc[0][col]
        row.update(resolve_item(group))
        rows.append(row)

    candidate = pd.DataFrame(rows).sort_values("round11_id").reset_index(drop=True)
    clean = candidate[~candidate["needs_human_adjudication"].astype(bool)].copy()
    conflicts = candidate[candidate["needs_human_adjudication"].astype(bool)].copy()

    pivot_sets = (
        normalized.pivot_table(index="round11_id", columns="annotator_id", values="multi_label_set_norm", aggfunc="first")
        .reset_index()
        .rename_axis(None, axis=1)
    )
    pivot_notes = (
        normalized.pivot_table(index="round11_id", columns="annotator_id", values="annotator_notes", aggfunc="first")
        .reset_index()
        .rename_axis(None, axis=1)
    )
    pivot_notes = pivot_notes.rename(columns={col: f"{col}_notes" for col in pivot_notes.columns if col != "round11_id"})
    review = conflicts.merge(pivot_sets, on="round11_id", how="left").merge(pivot_notes, on="round11_id", how="left")
    review["final_is_complaint"] = ""
    review["final_primary_label"] = ""
    review["final_secondary_label"] = "no_secondary"
    review["final_third_label"] = "no_secondary"
    review["final_multi_label_set"] = ""
    review["final_other_subtype"] = ""
    review["adjudication_notes"] = ""

    simple_review_columns = [
        "round11_id",
        "source_split",
        "platform",
        "source_item",
        "rating",
        "lang_group_final",
        "domain",
        "focus_reason",
        "review_text",
        "existing_primary_label",
        "existing_multi_label_set",
        "resolved_is_complaint",
        "resolved_multi_label_set",
        "resolution_method",
        "is_complaint_vote_counts",
        "exact_set_counts",
        "label_vote_counts",
        "annotator_1",
        "annotator_2",
        "annotator_3",
        "annotator_4",
        "annotator_5",
        "annotator_1_notes",
        "annotator_2_notes",
        "annotator_3_notes",
        "annotator_4_notes",
        "annotator_5_notes",
        "final_is_complaint",
        "final_primary_label",
        "final_secondary_label",
        "final_third_label",
        "final_multi_label_set",
        "final_other_subtype",
        "adjudication_notes",
    ]
    simple_review = review[[col for col in simple_review_columns if col in review.columns]].copy()

    summary = pd.DataFrame(
        [
            {"metric": "input_files", "value": len(files)},
            {"metric": "normalized_votes", "value": len(normalized)},
            {"metric": "unique_items", "value": len(candidate)},
            {"metric": "clean_candidate_rows", "value": len(clean)},
            {"metric": "conflict_review_rows", "value": len(conflicts)},
            {"metric": "no_complaint_candidate_rows", "value": int(candidate["resolved_multi_label_set"].eq(NO_COMPLAINT).sum())},
            {"metric": "complaint_candidate_rows", "value": int(candidate["resolved_multi_label_set"].ne(NO_COMPLAINT).sum())},
            {"metric": "multi_label_candidate_rows", "value": int(candidate["resolved_is_multi_label"].eq("yes").sum())},
            {"metric": "rows_with_invalid_votes", "value": int(candidate["invalid_vote_count"].gt(0).sum())},
            {"metric": "rows_with_auto_keyword_votes", "value": int(candidate["auto_keyword_vote_count"].gt(0).sum())},
        ]
    )

    label_dist = (
        candidate["resolved_multi_label_set"]
        .value_counts()
        .rename_axis("resolved_multi_label_set")
        .reset_index(name="row_count")
    )
    method_dist = (
        candidate["resolution_method"]
        .value_counts()
        .rename_axis("resolution_method")
        .reset_index(name="row_count")
    )

    candidate.to_csv(ROUND_DIR / "round11_majority_vote_candidate_gold.csv", index=False, encoding="utf-8-sig")
    clean.to_csv(ROUND_DIR / f"round11_majority_vote_clean_{len(clean)}.csv", index=False, encoding="utf-8-sig")
    review.to_csv(ROUND_DIR / "round11_conflict_review_for_user.csv", index=False, encoding="utf-8-sig")
    write_excel(
        ROUND_DIR / "round11_majority_vote_candidate_gold.xlsx",
        {
            "candidate_gold": candidate,
            "clean_candidate_rows": clean,
            "needs_review": review,
            "summary": summary,
            "label_distribution": label_dist,
            "resolution_methods": method_dist,
        },
    )
    write_excel(
        ROUND_DIR / "round11_conflict_review_for_user.xlsx",
        {
            "conflicts_to_review": review,
            "all_votes": normalized,
            "summary": summary,
            "codebook": pd.DataFrame(
                {
                    "label": [NO_COMPLAINT] + LABEL_ORDER + ["no_secondary"],
                    "meaning": [
                        "No real complaint is present. Use only when the review is positive, neutral, or descriptive.",
                        "Food, drinks, taste, menu, portion, freshness, serving quality.",
                        "Staff attitude, queue, waiting, customer support, response, complaint handling.",
                        "Broken, old, noisy, unsafe, or poor physical facilities and equipment.",
                        "Dirt, smell, hygiene, toilet, bedding, pests, rubbish, stains.",
                        "Price, value, hidden charge, refund, not worth it.",
                        "Parking, transport, entrance, wayfinding, distance, hard-to-find location.",
                        "Only if no specific complaint label fits.",
                        "Use only in secondary or third label columns when no extra topic exists.",
                    ],
                }
            ),
        },
    )
    write_excel(
        ROUND_DIR / "round11_conflict_review_for_user_SIMPLE.xlsx",
        {
            "conflicts_to_review": simple_review,
            "summary": summary,
        },
    )

    report = {
        "input_files": [{"annotator_id": annotator_id, "path": path.name} for annotator_id, path in files],
        "n_annotators": int(normalized["annotator_id"].nunique()),
        "n_votes": int(len(normalized)),
        "n_items": int(len(candidate)),
        "clean_candidate_rows": int(len(clean)),
        "conflict_review_rows": int(len(conflicts)),
        "resolution_method_counts": candidate["resolution_method"].value_counts().to_dict(),
        "resolved_label_distribution_top20": candidate["resolved_multi_label_set"].value_counts().head(20).to_dict(),
        "rows_with_invalid_votes": int(candidate["invalid_vote_count"].gt(0).sum()),
        "rows_with_auto_keyword_votes": int(candidate["auto_keyword_vote_count"].gt(0).sum()),
        "outputs": {
            "candidate_gold_csv": str((ROUND_DIR / "round11_majority_vote_candidate_gold.csv").relative_to(ROOT)),
            "candidate_gold_xlsx": str((ROUND_DIR / "round11_majority_vote_candidate_gold.xlsx").relative_to(ROOT)),
            "conflict_review_xlsx": str((ROUND_DIR / "round11_conflict_review_for_user.xlsx").relative_to(ROOT)),
            "conflict_review_simple_xlsx": str((ROUND_DIR / "round11_conflict_review_for_user_SIMPLE.xlsx").relative_to(ROOT)),
        },
    }
    (ROUND_DIR / "round11_annotation_processing_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    RAW_ARCHIVE_DIR.mkdir(exist_ok=True)
    archived_files = []
    for annotator_id, path in files:
        target = RAW_ARCHIVE_DIR / f"{annotator_id}_{path.name}"
        if not target.exists():
            shutil.copy2(path, target)
        archived_files.append(str(target.relative_to(ROOT)))
    report["archived_copies"] = archived_files
    (ROUND_DIR / "round11_annotation_processing_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
