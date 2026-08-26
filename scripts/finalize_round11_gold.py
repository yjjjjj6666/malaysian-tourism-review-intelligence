from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ROUND_DIR = ROOT / "data" / "p2_round11_targeted_repair"
CANDIDATE_PATH = ROUND_DIR / "round11_majority_vote_candidate_gold.csv"
FILLED_REVIEW_ROOT = ROOT / "round11_conflict_review_for_user_SIMPLE_filled.xlsx"
FILLED_REVIEW_ARCHIVE = ROUND_DIR / "round11_conflict_review_for_user_SIMPLE_filled.xlsx"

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
NO_SECONDARY = {"", "nan", "none", "no_secondary", "no secondary", "no", "n/a", "na"}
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
OTHER_SUBTYPE_ALIASES = {
    "misleading_promotion": "refund_or_payment_issue",
    "venue_disappointment": "true_other",
    "booking_room_layout": "booking_issue",
    "signage_confusion": "mixed_unclear_issue",
    "weather_operations": "weather_or_external_issue",
    "ticket_info_unclear": "booking_issue",
    "venue_significance": "true_other",
    "viewing_reflections": "true_other",
    "应用/系统错误": "app_or_platform_issue",
}


def clean(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def norm_label(value: Any) -> str:
    text = clean(value).lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "no_complaints": NO_COMPLAINT,
        "not_complaint": NO_COMPLAINT,
        "non_complaint": NO_COMPLAINT,
        "not_a_complaint": NO_COMPLAINT,
        "facility": "facility_condition",
        "facilities": "facility_condition",
        "location": "location_access",
        "access": "location_access",
        "price": "value",
        "pricing": "value",
        "hygiene": "cleanliness",
        "clean": "cleanliness",
        "staff": "service",
    }
    text = aliases.get(text, text)
    if text in NO_SECONDARY:
        return ""
    return text


def norm_yes_no(value: Any) -> str:
    text = clean(value).lower()
    if text in {"yes", "y", "true", "1", "是", "有"}:
        return "yes"
    if text in {"no", "n", "false", "0", "否", "无"}:
        return "no"
    return text


def normalize_label_set(label_set: Any, primary: Any, secondary: Any, third: Any) -> tuple[str, list[str]]:
    labels: list[str] = []
    invalid: list[str] = []
    for raw in [label_set, primary, secondary, third]:
        text = clean(raw)
        if not text:
            continue
        for part in text.replace(",", ";").replace("|", ";").replace("/", ";").split(";"):
            label = norm_label(part)
            if not label:
                continue
            if label == NO_COMPLAINT:
                labels = [NO_COMPLAINT]
                continue
            if label in VALID_LABELS:
                if NO_COMPLAINT in labels:
                    invalid.append("no_complaint_mixed_with_complaint_label")
                    labels.remove(NO_COMPLAINT)
                if label not in labels:
                    labels.append(label)
            else:
                invalid.append(part.strip())
    if labels == [NO_COMPLAINT]:
        return NO_COMPLAINT, invalid
    ordered = [label for label in LABEL_ORDER if label in labels]
    return ";".join(ordered), invalid


def labels_to_columns(label_set: str) -> tuple[str, str, str, str]:
    if label_set == NO_COMPLAINT:
        return "no", NO_COMPLAINT, "no_secondary", "no_secondary"
    labels = [label for label in label_set.split(";") if label]
    return (
        "yes" if labels else "",
        labels[0] if labels else "",
        labels[1] if len(labels) > 1 else "no_secondary",
        labels[2] if len(labels) > 2 else "no_secondary",
    )


def write_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
            ws = writer.book[sheet_name[:31]]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True)
            for col_cells in ws.columns:
                header = str(col_cells[0].value or "")
                width = min(max(len(header) + 2, 14), 60)
                if header in {"review_text", "adjudication_notes", "annotator_notes", "focus_reason"}:
                    width = 55
                ws.column_dimensions[col_cells[0].column_letter].width = width
            ws.auto_filter.ref = ws.dimensions


def main() -> None:
    if not CANDIDATE_PATH.exists():
        raise FileNotFoundError(CANDIDATE_PATH)
    if not FILLED_REVIEW_ROOT.exists():
        raise FileNotFoundError(FILLED_REVIEW_ROOT)

    ROUND_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FILLED_REVIEW_ROOT, FILLED_REVIEW_ARCHIVE)

    candidate = pd.read_csv(CANDIDATE_PATH)
    filled = pd.read_excel(FILLED_REVIEW_ROOT)
    filled["round11_id"] = filled["round11_id"].astype(str)
    candidate["round11_id"] = candidate["round11_id"].astype(str)

    final = candidate.copy()
    final["final_source"] = "majority_clean"
    final["final_adjudication_notes"] = ""
    final["final_other_subtype"] = final.get("resolved_other_subtype", "no_other")
    invalid_rows: list[dict[str, Any]] = []

    filled_by_id = filled.set_index("round11_id", drop=False)
    for idx, row in final.iterrows():
        round11_id = str(row["round11_id"])
        if round11_id in filled_by_id.index:
            adjud = filled_by_id.loc[round11_id]
            label_set, invalid = normalize_label_set(
                adjud.get("final_multi_label_set", ""),
                adjud.get("final_primary_label", ""),
                adjud.get("final_secondary_label", ""),
                adjud.get("final_third_label", ""),
            )
            is_complaint, primary, secondary, third = labels_to_columns(label_set)
            entered_is_complaint = norm_yes_no(adjud.get("final_is_complaint", ""))
            if entered_is_complaint and entered_is_complaint != is_complaint:
                invalid.append(f"is_complaint_mismatch:{entered_is_complaint}_vs_{is_complaint}")
            other_subtype = clean(adjud.get("final_other_subtype", "")).lower().replace("-", "_").replace(" ", "_") or "no_other"
            other_subtype = OTHER_SUBTYPE_ALIASES.get(other_subtype, other_subtype)
            if "other" not in label_set.split(";"):
                other_subtype = "no_other"
            if other_subtype not in OTHER_SUBTYPES:
                invalid.append(f"other_subtype:{other_subtype}")
            if invalid:
                invalid_rows.append({"round11_id": round11_id, "invalid": ";".join(invalid)})
            final.at[idx, "resolved_is_complaint"] = is_complaint
            final.at[idx, "resolved_primary_label"] = primary
            final.at[idx, "resolved_secondary_label"] = secondary
            final.at[idx, "resolved_third_label"] = third
            final.at[idx, "resolved_multi_label_set"] = label_set
            final.at[idx, "resolved_is_multi_label"] = "yes" if ";" in label_set and label_set != NO_COMPLAINT else "no"
            final.at[idx, "final_other_subtype"] = other_subtype
            final.at[idx, "needs_human_adjudication"] = False
            final.at[idx, "final_source"] = "user_adjudicated"
            final.at[idx, "final_adjudication_notes"] = clean(adjud.get("adjudication_notes", ""))

    final["final_label_count"] = final["resolved_multi_label_set"].fillna("").astype(str).apply(
        lambda value: 0 if value in {"", NO_COMPLAINT} else len([label for label in value.split(";") if label])
    )
    final["final_is_new_unannotated_candidate"] = final["source_split"].astype(str).eq("new_unannotated_candidate")
    final["final_is_existing_train_repair"] = final["source_split"].astype(str).eq("round9_train_existing_gold")

    invalid_df = pd.DataFrame(invalid_rows)
    if not invalid_df.empty:
        invalid_df.to_csv(ROUND_DIR / "round11_final_gold_validation_warnings.csv", index=False, encoding="utf-8-sig")

    final.to_csv(ROUND_DIR / "round11_final_gold.csv", index=False, encoding="utf-8-sig")
    final_train = final[final["source_split"].isin(["new_unannotated_candidate", "round9_train_existing_gold"])].copy()
    final_train.to_csv(ROUND_DIR / "round11_final_gold_train_candidates.csv", index=False, encoding="utf-8-sig")

    label_dist = (
        final["resolved_multi_label_set"]
        .value_counts()
        .rename_axis("final_multi_label_set")
        .reset_index(name="row_count")
    )
    source_dist = (
        final.groupby(["source_split", "resolved_multi_label_set"])
        .size()
        .reset_index(name="row_count")
        .sort_values(["source_split", "row_count"], ascending=[True, False])
    )
    subtype_dist = (
        final["final_other_subtype"].value_counts().rename_axis("final_other_subtype").reset_index(name="row_count")
    )
    summary = pd.DataFrame(
        [
            {"metric": "total_rows", "value": len(final)},
            {"metric": "user_adjudicated_rows", "value": int(final["final_source"].eq("user_adjudicated").sum())},
            {"metric": "majority_clean_rows", "value": int(final["final_source"].eq("majority_clean").sum())},
            {"metric": "no_complaint_rows", "value": int(final["resolved_multi_label_set"].eq(NO_COMPLAINT).sum())},
            {"metric": "complaint_rows", "value": int(final["resolved_multi_label_set"].ne(NO_COMPLAINT).sum())},
            {"metric": "multi_label_rows", "value": int(final["resolved_is_multi_label"].eq("yes").sum())},
            {"metric": "new_unannotated_candidate_rows", "value": int(final["source_split"].eq("new_unannotated_candidate").sum())},
            {"metric": "existing_train_repair_rows", "value": int(final["source_split"].eq("round9_train_existing_gold").sum())},
            {"metric": "validation_warning_rows", "value": len(invalid_df)},
        ]
    )

    write_excel(
        ROUND_DIR / "round11_final_gold.xlsx",
        {
            "final_gold": final,
            "summary": summary,
            "label_distribution": label_dist,
            "source_label_distribution": source_dist,
            "other_subtypes": subtype_dist,
            "validation_warnings": invalid_df if not invalid_df.empty else pd.DataFrame(columns=["round11_id", "invalid"]),
        },
    )

    report = {
        "total_rows": int(len(final)),
        "user_adjudicated_rows": int(final["final_source"].eq("user_adjudicated").sum()),
        "majority_clean_rows": int(final["final_source"].eq("majority_clean").sum()),
        "no_complaint_rows": int(final["resolved_multi_label_set"].eq(NO_COMPLAINT).sum()),
        "complaint_rows": int(final["resolved_multi_label_set"].ne(NO_COMPLAINT).sum()),
        "multi_label_rows": int(final["resolved_is_multi_label"].eq("yes").sum()),
        "new_unannotated_candidate_rows": int(final["source_split"].eq("new_unannotated_candidate").sum()),
        "existing_train_repair_rows": int(final["source_split"].eq("round9_train_existing_gold").sum()),
        "validation_warning_rows": int(len(invalid_df)),
        "label_distribution_top20": final["resolved_multi_label_set"].value_counts().head(20).to_dict(),
        "outputs": {
            "round11_final_gold_csv": str((ROUND_DIR / "round11_final_gold.csv").relative_to(ROOT)),
            "round11_final_gold_xlsx": str((ROUND_DIR / "round11_final_gold.xlsx").relative_to(ROOT)),
            "round11_train_candidates_csv": str((ROUND_DIR / "round11_final_gold_train_candidates.csv").relative_to(ROOT)),
        },
    }
    (ROUND_DIR / "round11_final_gold_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
