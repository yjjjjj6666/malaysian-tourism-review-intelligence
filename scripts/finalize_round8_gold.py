from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "p2_round8_targeted_repair"
FILLED_CONFLICTS = ROOT / "round8_conflict_review_filled.xlsx"

VALID_LABELS = {
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
}
LABEL_ORDER = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
NO_SECONDARY = {"", "nan", "none", "no_secondary", "no secondary", "no-secondary", "no", "n/a", "na"}


def normalize_label(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    label = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "facility": "facility_condition",
        "facilities": "facility_condition",
        "facility_conditions": "facility_condition",
        "facilitycondition": "facility_condition",
        "location": "location_access",
        "access": "location_access",
        "locationaccess": "location_access",
        "clean": "cleanliness",
        "hygiene": "cleanliness",
        "price": "value",
        "pricing": "value",
        "cost": "value",
        "staff": "service",
        "queue": "service",
        "waiting": "service",
    }
    label = aliases.get(label, label)
    if label in NO_SECONDARY:
        return ""
    return label


def normalize_set(value: object, primary: object = "", secondary: object = "", third: object = "") -> tuple[str, list[str]]:
    labels: list[str] = []
    invalid: list[str] = []

    def add(raw: object) -> None:
        if raw is None or pd.isna(raw):
            return
        text = str(raw).strip()
        if not text:
            return
        for part in text.replace(",", ";").replace("|", ";").replace("/", ";").split(";"):
            label = normalize_label(part)
            if not label:
                continue
            if label in VALID_LABELS:
                if label not in labels:
                    labels.append(label)
            else:
                invalid.append(part.strip())

    add(value)
    add(primary)
    add(secondary)
    add(third)
    ordered = [label for label in LABEL_ORDER if label in labels]
    return ";".join(ordered), invalid


def read_filled_conflicts() -> pd.DataFrame:
    if not FILLED_CONFLICTS.exists():
        raise FileNotFoundError(FILLED_CONFLICTS)
    filled = pd.read_excel(FILLED_CONFLICTS, sheet_name="conflicts_to_review")
    required = [
        "annotation_id",
        "final_primary_label",
        "final_secondary_label",
        "final_third_label",
        "final_multi_label_set",
        "final_is_multi_label",
    ]
    missing = [col for col in required if col not in filled.columns]
    if missing:
        raise ValueError(f"Missing required columns in filled conflict file: {missing}")
    return filled


def build_adjudications(filled: pd.DataFrame) -> dict[str, dict[str, object]]:
    invalid_rows = []
    adjudicated: dict[str, dict[str, object]] = {}
    for _, row in filled.iterrows():
        annotation_id = str(row.get("annotation_id", "")).strip()
        if not annotation_id:
            invalid_rows.append({"annotation_id": annotation_id, "issue": "missing annotation_id"})
            continue
        label_set, invalid = normalize_set(
            row.get("final_multi_label_set", ""),
            row.get("final_primary_label", ""),
            row.get("final_secondary_label", ""),
            row.get("final_third_label", ""),
        )
        if invalid or not label_set:
            invalid_rows.append(
                {
                    "annotation_id": annotation_id,
                    "issue": "invalid or empty final labels",
                    "invalid": invalid,
                    "label_set": label_set,
                }
            )
            continue
        labels = label_set.split(";")
        adjudicated[annotation_id] = {
            "resolved_multi_label_set": label_set,
            "resolved_primary_label": labels[0],
            "resolved_secondary_label": labels[1] if len(labels) >= 2 else "no_secondary",
            "resolved_third_label": labels[2] if len(labels) >= 3 else "no_secondary",
            "resolved_is_multi_label": "yes" if len(labels) >= 2 else "no",
            "resolution_method": "user_adjudicated",
            "needs_human_adjudication": False,
            "adjudication_notes": row.get("adjudication_notes", ""),
        }
    if invalid_rows:
        raise ValueError(f"Invalid adjudication rows: {invalid_rows}")
    return adjudicated


def write_final_workbook(final: pd.DataFrame, train_ready: pd.DataFrame) -> None:
    with pd.ExcelWriter(OUT_DIR / "round8_final_gold_250.xlsx", engine="openpyxl") as writer:
        final.to_excel(writer, sheet_name="final_gold", index=False)
        train_ready.to_excel(writer, sheet_name="train_ready", index=False)
        summary = pd.DataFrame(
            [
                {"metric": "total_rows", "value": len(final)},
                {"metric": "user_adjudicated_rows", "value": int(final["resolution_method"].eq("user_adjudicated").sum())},
                {"metric": "multi_label_rows", "value": int(final["round8_final_is_multi_label"].eq("yes").sum())},
                {"metric": "single_label_rows", "value": int(final["round8_final_is_multi_label"].eq("no").sum())},
            ]
        )
        summary.to_excel(writer, sheet_name="summary", index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                header = str(col[0].value or "")
                width = min(max(len(header) + 2, 12), 60)
                if header in {"text", "repair_tags", "adjudication_notes", "annotator_label_sets", "label_vote_detail"}:
                    width = 55
                ws.column_dimensions[col[0].column_letter].width = width
            for row in ws.iter_rows():
                for cell in row:
                    cell.alignment = cell.alignment.copy(wrap_text=True, vertical="top")


def main() -> None:
    candidate_path = OUT_DIR / "round8_majority_vote_candidate_gold.csv"
    if not candidate_path.exists():
        raise FileNotFoundError(candidate_path)
    candidate = pd.read_csv(candidate_path)
    filled = read_filled_conflicts()
    adjudicated = build_adjudications(filled)

    final = candidate.copy()
    applied = 0
    for idx, row in final.iterrows():
        annotation_id = str(row["annotation_id"]).strip()
        if annotation_id not in adjudicated:
            continue
        for key, value in adjudicated[annotation_id].items():
            final.at[idx, key] = value
        applied += 1

    if applied != len(adjudicated):
        raise ValueError(f"Applied {applied} adjudications but expected {len(adjudicated)}")
    if final["needs_human_adjudication"].astype(bool).any():
        remaining = final[final["needs_human_adjudication"].astype(bool)]["annotation_id"].tolist()
        raise ValueError(f"Still needs adjudication: {remaining}")

    final["round8_final_primary_label"] = final["resolved_primary_label"]
    final["round8_final_secondary_label"] = final["resolved_secondary_label"]
    final["round8_final_third_label"] = final["resolved_third_label"]
    final["round8_final_multi_label_set"] = final["resolved_multi_label_set"]
    final["round8_final_is_multi_label"] = final["resolved_is_multi_label"]

    train_cols = [
        "annotation_id",
        "split",
        "row_num",
        "lang_group_final",
        "domain",
        "text",
        "round8_final_primary_label",
        "round8_final_secondary_label",
        "round8_final_third_label",
        "round8_final_multi_label_set",
        "round8_final_is_multi_label",
        "resolution_method",
        "old_multi_label_set",
        "my_stable_pred_set",
        "stable_false_positives",
        "stable_false_negatives",
        "repair_tags",
    ]
    train_ready = final[[col for col in train_cols if col in final.columns]].copy()

    final.to_csv(OUT_DIR / "round8_final_gold_250.csv", index=False)
    train_ready.to_csv(OUT_DIR / "round8_train_ready_final_250.csv", index=False)
    write_final_workbook(final, train_ready)

    report = {
        "total_rows": int(len(final)),
        "user_adjudicated_rows": int(applied),
        "remaining_needs_adjudication": int(final["needs_human_adjudication"].astype(bool).sum()),
        "resolution_method_counts": final["resolution_method"].value_counts().to_dict(),
        "final_label_set_distribution_top30": final["round8_final_multi_label_set"].value_counts().head(30).to_dict(),
        "multi_label_rows": int(final["round8_final_is_multi_label"].eq("yes").sum()),
        "single_label_rows": int(final["round8_final_is_multi_label"].eq("no").sum()),
    }
    (OUT_DIR / "round8_final_gold_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
