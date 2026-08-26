from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "p2_round9_targeted_repair"
FILLED_REVIEW = ROOT / "round9_conflict_review_filled.xlsx"
CANDIDATE_GOLD = OUT_DIR / "round9_majority_vote_candidate_gold.csv"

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
    return label if label in VALID_LABELS else label


def normalize_label_set(value: object, primary: object = "", secondary: object = "", third: object = "") -> tuple[str, list[str]]:
    labels: list[str] = []
    invalid: list[str] = []

    def add(raw: object) -> None:
        if raw is None or pd.isna(raw):
            return
        text = str(raw).strip()
        if not text or text.lower() in {"no_secondary", "none", "nan", "no", "na", "n/a"}:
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


def split_label_set(label_set: str) -> tuple[str, str, str, str]:
    parts = [part for part in str(label_set).split(";") if part]
    return (
        parts[0] if len(parts) >= 1 else "",
        parts[1] if len(parts) >= 2 else "no_secondary",
        parts[2] if len(parts) >= 3 else "no_secondary",
        "yes" if len(parts) >= 2 else "no",
    )


def write_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for sheet_name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                header = str(col[0].value or "")
                width = min(max(len(header) + 2, 12), 70)
                if header in {"text", "annotator_label_sets", "label_vote_detail", "repair_tags", "adjudication_notes"}:
                    width = 60
                ws.column_dimensions[col[0].column_letter].width = width
            for row in ws.iter_rows():
                for cell in row:
                    cell.alignment = cell.alignment.copy(wrap_text=True, vertical="top")


def main() -> None:
    if not CANDIDATE_GOLD.exists():
        raise FileNotFoundError(CANDIDATE_GOLD)
    if not FILLED_REVIEW.exists():
        raise FileNotFoundError(FILLED_REVIEW)

    candidate = pd.read_csv(CANDIDATE_GOLD)
    filled = pd.read_excel(FILLED_REVIEW, sheet_name=0)

    filled_updates = {}
    invalid_rows = []
    for _, row in filled.iterrows():
        annotation_id = str(row.get("annotation_id", "")).strip()
        label_set, invalid = normalize_label_set(
            row.get("final_multi_label_set", ""),
            row.get("final_primary_label", ""),
            row.get("final_secondary_label", ""),
            row.get("final_third_label", ""),
        )
        if invalid or not label_set:
            invalid_rows.append({"annotation_id": annotation_id, "invalid": ";".join(invalid), "label_set": label_set})
            continue
        primary, secondary, third, is_multi = split_label_set(label_set)
        filled_updates[annotation_id] = {
            "resolved_multi_label_set": label_set,
            "resolved_primary_label": primary,
            "resolved_secondary_label": secondary,
            "resolved_third_label": third,
            "resolved_is_multi_label": is_multi,
            "resolution_method": "user_adjudicated",
            "needs_human_adjudication": False,
            "adjudication_notes": row.get("adjudication_notes", ""),
        }

    if invalid_rows:
        raise ValueError(f"Invalid adjudication rows: {invalid_rows}")

    final = candidate.copy()
    for idx, row in final.iterrows():
        annotation_id = str(row["annotation_id"])
        if annotation_id in filled_updates:
            for col, value in filled_updates[annotation_id].items():
                final.at[idx, col] = value

    remaining = final["needs_human_adjudication"].astype(str).str.lower().isin(["true", "1", "yes"]).sum()
    if remaining:
        remaining_ids = final.loc[
            final["needs_human_adjudication"].astype(str).str.lower().isin(["true", "1", "yes"]),
            "annotation_id",
        ].tolist()
        raise ValueError(f"Still has unresolved adjudication rows: {remaining_ids}")

    final["final_multi_label_set"] = final["resolved_multi_label_set"]
    final["final_primary_label"] = final["resolved_primary_label"]
    final["final_secondary_label"] = final["resolved_secondary_label"]
    final["final_third_label"] = final["resolved_third_label"]
    final["final_is_multi_label"] = final["resolved_is_multi_label"]
    final["final_label_count"] = final["final_multi_label_set"].fillna("").astype(str).map(lambda value: len([x for x in value.split(";") if x]))

    final.to_csv(OUT_DIR / "round9_final_gold_263.csv", index=False, encoding="utf-8-sig")
    final.to_csv(OUT_DIR / "round9_train_ready_final_263.csv", index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(
        [
            {"metric": "total_rows", "value": len(final)},
            {"metric": "user_adjudicated_rows", "value": len(filled_updates)},
            {"metric": "remaining_conflicts", "value": 0},
            {"metric": "multi_label_rows", "value": int(final["final_is_multi_label"].eq("yes").sum())},
            {"metric": "single_label_rows", "value": int(final["final_is_multi_label"].eq("no").sum())},
        ]
    )
    label_rows = []
    for label in LABEL_ORDER:
        count = final["final_multi_label_set"].fillna("").astype(str).map(lambda value: label in value.split(";")).sum()
        label_rows.append({"label": label, "positive_count": int(count)})
    label_counts = pd.DataFrame(label_rows)

    write_excel(
        OUT_DIR / "round9_final_gold_263.xlsx",
        {
            "final_gold": final,
            "summary": summary,
            "label_counts": label_counts,
        },
    )

    report = {
        "total_rows": int(len(final)),
        "user_adjudicated_rows": int(len(filled_updates)),
        "remaining_conflicts": 0,
        "resolution_method_counts": final["resolution_method"].value_counts().to_dict(),
        "multi_label_rows": int(final["final_is_multi_label"].eq("yes").sum()),
        "single_label_rows": int(final["final_is_multi_label"].eq("no").sum()),
        "label_positive_counts": {row["label"]: int(row["positive_count"]) for _, row in label_counts.iterrows()},
    }
    (OUT_DIR / "round9_final_gold_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    archive = OUT_DIR / "raw_annotator_submissions" / FILLED_REVIEW.name
    try:
        shutil.move(str(FILLED_REVIEW), str(archive))
        report["filled_review_archived_to"] = str(archive.relative_to(ROOT))
        (OUT_DIR / "round9_final_gold_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    except PermissionError:
        shutil.copy2(str(FILLED_REVIEW), str(archive))

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
