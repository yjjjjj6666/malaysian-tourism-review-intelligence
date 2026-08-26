from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "data" / "new_audit_like_2026"
ANNOTATION_DIR = BASE_DIR / "annotation"
RAW_DIR = ANNOTATION_DIR / "raw_annotator_submissions"
CANDIDATE_GOLD = ANNOTATION_DIR / "round10_majority_vote_candidate_gold.csv"
FILLED_REVIEW = ROOT / "round10_conflict_review_filled.xlsx"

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
        "transport": "location_access",
        "locationaccess": "location_access",
        "clean": "cleanliness",
        "hygiene": "cleanliness",
        "price": "value",
        "pricing": "value",
        "cost": "value",
        "refund": "value",
        "staff": "service",
        "queue": "service",
        "waiting": "service",
        "customer_service": "service",
        "support": "service",
        "no_secondary": "",
    }
    label = aliases.get(label, label)
    if label in NO_SECONDARY:
        return ""
    return label if label in VALID_LABELS else label


def normalize_label_set(primary: object = "", secondary: object = "", third: object = "", label_set: object = "") -> tuple[str, list[str]]:
    labels: list[str] = []
    invalid: list[str] = []

    def add(raw: object) -> None:
        if raw is None or pd.isna(raw):
            return
        text = str(raw).strip()
        if not text or text.lower() in NO_SECONDARY:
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

    add(label_set)
    add(primary)
    add(secondary)
    add(third)
    ordered = [label for label in LABEL_ORDER if label in labels]
    return ";".join(ordered), invalid


def split_label_set(label_set: str) -> tuple[str, str, str, str, int]:
    parts = [part for part in str(label_set or "").split(";") if part]
    return (
        parts[0] if len(parts) >= 1 else "",
        parts[1] if len(parts) >= 2 else "no_secondary",
        parts[2] if len(parts) >= 3 else "no_secondary",
        "yes" if len(parts) >= 2 else "no",
        len(parts),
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
                if header in {"review_text", "annotator_label_sets", "label_vote_detail", "adjudication_notes"}:
                    width = 68
                ws.column_dimensions[col[0].column_letter].width = width
            for row in ws.iter_rows():
                for cell in row:
                    cell.alignment = cell.alignment.copy(wrap_text=True, vertical="top")


def main() -> int:
    if not CANDIDATE_GOLD.exists():
        raise FileNotFoundError(f"Missing candidate gold file: {CANDIDATE_GOLD}")
    if not FILLED_REVIEW.exists():
        raise FileNotFoundError(f"Missing filled conflict review file: {FILLED_REVIEW}")

    candidate = pd.read_csv(CANDIDATE_GOLD).fillna("")
    filled = pd.read_excel(FILLED_REVIEW, sheet_name="conflicts_to_review").fillna("")

    updates: dict[str, dict[str, object]] = {}
    invalid_rows = []
    for _, row in filled.iterrows():
        new_audit_id = str(row.get("new_audit_id", "")).strip()
        label_set, invalid = normalize_label_set(
            primary=row.get("final_primary_topic", ""),
            secondary=row.get("final_secondary_topic", ""),
            third=row.get("final_third_topic", ""),
            label_set=row.get("final_multi_label_set", ""),
        )
        if invalid or not label_set:
            invalid_rows.append({"new_audit_id": new_audit_id, "invalid": ";".join(invalid), "label_set": label_set})
            continue
        primary, secondary, third, is_multi, label_count = split_label_set(label_set)
        updates[new_audit_id] = {
            "resolved_multi_label_set": label_set,
            "resolved_primary_topic": primary,
            "resolved_secondary_topic": secondary,
            "resolved_third_topic": third,
            "resolved_is_multi_label": is_multi,
            "resolved_label_count": label_count,
            "resolution_method": "user_adjudicated",
            "needs_human_adjudication": False,
            "adjudication_notes": row.get("adjudication_notes", ""),
        }
    if invalid_rows:
        raise ValueError(f"Invalid conflict adjudication rows: {invalid_rows}")

    final = candidate.copy()
    for idx, row in final.iterrows():
        new_audit_id = str(row["new_audit_id"])
        if new_audit_id in updates:
            for col, value in updates[new_audit_id].items():
                final.at[idx, col] = value

    final["needs_human_adjudication"] = False
    final["final_multi_label_set"] = final["resolved_multi_label_set"].astype(str)
    final["final_primary_topic"] = final["resolved_primary_topic"].astype(str)
    final["final_secondary_topic"] = final["resolved_secondary_topic"].astype(str).replace({"": "no_secondary"})
    final["final_third_topic"] = final["resolved_third_topic"].astype(str).replace({"": "no_secondary"})
    final["final_is_multi_label"] = final["resolved_is_multi_label"].astype(str)
    final["final_label_count"] = final["final_multi_label_set"].map(lambda value: len([part for part in str(value).split(";") if part]))

    for label in LABEL_ORDER:
        final[f"ml_{label}"] = final["final_multi_label_set"].map(lambda value, item=label: int(item in str(value).split(";")))

    output_csv = ANNOTATION_DIR / "round10_new_audit_like_gold.csv"
    output_xlsx = ANNOTATION_DIR / "round10_new_audit_like_gold.xlsx"
    train_ready_csv = ANNOTATION_DIR / "round10_new_audit_like_eval_ready.csv"
    final.to_csv(output_csv, index=False, encoding="utf-8-sig")

    eval_ready = pd.DataFrame(
        {
            "row_num": final["new_audit_id"],
            "text": final["review_text"],
            "primary_label": final["final_primary_topic"],
            "secondary_topic_optional": final["final_secondary_topic"],
            "third_topic_optional": final["final_third_topic"],
            "multi_label_set": final["final_multi_label_set"],
            "lang_group_final": final["language"],
            "domain": final["domain"],
            "platform": final["platform"],
            "source_item": final["source_item"],
            "rating": final["rating"],
        }
    )
    for label in LABEL_ORDER:
        eval_ready[f"ml_{label}"] = final[f"ml_{label}"]
    eval_ready.to_csv(train_ready_csv, index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(
        [
            {"metric": "total_rows", "value": int(len(final))},
            {"metric": "user_adjudicated_rows", "value": int(len(updates))},
            {"metric": "multi_label_rows", "value": int((final["final_is_multi_label"] == "yes").sum())},
            {"metric": "single_label_rows", "value": int((final["final_is_multi_label"] == "no").sum())},
            {"metric": "mean_label_cardinality", "value": float(final["final_label_count"].mean())},
        ]
    )
    label_counts = pd.DataFrame(
        [{"label": label, "positive_count": int(final[f"ml_{label}"].sum())} for label in LABEL_ORDER]
    )
    platform_counts = final["platform"].value_counts(dropna=False).reset_index()
    platform_counts.columns = ["platform", "rows"]
    language_counts = final["language"].fillna("unknown").replace({"": "unknown"}).value_counts(dropna=False).reset_index()
    language_counts.columns = ["language", "rows"]

    write_excel(
        output_xlsx,
        {
            "final_gold": final,
            "eval_ready": eval_ready,
            "summary": summary,
            "label_counts": label_counts,
            "platform_counts": platform_counts,
            "language_counts": language_counts,
        },
    )

    report = {
        "total_rows": int(len(final)),
        "user_adjudicated_rows": int(len(updates)),
        "multi_label_rows": int((final["final_is_multi_label"] == "yes").sum()),
        "single_label_rows": int((final["final_is_multi_label"] == "no").sum()),
        "mean_label_cardinality": float(final["final_label_count"].mean()),
        "resolution_method_counts": final["resolution_method"].value_counts().to_dict(),
        "label_positive_counts": {row["label"]: int(row["positive_count"]) for _, row in label_counts.iterrows()},
        "platform_counts": dict(zip(platform_counts["platform"], platform_counts["rows"])),
        "language_counts": dict(zip(language_counts["language"], language_counts["rows"])),
        "outputs": {
            "final_gold_csv": str(output_csv.relative_to(ROOT)),
            "final_gold_xlsx": str(output_xlsx.relative_to(ROOT)),
            "eval_ready_csv": str(train_ready_csv.relative_to(ROOT)),
        },
    }
    (ANNOTATION_DIR / "round10_new_audit_like_gold_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    lines = [
        "# Round 10 New Audit Like Gold Report",
        "",
        f"- Total rows: {report['total_rows']}",
        f"- User adjudicated rows: {report['user_adjudicated_rows']}",
        f"- Multi-label rows: {report['multi_label_rows']}",
        f"- Single-label rows: {report['single_label_rows']}",
        f"- Mean label cardinality: {report['mean_label_cardinality']:.3f}",
        "",
        "## Label counts",
        "",
    ]
    for key, value in report["label_positive_counts"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Platform counts", ""])
    for key, value in report["platform_counts"].items():
        lines.append(f"- {key}: {value}")
    (ANNOTATION_DIR / "round10_new_audit_like_gold_report.md").write_text("\n".join(lines), encoding="utf-8")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = RAW_DIR / FILLED_REVIEW.name
    if not archive_path.exists():
        shutil.copy2(FILLED_REVIEW, archive_path)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
