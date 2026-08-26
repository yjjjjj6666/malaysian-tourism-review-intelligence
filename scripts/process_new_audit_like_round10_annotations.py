from __future__ import annotations

import csv
import json
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "data" / "new_audit_like_2026"
ANNOTATION_DIR = BASE_DIR / "annotation"
RAW_DIR = ANNOTATION_DIR / "raw_annotator_submissions"
SOURCE_WORKBOOK = ANNOTATION_DIR / "new_audit_like_round10_annotation_worksheet.xlsx"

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
NO_SECONDARY = {
    "",
    "nan",
    "none",
    "no_secondary",
    "no secondary",
    "no-secondary",
    "no",
    "n/a",
    "na",
}


def normalize_label(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    label = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "facility": "facility_condition",
        "facilities": "facility_condition",
        "facility_conditions": "facility_condition",
        "facilitycondition": "facility_condition",
        "facility_issue": "facility_condition",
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


def discover_annotation_files() -> list[tuple[str, Path]]:
    candidates = []
    for path in ROOT.iterdir():
        if not path.is_file() or path.suffix.lower() not in {".xlsx", ".txt"}:
            continue
        name = path.name.lower()
        if "round10" in name or "个人" in path.name:
            if path.name in {"1.xlsx", "2.xlsx", "3.txt", "4.xlsx", "5.xlsx"}:
                continue
            candidates.append(path)

    annotator_rules = [
        ("annotator_1", ["第一个人", "filled"]),
        ("annotator_2", ["第二个人", "completed"]),
        ("annotator_3", ["第三个人"]),
        ("annotator_4", ["第四个人"]),
        ("annotator_5", ["第五个人", "annotated_round10"]),
    ]
    selected: dict[str, Path] = {}
    for annotator_id, markers in annotator_rules:
        matches = [path for path in candidates if any(marker in path.name for marker in markers)]
        if matches:
            selected[annotator_id] = sorted(matches, key=lambda item: item.stat().st_mtime, reverse=True)[0]

    missing = [annotator_id for annotator_id, _markers in annotator_rules if annotator_id not in selected]
    if missing:
        raise FileNotFoundError(f"Missing Round 10 annotation files for {missing}. Found: {[p.name for p in candidates]}")
    return sorted(selected.items(), key=lambda pair: pair[0])


def read_txt_annotation(path: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        expected = len(header)
        for raw in reader:
            if not raw or not str(raw[0]).strip():
                continue
            if len(raw) < expected:
                raw = raw + [""] * (expected - len(raw))
            elif len(raw) > expected:
                raw = raw[: expected - 1] + [",".join(raw[expected - 1 :])]
            rows.append(dict(zip(header, raw)))
    return pd.DataFrame(rows)


def read_annotation_file(annotator_id: str, path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        xl = pd.ExcelFile(path)
        if "new_audit_like_annotation" in xl.sheet_names:
            sheet_name = "new_audit_like_annotation"
        elif "Sheet1" in xl.sheet_names:
            sheet_name = "Sheet1"
        else:
            sheet_name = xl.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet_name).fillna("")
    elif path.suffix.lower() == ".txt":
        df = read_txt_annotation(path).fillna("")
    else:
        raise ValueError(f"Unsupported annotation file: {path}")

    required = [
        "new_audit_id",
        "round10_primary_topic",
        "round10_secondary_topic_optional",
        "round10_third_topic_optional",
        "is_multi_label",
        "annotator_confidence",
        "needs_discussion",
        "annotation_notes",
    ]
    for col in required:
        if col not in df.columns:
            df[col] = ""

    rows = []
    for _, row in df.iterrows():
        new_audit_id = str(row.get("new_audit_id", "")).strip()
        if not new_audit_id.startswith("newaud_"):
            continue
        label_set, invalid = normalize_label_set(
            primary=row.get("round10_primary_topic", ""),
            secondary=row.get("round10_secondary_topic_optional", ""),
            third=row.get("round10_third_topic_optional", ""),
        )
        rows.append(
            {
                "annotator_id": annotator_id,
                "source_file": path.name,
                "new_audit_id": new_audit_id,
                "primary_label_raw": row.get("round10_primary_topic", ""),
                "secondary_label_raw": row.get("round10_secondary_topic_optional", ""),
                "third_label_raw": row.get("round10_third_topic_optional", ""),
                "multi_label_set_norm": label_set,
                "label_count_norm": len(label_set.split(";")) if label_set else 0,
                "is_multi_label_raw": row.get("is_multi_label", ""),
                "is_multi_label_norm": "yes" if label_set and len(label_set.split(";")) >= 2 else "no",
                "annotator_confidence": str(row.get("annotator_confidence", "")).strip().lower(),
                "needs_discussion": str(row.get("needs_discussion", "")).strip().lower(),
                "annotator_notes": row.get("annotation_notes", ""),
                "invalid_labels": ";".join(invalid),
            }
        )
    return pd.DataFrame(rows)


def load_source_rows() -> pd.DataFrame:
    if not SOURCE_WORKBOOK.exists():
        raise FileNotFoundError(SOURCE_WORKBOOK)
    source = pd.read_excel(SOURCE_WORKBOOK, sheet_name="new_audit_like_annotation").fillna("")
    return source


def resolve_majority(group: pd.DataFrame) -> dict[str, object]:
    label_sets = [str(value) for value in group["multi_label_set_norm"].fillna("") if str(value).strip()]
    exact_counts = Counter(label_sets)
    top_exact, top_exact_count = exact_counts.most_common(1)[0] if exact_counts else ("", 0)

    label_votes = Counter()
    for label_set in label_sets:
        for label in label_set.split(";"):
            if label:
                label_votes[label] += 1

    majority_labels = [label for label in LABEL_ORDER if label_votes[label] >= 3]
    if not majority_labels and label_votes:
        max_vote = max(label_votes.values())
        majority_labels = [label for label in LABEL_ORDER if label_votes[label] == max_vote]

    invalid_vote_count = int(group["invalid_labels"].fillna("").astype(str).ne("").sum())
    empty_vote_count = int(group["multi_label_set_norm"].fillna("").astype(str).eq("").sum())
    discussion_count = int(group["needs_discussion"].fillna("").astype(str).str.lower().isin(["yes", "true", "1"]).sum())

    if top_exact_count >= 3 and invalid_vote_count == 0:
        resolved = top_exact
        method = "exact_majority"
    elif majority_labels and all(label_votes[label] >= 3 for label in majority_labels) and invalid_vote_count <= 1:
        resolved = ";".join(majority_labels)
        method = "label_majority"
    else:
        resolved = ";".join(majority_labels)
        method = "weak_or_tied_majority"

    primary, secondary, third, is_multi, label_count = split_label_set(resolved)
    annotator_sets = " || ".join(f"{row.annotator_id}:{row.multi_label_set_norm}" for row in group.itertuples())
    return {
        "resolved_multi_label_set": resolved,
        "resolved_primary_topic": primary,
        "resolved_secondary_topic": secondary,
        "resolved_third_topic": third,
        "resolved_is_multi_label": is_multi,
        "resolved_label_count": label_count,
        "resolution_method": method,
        "exact_majority_count": int(top_exact_count),
        "label_vote_detail": json.dumps(dict(label_votes), ensure_ascii=False),
        "annotator_label_sets": annotator_sets,
        "invalid_vote_count": invalid_vote_count,
        "empty_vote_count": empty_vote_count,
        "discussion_vote_count": discussion_count,
        "needs_human_adjudication": method == "weak_or_tied_majority" or invalid_vote_count >= 2 or not resolved,
    }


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
                if header in {"review_text", "annotator_label_sets", "label_vote_detail", "annotator_notes", "annotation_notes"}:
                    width = 68
                ws.column_dimensions[col[0].column_letter].width = width
            for row in ws.iter_rows():
                for cell in row:
                    cell.alignment = cell.alignment.copy(wrap_text=True, vertical="top")


def archive_submissions(files: list[tuple[str, Path]]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for annotator_id, path in files:
        dest = RAW_DIR / f"{annotator_id}_{path.name}"
        if not dest.exists():
            shutil.copy2(path, dest)


def main() -> int:
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    files = discover_annotation_files()
    archive_submissions(files)
    source = load_source_rows()

    vote_frames = [read_annotation_file(annotator_id, path) for annotator_id, path in files]
    votes = pd.concat(vote_frames, ignore_index=True)
    votes.to_csv(ANNOTATION_DIR / "round10_all_annotator_votes.csv", index=False, encoding="utf-8-sig")

    summaries = []
    for new_audit_id, group in votes.groupby("new_audit_id", sort=True):
        item = {"new_audit_id": new_audit_id, "annotator_count": int(group["annotator_id"].nunique())}
        item.update(resolve_majority(group))
        summaries.append(item)
    majority = pd.DataFrame(summaries)
    merged = source.merge(majority, on="new_audit_id", how="left")
    merged["needs_human_adjudication"] = merged["needs_human_adjudication"].fillna(True)
    merged["annotator_count"] = merged["annotator_count"].fillna(0).astype(int)
    merged["resolved_multi_label_set"] = merged["resolved_multi_label_set"].fillna("")

    merged.to_csv(ANNOTATION_DIR / "round10_majority_vote_candidate_gold.csv", index=False, encoding="utf-8-sig")

    conflicts = merged[
        (merged["needs_human_adjudication"].astype(str).str.lower().isin(["true", "1", "yes"]))
        | (merged["annotator_count"] < 5)
    ].copy()
    conflicts["final_primary_topic"] = conflicts["resolved_primary_topic"].fillna("")
    conflicts["final_secondary_topic"] = conflicts["resolved_secondary_topic"].fillna("no_secondary")
    conflicts["final_third_topic"] = conflicts["resolved_third_topic"].fillna("no_secondary")
    conflicts["final_multi_label_set"] = conflicts["resolved_multi_label_set"].fillna("")
    conflicts["final_is_multi_label"] = conflicts["resolved_is_multi_label"].fillna("no")
    conflicts["adjudication_notes"] = ""

    label_counts = []
    for label in LABEL_ORDER:
        count = merged["resolved_multi_label_set"].fillna("").astype(str).map(lambda value: label in value.split(";")).sum()
        label_counts.append({"label": label, "positive_count": int(count)})
    label_counts_df = pd.DataFrame(label_counts)

    summary = pd.DataFrame(
        [
            {"metric": "source_rows", "value": int(len(source))},
            {"metric": "vote_rows", "value": int(len(votes))},
            {"metric": "unique_items_with_votes", "value": int(votes["new_audit_id"].nunique())},
            {"metric": "candidate_gold_rows", "value": int(len(merged))},
            {"metric": "exact_majority_rows", "value": int((merged["resolution_method"] == "exact_majority").sum())},
            {"metric": "label_majority_rows", "value": int((merged["resolution_method"] == "label_majority").sum())},
            {"metric": "weak_or_tied_rows", "value": int((merged["resolution_method"] == "weak_or_tied_majority").sum())},
            {"metric": "human_adjudication_rows", "value": int(len(conflicts))},
            {"metric": "multi_label_candidate_rows", "value": int((merged["resolved_is_multi_label"] == "yes").sum())},
            {"metric": "single_label_candidate_rows", "value": int((merged["resolved_is_multi_label"] == "no").sum())},
        ]
    )

    write_excel(
        ANNOTATION_DIR / "round10_majority_vote_candidate_gold.xlsx",
        {
            "candidate_gold": merged,
            "summary": summary,
            "label_counts": label_counts_df,
            "all_votes": votes,
        },
    )
    write_excel(
        ANNOTATION_DIR / "round10_conflict_review_for_user.xlsx",
        {
            "conflicts_to_review": conflicts,
            "summary": summary,
            "label_counts": label_counts_df,
        },
    )

    report = {
        "source_rows": int(len(source)),
        "vote_rows": int(len(votes)),
        "unique_items_with_votes": int(votes["new_audit_id"].nunique()),
        "annotator_files": {annotator_id: path.name for annotator_id, path in files},
        "resolution_method_counts": merged["resolution_method"].fillna("missing").value_counts().to_dict(),
        "human_adjudication_rows": int(len(conflicts)),
        "label_positive_counts": {row["label"]: int(row["positive_count"]) for _, row in label_counts_df.iterrows()},
        "outputs": {
            "all_votes_csv": "data/new_audit_like_2026/annotation/round10_all_annotator_votes.csv",
            "candidate_gold_xlsx": "data/new_audit_like_2026/annotation/round10_majority_vote_candidate_gold.xlsx",
            "conflict_review_xlsx": "data/new_audit_like_2026/annotation/round10_conflict_review_for_user.xlsx",
        },
    }
    (ANNOTATION_DIR / "round10_annotation_merge_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Round 10 New Audit Like Annotation Merge Report",
        "",
        f"- Source rows: {report['source_rows']}",
        f"- Vote rows: {report['vote_rows']}",
        f"- Unique items with votes: {report['unique_items_with_votes']}",
        f"- Human adjudication rows: {report['human_adjudication_rows']}",
        "",
        "## Resolution methods",
        "",
    ]
    for key, value in report["resolution_method_counts"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Label positive counts", ""])
    for key, value in report["label_positive_counts"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Next step",
            "",
            "Review `round10_conflict_review_for_user.xlsx`. Fill the final label columns only for rows that need human adjudication. If you accept majority vote without manual review, use `round10_majority_vote_candidate_gold.xlsx` as the candidate gold source, but this is weaker than adjudication.",
            "",
        ]
    )
    (ANNOTATION_DIR / "round10_annotation_merge_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
