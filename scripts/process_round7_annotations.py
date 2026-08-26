from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "p2_round7_targeted_repair"
SOURCE_WORKSHEET = OUT_DIR / "round7_targeted_annotation_300_for_annotators.csv"
INTERNAL_KEYS = OUT_DIR / "round7_targeted_annotation_300_internal_keys.csv"

VALID_LABELS = {
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
}
NO_SECONDARY = {"", "nan", "none", "no_secondary", "no secondary", "no-secondary", "无", "无第二标签"}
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
        "facility_conditions": "facility_condition",
        "location": "location_access",
        "access": "location_access",
        "clean": "cleanliness",
        "price": "value",
        "pricing": "value",
        "no_secondary": "",
    }
    label = aliases.get(label, label)
    if label in NO_SECONDARY:
        return ""
    return label if label in VALID_LABELS else label


def normalize_label_set(value: object, primary: object = "", secondary: object = "", third: object = "") -> tuple[str, list[str]]:
    labels: list[str] = []
    invalid: list[str] = []

    def add(raw: object) -> None:
        if raw is None or pd.isna(raw):
            return
        text = str(raw).strip()
        if not text:
            return
        parts = []
        for chunk in text.replace(",", ";").replace("|", ";").split(";"):
            parts.append(chunk.strip())
        for part in parts:
            label = normalize_label(part)
            if not label:
                continue
            if label in VALID_LABELS:
                if label not in labels:
                    labels.append(label)
            else:
                invalid.append(part)

    add(value)
    add(primary)
    add(secondary)
    add(third)
    ordered = [label for label in LABEL_ORDER if label in labels]
    return ";".join(ordered), invalid


def read_txt_annotation(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        # Notes may contain commas, so split only the first seven separators.
        parts = line.split(",", 7)
        while len(parts) < 8:
            parts.append("")
        rows.append(
            {
                "annotation_id": parts[0],
                "round7_primary_label": parts[1],
                "round7_secondary_label": parts[2],
                "round7_third_label": parts[3],
                "round7_multi_label_set": parts[4],
                "is_multi_label": parts[5],
                "annotation_confidence": parts[6],
                "annotator_notes": parts[7],
            }
        )
    return pd.DataFrame(rows)


def discover_annotation_files() -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    txt_files = sorted(ROOT.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in txt_files:
        if "第一个人" in path.name:
            files.append(("annotator_1", path))
            break
    for path in ROOT.glob("round7*第二个人*.xlsx"):
        files.append(("annotator_2", path))
    for path in ROOT.glob("round7*第三人*.xlsx"):
        files.append(("annotator_3", path))
    for path in ROOT.glob("round7*第四个人*.csv"):
        files.append(("annotator_4", path))
    return files


def read_annotation_file(annotator_id: str, path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, sheet_name="annotation")
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() == ".txt":
        df = read_txt_annotation(path)
    else:
        raise ValueError(f"Unsupported annotation file: {path}")

    required = [
        "annotation_id",
        "round7_primary_label",
        "round7_secondary_label",
        "round7_third_label",
        "round7_multi_label_set",
        "is_multi_label",
        "annotation_confidence",
        "annotator_notes",
    ]
    for col in required:
        if col not in df.columns:
            df[col] = ""
    rows = []
    for _, row in df.iterrows():
        label_set, invalid = normalize_label_set(
            row.get("round7_multi_label_set", ""),
            row.get("round7_primary_label", ""),
            row.get("round7_secondary_label", ""),
            row.get("round7_third_label", ""),
        )
        rows.append(
            {
                "annotator_id": annotator_id,
                "source_file": path.name,
                "annotation_id": str(row.get("annotation_id", "")).strip(),
                "primary_label_raw": row.get("round7_primary_label", ""),
                "secondary_label_raw": row.get("round7_secondary_label", ""),
                "third_label_raw": row.get("round7_third_label", ""),
                "multi_label_set_raw": row.get("round7_multi_label_set", ""),
                "multi_label_set_norm": label_set,
                "label_count_norm": len(label_set.split(";")) if label_set else 0,
                "is_multi_label_raw": row.get("is_multi_label", ""),
                "is_multi_label_norm": "yes" if label_set and len(label_set.split(";")) >= 2 else "no",
                "annotation_confidence": str(row.get("annotation_confidence", "")).strip().lower(),
                "annotator_notes": row.get("annotator_notes", ""),
                "invalid_labels": ";".join(invalid),
            }
        )
    return pd.DataFrame(rows)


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

    resolved = ";".join(majority_labels)
    if top_exact_count >= 3:
        resolved = top_exact
        method = "exact_majority"
    elif majority_labels and all(label_votes[label] >= 3 for label in majority_labels):
        method = "label_majority"
    else:
        method = "weak_or_tied_majority"

    return {
        "resolved_multi_label_set": resolved,
        "resolved_primary_label": resolved.split(";")[0] if resolved else "",
        "resolved_secondary_label": resolved.split(";")[1] if len(resolved.split(";")) >= 2 else "no_secondary",
        "resolved_third_label": resolved.split(";")[2] if len(resolved.split(";")) >= 3 else "no_secondary",
        "resolved_is_multi_label": "yes" if resolved and len(resolved.split(";")) >= 2 else "no",
        "resolution_method": method,
        "exact_majority_count": int(top_exact_count),
        "label_vote_detail": json.dumps(dict(label_votes), ensure_ascii=False),
        "annotator_label_sets": " || ".join(label_sets),
        "needs_human_adjudication": method == "weak_or_tied_majority",
    }


def write_excel_outputs(final_df: pd.DataFrame, conflicts: pd.DataFrame) -> None:
    out_path = OUT_DIR / "round7_majority_vote_candidate_gold.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        final_df.to_excel(writer, sheet_name="candidate_gold", index=False)
        conflicts.to_excel(writer, sheet_name="needs_review", index=False)
        summary = pd.DataFrame(
            [
                {"metric": "total_rows", "value": len(final_df)},
                {"metric": "needs_human_adjudication", "value": int(final_df["needs_human_adjudication"].sum())},
                {"metric": "exact_majority_rows", "value": int(final_df["resolution_method"].eq("exact_majority").sum())},
                {"metric": "label_majority_rows", "value": int(final_df["resolution_method"].eq("label_majority").sum())},
                {"metric": "weak_or_tied_majority_rows", "value": int(final_df["resolution_method"].eq("weak_or_tied_majority").sum())},
            ]
        )
        summary.to_excel(writer, sheet_name="summary", index=False)
        for ws in writer.book.worksheets:
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                header = str(col[0].value or "")
                width = min(max(len(header) + 2, 12), 60)
                if header in {"text", "annotator_label_sets", "label_vote_detail", "annotator_notes"}:
                    width = 55
                ws.column_dimensions[col[0].column_letter].width = width


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = discover_annotation_files()
    if len(files) < 4:
        raise SystemExit(f"Expected 4 annotation files, found {len(files)}: {files}")

    frames = [read_annotation_file(annotator_id, path) for annotator_id, path in files]
    normalized = pd.concat(frames, ignore_index=True)
    normalized.to_csv(OUT_DIR / "round7_annotations_normalized_all.csv", index=False)

    source = pd.read_csv(SOURCE_WORKSHEET)
    internal = pd.read_csv(INTERNAL_KEYS)
    resolved_rows = []
    for annotation_id, group in normalized.groupby("annotation_id", sort=True):
        base = source[source["annotation_id"].astype(str).eq(str(annotation_id))]
        internal_row = internal[internal["row_num"].eq(int(base["row_num"].iloc[0]))] if not base.empty else pd.DataFrame()
        majority = resolve_majority(group)
        row = {}
        if not base.empty:
            row.update(base.iloc[0].to_dict())
        if not internal_row.empty:
            for col in [
                "my_correct_seed_count",
                "xlmr_correct_seed_count",
                "my_stable_pred_set",
                "xlmr_stable_pred_set",
                "my_max_score_mean",
                "priority_score",
            ]:
                if col in internal_row.columns:
                    row[col] = internal_row.iloc[0][col]
        row.update(majority)
        resolved_rows.append(row)

    final_df = pd.DataFrame(resolved_rows).sort_values("annotation_id").reset_index(drop=True)
    final_df.to_csv(OUT_DIR / "round7_majority_vote_candidate_gold.csv", index=False)
    conflicts = final_df[final_df["needs_human_adjudication"].astype(bool)].copy()
    conflicts.to_csv(OUT_DIR / "round7_conflict_adjudication_needed.csv", index=False)
    write_excel_outputs(final_df, conflicts)

    report = {
        "input_files": [{"annotator_id": annotator_id, "path": str(path)} for annotator_id, path in files],
        "n_annotators": int(normalized["annotator_id"].nunique()),
        "n_normalized_rows": int(len(normalized)),
        "n_unique_items": int(final_df["annotation_id"].nunique()),
        "resolution_method_counts": final_df["resolution_method"].value_counts().to_dict(),
        "needs_human_adjudication": int(final_df["needs_human_adjudication"].sum()),
        "invalid_label_rows": int(normalized["invalid_labels"].fillna("").astype(str).ne("").sum()),
        "resolved_label_distribution": final_df["resolved_multi_label_set"].value_counts().head(30).to_dict(),
    }
    (OUT_DIR / "round7_annotation_processing_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
