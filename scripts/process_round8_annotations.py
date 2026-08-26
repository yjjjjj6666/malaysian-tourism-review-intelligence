from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "p2_round8_targeted_repair"
SOURCE_WORKSHEET = OUT_DIR / "round8_targeted_annotation_250_for_annotators.csv"
INTERNAL_KEYS = OUT_DIR / "round8_targeted_annotation_250_internal_keys.csv"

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
        parts = text.replace(",", ";").replace("|", ";").replace("/", ";").split(";")
        for part in parts:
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


def read_txt_annotation(path: Path) -> pd.DataFrame:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        # The notes field may contain commas or unmatched quotes. Keep the first seven separators fixed.
        parts = line.split(",", 7)
        while len(parts) < 8:
            parts.append("")
        rows.append(
            {
                "annotation_id": parts[0].strip(),
                "round8_primary_label": parts[1].strip(),
                "round8_secondary_label": parts[2].strip(),
                "round8_third_label": parts[3].strip(),
                "round8_multi_label_set": parts[4].strip(),
                "is_multi_label": parts[5].strip(),
                "annotation_confidence": parts[6].strip(),
                "annotator_notes": parts[7].strip().strip('"'),
            }
        )
    return pd.DataFrame(rows)


def discover_annotation_files() -> list[tuple[str, Path]]:
    expected = [
        ("annotator_1", "*round8*第一个人标注*.xlsx"),
        ("annotator_2", "*第二个人标注*.txt"),
        ("annotator_3", "*round8*第三个人标注*.xlsx"),
        ("annotator_4", "*Round8*第四个人标注*.xlsx"),
    ]
    files: list[tuple[str, Path]] = []
    for annotator_id, pattern in expected:
        matches = [path for path in ROOT.glob(pattern) if path.is_file()]
        if not matches:
            raise FileNotFoundError(f"Missing {annotator_id} file matching {pattern}")
        # Prefer the latest file if there are multiple similarly named uploads.
        path = sorted(matches, key=lambda item: item.stat().st_mtime, reverse=True)[0]
        files.append((annotator_id, path))
    return files


def read_annotation_file(annotator_id: str, path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        xl = pd.ExcelFile(path)
        if "annotation" in xl.sheet_names:
            sheet_name = "annotation"
        elif "Annotated Data" in xl.sheet_names:
            sheet_name = "Annotated Data"
        else:
            sheet_name = xl.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet_name)
    elif path.suffix.lower() == ".txt":
        df = read_txt_annotation(path)
    else:
        raise ValueError(f"Unsupported annotation file: {path}")

    required = [
        "annotation_id",
        "round8_primary_label",
        "round8_secondary_label",
        "round8_third_label",
        "round8_multi_label_set",
        "is_multi_label",
        "annotation_confidence",
        "annotator_notes",
    ]
    for col in required:
        if col not in df.columns:
            df[col] = ""

    rows = []
    for _, row in df.iterrows():
        annotation_id = str(row.get("annotation_id", "")).strip()
        if not annotation_id.startswith("R8-"):
            continue
        label_set, invalid = normalize_label_set(
            row.get("round8_multi_label_set", ""),
            row.get("round8_primary_label", ""),
            row.get("round8_secondary_label", ""),
            row.get("round8_third_label", ""),
        )
        rows.append(
            {
                "annotator_id": annotator_id,
                "source_file": path.name,
                "annotation_id": annotation_id,
                "primary_label_raw": row.get("round8_primary_label", ""),
                "secondary_label_raw": row.get("round8_secondary_label", ""),
                "third_label_raw": row.get("round8_third_label", ""),
                "multi_label_set_raw": row.get("round8_multi_label_set", ""),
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

    if top_exact_count >= 3:
        resolved = top_exact
        method = "exact_majority"
    elif majority_labels and all(label_votes[label] >= 3 for label in majority_labels):
        resolved = ";".join(majority_labels)
        method = "label_majority"
    else:
        resolved = ";".join(majority_labels)
        method = "weak_or_tied_majority"

    parts = resolved.split(";") if resolved else []
    return {
        "resolved_multi_label_set": resolved,
        "resolved_primary_label": parts[0] if parts else "",
        "resolved_secondary_label": parts[1] if len(parts) >= 2 else "no_secondary",
        "resolved_third_label": parts[2] if len(parts) >= 3 else "no_secondary",
        "resolved_is_multi_label": "yes" if len(parts) >= 2 else "no",
        "resolution_method": method,
        "exact_majority_count": int(top_exact_count),
        "label_vote_detail": json.dumps(dict(label_votes), ensure_ascii=False),
        "annotator_label_sets": " || ".join(label_sets),
        "needs_human_adjudication": method == "weak_or_tied_majority",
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
                width = min(max(len(header) + 2, 12), 65)
                if header in {"text", "annotator_label_sets", "label_vote_detail", "annotator_notes", "repair_tags"}:
                    width = 58
                ws.column_dimensions[col[0].column_letter].width = width
            for row in ws.iter_rows():
                for cell in row:
                    cell.alignment = cell.alignment.copy(wrap_text=True, vertical="top")


def build_conflict_review(conflicts: pd.DataFrame, normalized: pd.DataFrame) -> pd.DataFrame:
    pivot = (
        normalized.pivot_table(
            index="annotation_id",
            columns="annotator_id",
            values="multi_label_set_norm",
            aggfunc="first",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    note_pivot = (
        normalized.pivot_table(
            index="annotation_id",
            columns="annotator_id",
            values="annotator_notes",
            aggfunc="first",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    note_pivot = note_pivot.rename(columns={col: f"{col}_notes" for col in note_pivot.columns if col != "annotation_id"})

    review = conflicts.merge(pivot, on="annotation_id", how="left").merge(note_pivot, on="annotation_id", how="left")
    review["final_primary_label"] = ""
    review["final_secondary_label"] = "no_secondary"
    review["final_third_label"] = "no_secondary"
    review["final_multi_label_set"] = ""
    review["final_is_multi_label"] = ""
    review["adjudication_notes"] = ""
    return review


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = discover_annotation_files()
    frames = [read_annotation_file(annotator_id, path) for annotator_id, path in files]
    normalized = pd.concat(frames, ignore_index=True)
    normalized.to_csv(OUT_DIR / "round8_annotations_normalized_all.csv", index=False)

    source = pd.read_csv(SOURCE_WORKSHEET)
    internal = pd.read_csv(INTERNAL_KEYS)
    source["annotation_id"] = source["annotation_id"].astype(str)
    internal["row_num"] = internal["row_num"].astype(int)

    resolved_rows = []
    for annotation_id, group in normalized.groupby("annotation_id", sort=True):
        base = source[source["annotation_id"].eq(str(annotation_id))]
        if base.empty:
            continue
        row = base.iloc[0].to_dict()
        internal_row = internal[
            internal["row_num"].eq(int(row["row_num"]))
            & internal["split"].astype(str).eq(str(row["split"]))
        ]
        if not internal_row.empty:
            for col in [
                "my_correct_seed_count",
                "xlmr_correct_seed_count",
                "my_stable_pred_set",
                "xlmr_stable_pred_set",
                "stable_false_positives",
                "stable_false_negatives",
                "my_max_score_mean",
                "priority_score",
            ]:
                if col in internal_row.columns:
                    row[col] = internal_row.iloc[0][col]
        row.update(resolve_majority(group))
        resolved_rows.append(row)

    final_df = pd.DataFrame(resolved_rows).sort_values("annotation_id").reset_index(drop=True)
    conflicts = final_df[final_df["needs_human_adjudication"].astype(bool)].copy()
    clean = final_df[~final_df["needs_human_adjudication"].astype(bool)].copy()

    final_df.to_csv(OUT_DIR / "round8_majority_vote_candidate_gold.csv", index=False)
    clean.to_csv(OUT_DIR / f"round8_majority_vote_clean_{len(clean)}.csv", index=False)
    conflicts.to_csv(OUT_DIR / "round8_conflict_adjudication_needed.csv", index=False)

    write_excel(
        OUT_DIR / "round8_majority_vote_candidate_gold.xlsx",
        {
            "candidate_gold": final_df,
            "needs_review": conflicts,
            "summary": pd.DataFrame(
                [
                    {"metric": "total_rows", "value": len(final_df)},
                    {"metric": "clean_rows", "value": len(clean)},
                    {"metric": "needs_human_adjudication", "value": len(conflicts)},
                    {"metric": "exact_majority_rows", "value": int(final_df["resolution_method"].eq("exact_majority").sum())},
                    {"metric": "label_majority_rows", "value": int(final_df["resolution_method"].eq("label_majority").sum())},
                    {
                        "metric": "weak_or_tied_majority_rows",
                        "value": int(final_df["resolution_method"].eq("weak_or_tied_majority").sum()),
                    },
                ]
            ),
        },
    )

    conflict_review = build_conflict_review(conflicts, normalized)
    conflict_review.to_csv(OUT_DIR / "round8_conflict_review_for_user.csv", index=False)
    write_excel(
        OUT_DIR / "round8_conflict_review_for_user.xlsx",
        {
            "conflicts_to_review": conflict_review,
            "codebook": pd.DataFrame(
                {
                    "label": LABEL_ORDER + ["no_secondary"],
                    "meaning": [
                        "Food, drinks, taste, menu, portion, freshness, serving quality.",
                        "Staff attitude, queue, waiting, customer support, response, complaint handling.",
                        "Broken, old, noisy, unsafe, or poor physical facilities and equipment.",
                        "Dirt, smell, hygiene, toilet, bedding, pests, rubbish, stains.",
                        "Price, value, hidden charge, refund, not worth it.",
                        "Parking, transport, entrance, wayfinding, distance, hard-to-find location.",
                        "Only if no specific label fits.",
                        "Use only in secondary or third label columns when no extra topic exists.",
                    ],
                }
            ),
        },
    )

    report = {
        "input_files": [{"annotator_id": annotator_id, "path": str(path)} for annotator_id, path in files],
        "n_annotators": int(normalized["annotator_id"].nunique()),
        "n_normalized_rows": int(len(normalized)),
        "n_unique_items": int(final_df["annotation_id"].nunique()),
        "resolution_method_counts": final_df["resolution_method"].value_counts().to_dict(),
        "needs_human_adjudication": int(final_df["needs_human_adjudication"].sum()),
        "invalid_label_rows": int(normalized["invalid_labels"].fillna("").astype(str).ne("").sum()),
        "resolved_label_distribution": final_df["resolved_multi_label_set"].value_counts().head(30).to_dict(),
        "multi_label_rows_candidate": int(final_df["resolved_is_multi_label"].eq("yes").sum()),
        "single_label_rows_candidate": int(final_df["resolved_is_multi_label"].eq("no").sum()),
    }
    (OUT_DIR / "round8_annotation_processing_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
