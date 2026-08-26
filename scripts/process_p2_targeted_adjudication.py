"""Merge P2 targeted adjudication annotations into a Round 6 candidate gold file.

Rules:
- Human annotators vote: first annotator, second annotator, third annotator.
- The third annotator DOCX batch overrides the third annotator XLSX for matching row_num values.
- The AI-assisted workbook is kept as reference only and is not counted in the human vote.
- Raw uploaded files are not modified by default.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
from docx import Document


ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "data" / "p2_targeted_adjudication"
VALID_LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
VALID_SET = set(VALID_LABELS)
TAIL_COLUMNS = [
    "round6_final_label_set",
    "round6_primary_label",
    "round6_secondary_topic_optional",
    "round6_third_topic_optional",
    "is_current_gold_correct",
    "adjudication_reason",
    "adjudicator_notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=BASE_DIR / "round6_candidate_gold_2026-05-16",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none"}:
        return ""
    return text


def normalize_label(label: object) -> str:
    text = norm_text(label).lower().strip()
    text = text.replace(" ", "_")
    aliases = {
        "facility": "facility_condition",
        "facility_conditions": "facility_condition",
        "location": "location_access",
        "access": "location_access",
        "clean": "cleanliness",
        "hygiene": "cleanliness",
        "price": "value",
        "pricing": "value",
        "no_secondary": "",
        "-": "",
    }
    return aliases.get(text, text)


def normalize_label_set(value: object) -> tuple[str, list[str]]:
    text = norm_text(value)
    if not text:
        return "", []
    labels: list[str] = []
    invalid: list[str] = []
    for raw in text.replace(",", ";").replace("|", ";").split(";"):
        label = normalize_label(raw)
        if not label:
            continue
        if label in VALID_SET:
            if label not in labels:
                labels.append(label)
        else:
            invalid.append(str(raw).strip())
    return ";".join(labels), invalid


def read_base(base_dir: Path) -> pd.DataFrame:
    path = base_dir / "p2_targeted_adjudication_worksheet.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    return df


def read_xlsx(path: Path, annotator_id: str, is_ai_reference: bool) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name="Sheet1")
    df = df.copy()
    df["annotator_id"] = annotator_id
    df["is_ai_reference"] = is_ai_reference
    return df


def read_second_txt(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        for raw in reader:
            if not raw:
                continue
            # Standard header has 18 fields. Some rows have extra model_pred_label_sets
            # fields before n_wrong. Find n_wrong as the first 1-5 integer after
            # current_true_label_set and rebuild the middle field.
            n_wrong_idx = None
            for idx in range(6, min(len(raw), 14)):
                if raw[idx].strip() in {"1", "2", "3", "4", "5"}:
                    n_wrong_idx = idx
                    break
            if n_wrong_idx is None:
                continue
            first = raw[:6]
            pred_joined = " | ".join(part for part in raw[6:n_wrong_idx] if part)
            rest = raw[n_wrong_idx:]
            fixed = first + [pred_joined] + rest
            if len(fixed) < len(header):
                fixed += [""] * (len(header) - len(fixed))
            if len(fixed) > len(header):
                fixed = fixed[: len(header) - 1] + [",".join(fixed[len(header) - 1 :])]
            rows.append(dict(zip(header, fixed)))
    df = pd.DataFrame(rows)
    df["row_num"] = pd.to_numeric(df["row_num"], errors="coerce").astype("Int64")
    df["annotator_id"] = "human_2"
    df["is_ai_reference"] = False
    return df


def read_docx_override(path: Path) -> pd.DataFrame:
    doc = Document(path)
    if not doc.tables:
        return pd.DataFrame()
    table = doc.tables[0]
    header = [cell.text.strip() for cell in table.rows[0].cells]
    rows = []
    for row in table.rows[1:]:
        values = [cell.text.strip() for cell in row.cells]
        rec = dict(zip(header, values))
        row_num = pd.to_numeric(rec.get("Row ID", ""), errors="coerce")
        if pd.isna(row_num):
            continue
        secondary_third = rec.get("Secondary / Third", "")
        secondary = ""
        third = ""
        labels, _ = normalize_label_set(secondary_third)
        parts = labels.split(";") if labels else []
        if parts:
            secondary = parts[0]
        if len(parts) > 1:
            third = parts[1]
        rows.append(
            {
                "row_num": int(row_num),
                "round6_final_label_set": rec.get("Final Label Set", ""),
                "round6_primary_label": rec.get("Primary Label", ""),
                "round6_secondary_topic_optional": secondary,
                "round6_third_topic_optional": third,
                "is_current_gold_correct": rec.get("Is Gold Correct?", ""),
                "adjudication_reason": rec.get("Adjudication Reason", ""),
                "adjudicator_notes": "docx final batch override",
                "annotator_id": "human_3",
                "is_ai_reference": False,
            }
        )
    return pd.DataFrame(rows)


def find_sources(base_dir: Path) -> dict[str, Path]:
    sources: dict[str, Path] = {}
    for path in base_dir.glob("*"):
        name = path.name
        if path.suffix.lower() == ".xlsx" and "round6_completed" in name:
            sources["human_1_xlsx"] = path
        elif path.suffix.lower() == ".txt":
            sources["human_2_txt"] = path
        elif path.suffix.lower() == ".xlsx" and "FINAL" not in name and "annotator4" in name:
            sources["human_3_xlsx"] = path
        elif path.suffix.lower() == ".docx":
            sources["human_3_docx"] = path
        elif path.suffix.lower() == ".xlsx" and "FINAL" in name:
            sources["ai_reference_xlsx"] = path
    required = ["human_1_xlsx", "human_2_txt", "human_3_xlsx", "ai_reference_xlsx"]
    missing = [key for key in required if key not in sources]
    if missing:
        raise FileNotFoundError(f"Missing expected sources: {missing}")
    return sources


def normalize_annotation_frame(df: pd.DataFrame, annotator_id: str, is_ai_reference: bool) -> pd.DataFrame:
    out = df.copy()
    out["row_num"] = pd.to_numeric(out["row_num"], errors="coerce").astype("Int64")
    out["annotator_id"] = annotator_id
    out["is_ai_reference"] = is_ai_reference
    normalized = out["round6_final_label_set"].map(normalize_label_set)
    out["normalized_label_set"] = [item[0] for item in normalized]
    out["invalid_labels"] = [";".join(item[1]) for item in normalized]
    out["normalized_primary_label"] = out.get("round6_primary_label", "").map(normalize_label)
    for col in TAIL_COLUMNS:
        if col not in out.columns:
            out[col] = ""
    keep = [
        "row_num",
        "annotator_id",
        "is_ai_reference",
        "normalized_label_set",
        "normalized_primary_label",
        "invalid_labels",
        *TAIL_COLUMNS,
    ]
    return out[keep].dropna(subset=["row_num"])


def vote_labels(group: pd.DataFrame) -> dict[str, object]:
    humans = group[group["is_ai_reference"] == False]  # noqa: E712
    ai = group[group["is_ai_reference"] == True]  # noqa: E712
    votes = Counter()
    primary_votes = Counter()
    for _, row in humans.iterrows():
        labels = [label for label in str(row["normalized_label_set"]).split(";") if label]
        for label in labels:
            votes[label] += 1
        primary = row["normalized_primary_label"]
        if primary in VALID_SET:
            primary_votes[primary] += 1
    n_human = int(humans["annotator_id"].nunique())
    threshold = max(1, (n_human // 2) + 1)
    final_labels = [label for label in VALID_LABELS if votes[label] >= threshold]
    if not final_labels:
        # Fallback for severe disagreement: use the most voted labels, but flag.
        max_vote = max(votes.values()) if votes else 0
        final_labels = [label for label in VALID_LABELS if votes[label] == max_vote and max_vote > 0]
    final_label_set = ";".join(final_labels)
    if primary_votes:
        primary = sorted(primary_votes.items(), key=lambda item: (-item[1], VALID_LABELS.index(item[0])))[0][0]
        if primary not in final_labels and final_labels:
            primary = final_labels[0]
    else:
        primary = final_labels[0] if final_labels else ""
    agreement = "unanimous" if final_labels and all(votes[label] == n_human for label in final_labels) else "majority"
    if not final_labels:
        agreement = "no_label"
    elif any(0 < votes[label] < threshold for label in VALID_LABELS):
        agreement = "majority_with_disagreement"
    ai_label_set = ""
    if not ai.empty:
        ai_label_set = str(ai.iloc[0]["normalized_label_set"])
    return {
        "n_human_annotators": n_human,
        "round6_final_label_set": final_label_set,
        "round6_primary_label": primary,
        "round6_secondary_topic_optional": final_labels[1] if len(final_labels) > 1 else "",
        "round6_third_topic_optional": final_labels[2] if len(final_labels) > 2 else "",
        "agreement_status": agreement,
        "human_vote_detail": json.dumps({label: votes[label] for label in VALID_LABELS}, ensure_ascii=False),
        "ai_reference_label_set": ai_label_set,
        "ai_matches_human_final": bool(ai_label_set == final_label_set) if ai_label_set else None,
    }


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = find_sources(args.base_dir)
    source_manifest = {
        key: {
            "path": str(path),
            "size": path.stat().st_size,
            "sha256": sha256(path),
        }
        for key, path in sources.items()
    }

    base = read_base(args.base_dir)
    h1 = normalize_annotation_frame(read_xlsx(sources["human_1_xlsx"], "human_1", False), "human_1", False)
    h2 = normalize_annotation_frame(read_second_txt(sources["human_2_txt"]), "human_2", False)
    h3 = normalize_annotation_frame(read_xlsx(sources["human_3_xlsx"], "human_3", False), "human_3", False)
    if "human_3_docx" in sources:
        h3_docx = normalize_annotation_frame(read_docx_override(sources["human_3_docx"]), "human_3", False)
        if not h3_docx.empty:
            h3 = h3[~h3["row_num"].isin(h3_docx["row_num"])]
            h3 = pd.concat([h3, h3_docx], ignore_index=True)
    ai = normalize_annotation_frame(read_xlsx(sources["ai_reference_xlsx"], "ai_reference", True), "ai_reference", True)

    all_annotations = pd.concat([h1, h2, h3, ai], ignore_index=True)
    all_annotations.to_csv(args.out_dir / "all_annotations_normalized.csv", index=False, encoding="utf-8-sig")

    vote_rows = []
    for row_num, group in all_annotations.groupby("row_num", dropna=False):
        rec = {"row_num": int(row_num)}
        rec.update(vote_labels(group))
        vote_rows.append(rec)
    votes = pd.DataFrame(vote_rows)
    final_gold = base.merge(votes, on="row_num", how="left", suffixes=("_original", ""))
    final_gold["round6_final_label_count"] = final_gold["round6_final_label_set"].fillna("").map(
        lambda value: len([part for part in str(value).split(";") if part])
    )
    final_gold["round6_is_multilabel"] = final_gold["round6_final_label_count"] > 1
    final_gold["round6_changed_from_current"] = (
        final_gold["round6_final_label_set"].fillna("") != final_gold["current_true_label_set"].fillna("")
    )

    final_gold.to_csv(args.out_dir / "p2_targeted_round6_candidate_gold.csv", index=False, encoding="utf-8-sig")
    votes.to_csv(args.out_dir / "vote_summary.csv", index=False, encoding="utf-8-sig")
    conflicts = final_gold[
        final_gold["agreement_status"].isin(["majority_with_disagreement", "no_label"])
        | (final_gold["round6_final_label_count"] == 0)
    ].copy()
    conflicts.to_csv(args.out_dir / "round6_conflicts_for_manual_review.csv", index=False, encoding="utf-8-sig")
    try:
        final_gold.to_excel(args.out_dir / "p2_targeted_round6_candidate_gold.xlsx", index=False)
        conflicts.to_excel(args.out_dir / "round6_conflicts_for_manual_review.xlsx", index=False)
    except Exception as exc:  # pragma: no cover - optional dependency path
        print(f"Could not write xlsx outputs: {exc}")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_base_rows": int(len(base)),
        "n_final_rows": int(len(final_gold)),
        "n_changed_from_current": int(final_gold["round6_changed_from_current"].sum()),
        "n_multilabel_final": int(final_gold["round6_is_multilabel"].sum()),
        "agreement_status_counts": final_gold["agreement_status"].value_counts(dropna=False).to_dict(),
        "final_label_count_distribution": final_gold["round6_final_label_count"].value_counts().sort_index().to_dict(),
        "ai_match_counts": final_gold["ai_matches_human_final"].value_counts(dropna=False).to_dict(),
        "source_manifest": source_manifest,
        "outputs": [
            "all_annotations_normalized.csv",
            "vote_summary.csv",
            "p2_targeted_round6_candidate_gold.csv",
            "p2_targeted_round6_candidate_gold.xlsx",
            "round6_conflicts_for_manual_review.csv",
            "round6_conflicts_for_manual_review.xlsx",
            "processing_summary.json",
        ],
    }
    (args.out_dir / "processing_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
