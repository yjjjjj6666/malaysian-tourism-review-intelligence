from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "p2_round7_targeted_repair"


def main() -> None:
    conflicts = pd.read_csv(OUT_DIR / "round7_conflict_adjudication_needed.csv")
    normalized = pd.read_csv(OUT_DIR / "round7_annotations_normalized_all.csv")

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
    keep_cols = [
        "annotation_id",
        "split",
        "row_num",
        "lang_group_final",
        "domain",
        "text",
        "old_multi_label_set",
        "repair_tags",
        "annotator_1",
        "annotator_2",
        "annotator_3",
        "annotator_4",
        "label_vote_detail",
        "annotator_label_sets",
        "resolved_multi_label_set",
        "resolution_method",
        "annotator_1_notes",
        "annotator_2_notes",
        "annotator_3_notes",
        "annotator_4_notes",
    ]
    review = review[[col for col in keep_cols if col in review.columns]].copy()
    review["final_primary_label"] = ""
    review["final_secondary_label"] = "no_secondary"
    review["final_third_label"] = "no_secondary"
    review["final_multi_label_set"] = ""
    review["final_is_multi_label"] = ""
    review["adjudication_notes"] = ""

    csv_path = OUT_DIR / "round7_conflict_review_for_user.csv"
    xlsx_path = OUT_DIR / "round7_conflict_review_for_user.xlsx"
    review.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        review.to_excel(writer, sheet_name="conflicts_to_review", index=False)
        codebook = pd.DataFrame(
            {
                "label": [
                    "food",
                    "service",
                    "facility_condition",
                    "cleanliness",
                    "value",
                    "location_access",
                    "other",
                    "no_secondary",
                ],
                "meaning": [
                    "Food, drinks, taste, menu, portion, freshness, serving quality.",
                    "Staff attitude, queue, waiting, customer support, response, complaint handling.",
                    "Broken, old, noisy, unsafe, or poor physical facilities and equipment.",
                    "Dirt, smell, hygiene, toilet, bedding, pests, rubbish, stains.",
                    "Price, value, hidden charge, refund, not worth it.",
                    "Parking, transport, entrance, wayfinding, location access.",
                    "Only if no specific label fits.",
                    "Use only in secondary or third label columns when no extra topic exists.",
                ],
            }
        )
        codebook.to_excel(writer, sheet_name="codebook", index=False)
        ws = writer.book["conflicts_to_review"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        widths = {
            "A": 14,
            "B": 12,
            "C": 10,
            "D": 14,
            "E": 14,
            "F": 70,
            "G": 26,
            "H": 40,
            "I": 24,
            "J": 24,
            "K": 24,
            "L": 24,
            "M": 38,
            "N": 60,
            "O": 26,
            "P": 22,
            "Q": 35,
            "R": 35,
            "S": 35,
            "T": 35,
            "U": 20,
            "V": 22,
            "W": 20,
            "X": 26,
            "Y": 18,
            "Z": 40,
        }
        for col, width in widths.items():
            ws.column_dimensions[col].width = width
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
            for cell in row:
                cell.alignment = cell.alignment.copy(wrap_text=True, vertical="top")
    print(f"Wrote {len(review)} conflict rows")
    print(xlsx_path)
    print(csv_path)


if __name__ == "__main__":
    main()
