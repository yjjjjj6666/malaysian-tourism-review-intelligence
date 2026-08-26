"""Build a targeted P2 adjudication worksheet from stable multi-label errors.

The worksheet is for human review. It targets rows that the current
MY-TourXLM-R-ML model misses repeatedly, especially natural audit rows and
known weak slices. The goal is to improve Round 6 gold labels and audit
generalization, not to relabel easy examples.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stable-errors",
        type=Path,
        default=ROOT
        / "results"
        / "p2_multilabel_diagnostics"
        / "expanded1500_len192_per_label"
        / "stable_error_candidates.csv",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT
        / "results"
        / "round5_expanded1500_multilabel"
        / "expanded1500_5seed_len192_per_label",
        help="Run directory with model/seed_*/prediction CSV files used for metadata.",
    )
    parser.add_argument("--model", default="my_tourxlm_r_ml")
    parser.add_argument("--metadata-seed", default="seed_42")
    parser.add_argument("--n", type=int, default=250)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "p2_targeted_adjudication",
    )
    return parser.parse_args()


def prediction_path(run_dir: Path, model: str, seed: str, split: str) -> Path:
    filename = "test_predictions.csv" if split == "test" else "natural_audit_predictions.csv"
    return run_dir / model / seed / filename


def load_metadata(args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for split in ["test", "natural_audit"]:
        path = prediction_path(args.run_dir, args.model, args.metadata_seed, split)
        if not path.exists():
            raise FileNotFoundError(f"Missing prediction metadata file: {path}")
        df = pd.read_csv(path)
        df["source_split"] = split
        df["true_label_count"] = df["true_label_set"].fillna("").astype(str).str.split(";").map(
            lambda values: len([value for value in values if value in LABELS])
        )
        df["is_true_multilabel"] = np.where(df["true_label_count"] > 1, "yes", "no")
        keep = [
            "source_split",
            "row_num",
            "lang_group_final",
            "domain",
            "primary_label",
            "true_label_set",
            "pred_label_set",
            "is_true_multilabel",
            "text",
        ]
        rows.append(df[[col for col in keep if col in df.columns]])
    return pd.concat(rows, ignore_index=True)


def selection_reason(row: pd.Series) -> str:
    reasons = []
    if row["source_split"] == "natural_audit":
        reasons.append("audit_generalization")
    if int(row["n_wrong"]) >= 5:
        reasons.append("wrong_in_5_of_5_seeds")
    elif int(row["n_wrong"]) >= 4:
        reasons.append("wrong_in_4_of_5_seeds")
    if row.get("is_true_multilabel") == "yes":
        reasons.append("true_multilabel_case")
    if row.get("lang_group_final") in {"zh", "ms_related"}:
        reasons.append("low_resource_language")
    if row.get("domain") in {"hotel", "attraction"}:
        reasons.append("weak_domain")
    if row.get("primary_label") in {"value", "service", "other", "location_access"}:
        reasons.append("weak_label_slice")
    return ";".join(reasons)


def priority(row: pd.Series) -> tuple[int, int, int, int, int]:
    return (
        1 if row["source_split"] == "natural_audit" else 0,
        int(row["n_wrong"]),
        1 if row.get("is_true_multilabel") == "yes" else 0,
        1 if row.get("lang_group_final") in {"zh", "ms_related"} else 0,
        1 if row.get("primary_label") in {"value", "service", "other", "location_access"} else 0,
    )


def write_codebook(path: Path) -> None:
    text = """# P2 Targeted Adjudication Instructions

Review each row and decide whether the current multi-label gold label is complete.

Valid labels:
- food: food, dish, menu, taste quality, portion when the complaint is about food itself
- service: staff attitude, waiting time, communication, complaint handling
- facility_condition: physical state, equipment, seating, air conditioning, decor, smell
- cleanliness: hygiene, dirt, pests, mold, unclean tables or toilets
- value: price, value for money, expensive, portion not worth the price
- location_access: location, parking, transport, hard to find
- other: booking errors, rules, dress code, safety, show quality, or anything outside the six labels

How to fill:
1. Read the text. Do not rely only on current labels or model predictions.
2. Fill round6_final_label_set with all valid complaint labels, separated by semicolons.
3. Fill round6_primary_label with the most important complaint.
4. Fill secondary and third topic only if they are clearly present.
5. Mark is_current_gold_correct as yes/no/partial.
6. Use adjudication_reason to explain changed labels briefly.

Do not add positive-only praise as a complaint label. If the row has no real complaint, write other and explain in notes.
"""
    path.write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stable = pd.read_csv(args.stable_errors)
    stable = stable[stable["model"] == args.model].copy()
    stable = stable.rename(columns={"split": "source_split", "pred_label_sets": "model_pred_label_sets"})
    metadata = load_metadata(args)
    merged = stable.merge(
        metadata,
        on=["source_split", "row_num"],
        how="left",
        suffixes=("", "_seed42"),
    )
    merged["text"] = merged["text_seed42"].fillna(merged["text"])
    merged["current_true_label_set"] = merged["true_label_set_seed42"].fillna(merged["true_label_set"])
    merged["seed42_pred_label_set"] = merged["pred_label_set"].fillna("")
    merged["selection_reason"] = merged.apply(selection_reason, axis=1)
    merged["priority_tuple"] = merged.apply(priority, axis=1)
    merged = merged.sort_values(
        by=["source_split", "n_wrong", "is_true_multilabel", "lang_group_final", "primary_label"],
        ascending=[True, False, False, True, True],
    )
    merged = merged.sort_values("priority_tuple", ascending=False)
    selected = merged.head(args.n).copy()

    out_cols = [
        "source_split",
        "row_num",
        "lang_group_final",
        "domain",
        "primary_label",
        "current_true_label_set",
        "model_pred_label_sets",
        "n_wrong",
        "is_true_multilabel",
        "selection_reason",
        "text",
    ]
    selected = selected[[col for col in out_cols if col in selected.columns]]
    selected["round6_final_label_set"] = ""
    selected["round6_primary_label"] = ""
    selected["round6_secondary_topic_optional"] = ""
    selected["round6_third_topic_optional"] = ""
    selected["is_current_gold_correct"] = ""
    selected["adjudication_reason"] = ""
    selected["adjudicator_notes"] = ""

    csv_path = args.out_dir / "p2_targeted_adjudication_worksheet.csv"
    selected.to_csv(csv_path, index=False, encoding="utf-8-sig")

    try:
        xlsx_path = args.out_dir / "p2_targeted_adjudication_worksheet.xlsx"
        selected.to_excel(xlsx_path, index=False)
    except Exception as exc:  # pragma: no cover - optional dependency path
        xlsx_path = None
        print(f"Could not write xlsx: {exc}")

    write_codebook(args.out_dir / "P2_TARGETED_ADJUDICATION_CODEBOOK.md")
    summary = {
        "n_selected": int(len(selected)),
        "source_split_counts": selected["source_split"].value_counts().to_dict(),
        "language_counts": selected["lang_group_final"].value_counts(dropna=False).to_dict(),
        "domain_counts": selected["domain"].value_counts(dropna=False).to_dict(),
        "primary_label_counts": selected["primary_label"].value_counts(dropna=False).to_dict(),
        "n_wrong_counts": selected["n_wrong"].value_counts().sort_index().to_dict(),
        "csv": str(csv_path),
        "xlsx": None if xlsx_path is None else str(xlsx_path),
    }
    (args.out_dir / "p2_targeted_adjudication_summary.json").write_text(
        pd.Series(summary).to_json(force_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
