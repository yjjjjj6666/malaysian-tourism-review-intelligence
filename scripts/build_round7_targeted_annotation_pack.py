from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
SEEDS = [13, 42, 77, 123, 3407]
SPLITS = {
    "test": "test_predictions.csv",
    "natural_audit": "natural_audit_predictions.csv",
}
MODELS = ["my_tourxlm_r_ml", "xlmr_ml"]

ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "round6_targeted_eval_outputs" / "round6_targeted_eval_5seed_len256_ep12_per_label"
OUT_DIR = ROOT / "data" / "p2_round7_targeted_repair"
RANDOM_STATE = 20260516
TARGET_N = 300


def parse_label_set(value: object) -> set[str]:
    if value is None or pd.isna(value):
        return set()
    return {item.strip() for item in str(value).split(";") if item.strip() in LABELS}


def label_set_to_text(labels: set[str]) -> str:
    return ";".join(label for label in LABELS if label in labels)


def load_predictions() -> pd.DataFrame:
    frames = []
    for model in MODELS:
        for seed in SEEDS:
            for split, file_name in SPLITS.items():
                path = RESULT_DIR / model / f"seed_{seed}" / file_name
                if not path.exists():
                    raise FileNotFoundError(path)
                frame = pd.read_csv(path)
                frame["model"] = model
                frame["seed"] = seed
                frame["split"] = split
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_row_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = predictions.groupby(["split", "row_num"], sort=False)
    for (split, row_num), group in grouped:
        my = group[group["model"].eq("my_tourxlm_r_ml")].copy()
        xlm = group[group["model"].eq("xlmr_ml")].copy()
        if my.empty:
            continue
        base = my.iloc[0]
        true_set = parse_label_set(base["true_label_set"])
        my_pred_sets = [parse_label_set(value) for value in my["pred_label_set"]]
        xlm_pred_sets = [parse_label_set(value) for value in xlm["pred_label_set"]]
        my_correct = sum(pred == true_set for pred in my_pred_sets)
        xlm_correct = sum(pred == true_set for pred in xlm_pred_sets)

        my_label_votes = {label: sum(label in pred for pred in my_pred_sets) for label in LABELS}
        stable_my_pred = {label for label, count in my_label_votes.items() if count >= 3}
        xlm_label_votes = {label: sum(label in pred for pred in xlm_pred_sets) for label in LABELS}
        stable_xlm_pred = {label for label, count in xlm_label_votes.items() if count >= 3}

        score_cols = [f"score_{label}" for label in LABELS if f"score_{label}" in my.columns]
        max_score_mean = float(my[score_cols].max(axis=1).mean()) if score_cols else np.nan

        tags = []
        lang = str(base.get("lang_group_final", ""))
        domain = str(base.get("domain", ""))
        if lang in {"zh", "ms_related"}:
            tags.append(f"low_resource_language:{lang}")
        if domain in {"hotel", "attraction"}:
            tags.append(f"weak_domain:{domain}")
        if "other" in true_set or "other" in stable_my_pred:
            tags.append("other_boundary")
        if "facility_condition" in true_set or "facility_condition" in stable_my_pred:
            tags.append("facility_boundary")
        if my_correct <= 2:
            tags.append("my_error")
        if my_correct <= 2 and xlm_correct >= 3:
            tags.append("xlmr_correct_my_wrong")
        if my_correct <= 1 and max_score_mean >= 0.75:
            tags.append("high_confidence_my_error")
        if len(true_set) >= 2:
            tags.append("gold_multilabel")
        if len(stable_my_pred) >= 2:
            tags.append("pred_multilabel")

        if not tags:
            continue

        priority = 0
        priority += 6 if "xlmr_correct_my_wrong" in tags else 0
        priority += 5 if "high_confidence_my_error" in tags else 0
        priority += 4 if "other_boundary" in tags else 0
        priority += 4 if "facility_boundary" in tags else 0
        priority += 3 if lang in {"zh", "ms_related"} else 0
        priority += 3 if domain in {"hotel", "attraction"} else 0
        priority += 2 if "gold_multilabel" in tags else 0
        priority += 2 if "pred_multilabel" in tags else 0

        rows.append(
            {
                "split": split,
                "row_num": int(row_num),
                "lang_group_final": lang,
                "domain": domain,
                "source": base.get("source", ""),
                "item_name": base.get("item_name", ""),
                "city": base.get("city", ""),
                "text": base.get("text", ""),
                "old_primary_label": base.get("primary_label", ""),
                "old_multi_label_set": label_set_to_text(true_set),
                "old_has_secondary_label": int(len(true_set) >= 2),
                "my_correct_seed_count": int(my_correct),
                "xlmr_correct_seed_count": int(xlm_correct),
                "my_stable_pred_set": label_set_to_text(stable_my_pred),
                "xlmr_stable_pred_set": label_set_to_text(stable_xlm_pred),
                "my_max_score_mean": round(max_score_mean, 4) if not np.isnan(max_score_mean) else "",
                "repair_tags": ";".join(tags),
                "priority_score": priority,
            }
        )
    return pd.DataFrame(rows)


def stratified_sample(candidates: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    candidates = candidates.copy()
    candidates["sample_cell"] = candidates["lang_group_final"].astype(str) + "|" + candidates["domain"].astype(str)
    candidates["random_key"] = rng.random(len(candidates))
    candidates = candidates.sort_values(["priority_score", "random_key"], ascending=[False, True])

    selected = []
    seen = set()

    # Force coverage of the most important weak cells first.
    quotas = {
        "zh": 55,
        "ms_related": 45,
        "hotel": 55,
        "attraction": 55,
        "other_boundary": 70,
        "facility_boundary": 55,
        "xlmr_correct_my_wrong": 35,
        "high_confidence_my_error": 35,
    }
    for key, quota in quotas.items():
        if key in {"zh", "ms_related"}:
            subset = candidates[candidates["lang_group_final"].eq(key)]
        elif key in {"hotel", "attraction"}:
            subset = candidates[candidates["domain"].eq(key)]
        else:
            subset = candidates[candidates["repair_tags"].str.contains(key, regex=False)]
        for _, row in subset.iterrows():
            identity = (row["split"], int(row["row_num"]))
            if identity in seen:
                continue
            selected.append(row)
            seen.add(identity)
            if sum(1 for item in selected if key in str(item.get("repair_tags", "")) or item.get("lang_group_final") == key or item.get("domain") == key) >= quota:
                break
            if len(selected) >= TARGET_N:
                return pd.DataFrame(selected).drop(columns=["random_key"], errors="ignore")

    for _, row in candidates.iterrows():
        identity = (row["split"], int(row["row_num"]))
        if identity in seen:
            continue
        selected.append(row)
        seen.add(identity)
        if len(selected) >= TARGET_N:
            break
    return pd.DataFrame(selected).drop(columns=["random_key"], errors="ignore")


def make_annotator_sheet(sample: pd.DataFrame) -> pd.DataFrame:
    output = sample[
        [
            "split",
            "row_num",
            "lang_group_final",
            "domain",
            "source",
            "item_name",
            "city",
            "text",
            "old_primary_label",
            "old_multi_label_set",
            "repair_tags",
        ]
    ].copy()
    output.insert(0, "annotation_id", [f"R7-{idx:04d}" for idx in range(1, len(output) + 1)])
    output["round7_primary_label"] = ""
    output["round7_secondary_label"] = "no_secondary"
    output["round7_third_label"] = "no_secondary"
    output["round7_multi_label_set"] = ""
    output["is_multi_label"] = ""
    output["annotation_confidence"] = ""
    output["annotator_notes"] = ""
    return output


def write_instructions() -> None:
    text = """# Round 7 Targeted Repair Annotation Instructions

This worksheet is for targeted repair of weak multi-label complaint-topic cases.

Please label only the complaint topics shown in the review text. Do not try to match the old label.

Allowed labels:

- food
- service
- facility_condition
- cleanliness
- value
- location_access
- other

Fill these columns:

1. `round7_primary_label`: the main complaint topic. Use exactly one label.
2. `round7_secondary_label`: a second clear topic, or `no_secondary`.
3. `round7_third_label`: a third clear topic, or `no_secondary`.
4. `round7_multi_label_set`: all valid labels joined by semicolon, for example `food;service;cleanliness`.
5. `is_multi_label`: `yes` if there are two or more labels, otherwise `no`.
6. `annotation_confidence`: `high`, `medium`, or `low`.
7. `annotator_notes`: one short reason if the case is difficult.

Important rules:

- If a review has specific topics, do not use `other`.
- Use `other` only when the issue does not fit the six specific labels.
- Queue, waiting, rude staff, slow reply, and poor complaint handling are `service`.
- Dirty rooms, toilets, insects, smell, stains, and rubbish are `cleanliness`.
- Broken air conditioning, old rooms, bad lifts, broken rides, and damaged equipment are `facility_condition`.
- Parking, transport, entrance, route, and hard-to-find places are `location_access`.
- Expensive, hidden charge, poor value, refund, and not worth it are `value`.
- Food taste, portion, freshness, menu, and serving quality are `food`.
"""
    (OUT_DIR / "ROUND7_ANNOTATION_INSTRUCTIONS.md").write_text(text, encoding="utf-8")


def write_workbook(annotator_df: pd.DataFrame, path: Path) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        annotator_df.to_excel(writer, sheet_name="annotation", index=False)
        pd.DataFrame(
            {
                "label": LABELS + ["no_secondary"],
                "meaning": [
                    "Food, drinks, taste, menu, portion, freshness, serving quality.",
                    "Staff attitude, queue, waiting, customer support, response, complaint handling.",
                    "Broken, old, noisy, unsafe, or poor physical facilities and equipment.",
                    "Dirt, smell, hygiene, toilet, bedding, pests, rubbish, stains.",
                    "Price, value, hidden charge, refund, not worth it.",
                    "Parking, transport, entrance, wayfinding, location access.",
                    "Only if no specific label fits.",
                    "Use only in secondary or third label columns when there is no extra topic.",
                ],
            }
        ).to_excel(writer, sheet_name="codebook", index=False)
        ws = writer.book["annotation"]
        ws.freeze_panes = "A2"
        widths = {
            "A": 14,
            "B": 14,
            "C": 10,
            "D": 16,
            "E": 16,
            "F": 18,
            "G": 20,
            "H": 16,
            "I": 70,
            "J": 18,
            "K": 28,
            "L": 32,
            "M": 22,
            "N": 24,
            "O": 20,
            "P": 26,
            "Q": 16,
            "R": 22,
            "S": 36,
        }
        for col, width in widths.items():
            ws.column_dimensions[col].width = width
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=9, max_col=9):
            for cell in row:
                cell.alignment = cell.alignment.copy(wrap_text=True, vertical="top")
        for row in ws.iter_rows(min_row=1, max_row=1):
            for cell in row:
                cell.alignment = cell.alignment.copy(wrap_text=True, vertical="center")
        ws.auto_filter.ref = ws.dimensions


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = load_predictions()
    candidates = build_row_summary(predictions)
    candidates.to_csv(OUT_DIR / "round7_targeted_candidates_internal_all.csv", index=False)
    sample = stratified_sample(candidates)
    sample = sample.reset_index(drop=True)
    sample.to_csv(OUT_DIR / "round7_targeted_annotation_300_internal_keys.csv", index=False)
    annotator_df = make_annotator_sheet(sample)
    annotator_df.to_csv(OUT_DIR / "round7_targeted_annotation_300_for_annotators.csv", index=False)
    write_workbook(annotator_df, OUT_DIR / "round7_targeted_annotation_300_for_annotators.xlsx")
    write_instructions()

    summary = {
        "sample_n": int(len(sample)),
        "random_state": RANDOM_STATE,
        "by_split": sample["split"].value_counts().to_dict(),
        "by_language": sample["lang_group_final"].value_counts().to_dict(),
        "by_domain": sample["domain"].value_counts().to_dict(),
        "top_repair_tags": sample["repair_tags"].str.get_dummies(sep=";").sum().sort_values(ascending=False).head(20).to_dict(),
    }
    (OUT_DIR / "round7_targeted_annotation_metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote workbook: {OUT_DIR / 'round7_targeted_annotation_300_for_annotators.xlsx'}")


if __name__ == "__main__":
    main()
