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
RESULT_DIR = ROOT / "results" / "round7_targeted_eval_outputs" / "round7_targeted_eval_5seed_len256_ep12_per_label"
OUT_DIR = ROOT / "data" / "p2_round8_targeted_repair"
RANDOM_STATE = 20260516
TARGET_N = 250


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
        my_exact_correct = sum(pred == true_set for pred in my_pred_sets)
        xlm_exact_correct = sum(pred == true_set for pred in xlm_pred_sets)

        my_label_votes = {label: sum(label in pred for pred in my_pred_sets) for label in LABELS}
        xlm_label_votes = {label: sum(label in pred for pred in xlm_pred_sets) for label in LABELS}
        my_stable_pred = {label for label, count in my_label_votes.items() if count >= 3}
        xlm_stable_pred = {label for label, count in xlm_label_votes.items() if count >= 3}

        stable_false_positives = my_stable_pred - true_set
        stable_false_negatives = true_set - my_stable_pred
        lang = str(base.get("lang_group_final", ""))
        domain = str(base.get("domain", ""))

        tags = []
        if "other" in stable_false_positives:
            tags.append("other_false_positive")
        if "location_access" in stable_false_positives:
            tags.append("location_access_false_positive")
        if "other" in true_set or "other" in my_stable_pred:
            tags.append("other_boundary")
        if "location_access" in true_set or "location_access" in my_stable_pred:
            tags.append("location_access_boundary")
        if lang == "zh" and (my_exact_correct <= 3 or stable_false_positives or stable_false_negatives):
            tags.append("zh_error_or_uncertain")
        if lang == "ms_related" and (my_exact_correct <= 3 or stable_false_positives or stable_false_negatives):
            tags.append("ms_error_or_uncertain")
        if domain == "attraction" and (my_exact_correct <= 3 or stable_false_positives or stable_false_negatives):
            tags.append("attraction_error_or_uncertain")
        if split == "natural_audit" and (my_exact_correct <= 3 or stable_false_positives or stable_false_negatives):
            tags.append("audit_error_or_uncertain")
        if my_exact_correct <= 2:
            tags.append("my_systematic_error")
        if my_exact_correct <= 2 and xlm_exact_correct >= 3:
            tags.append("xlmr_correct_my_wrong")
        if len(true_set) >= 2 or len(my_stable_pred) >= 2:
            tags.append("multilabel_boundary")

        if not tags:
            continue

        score_cols = [f"score_{label}" for label in LABELS if f"score_{label}" in my.columns]
        max_score_mean = float(my[score_cols].max(axis=1).mean()) if score_cols else np.nan

        priority = 0
        priority += 9 if "other_false_positive" in tags else 0
        priority += 9 if "location_access_false_positive" in tags else 0
        priority += 7 if "zh_error_or_uncertain" in tags else 0
        priority += 7 if "attraction_error_or_uncertain" in tags else 0
        priority += 6 if "audit_error_or_uncertain" in tags else 0
        priority += 5 if "xlmr_correct_my_wrong" in tags else 0
        priority += 4 if "my_systematic_error" in tags else 0
        priority += 2 if "multilabel_boundary" in tags else 0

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
                "my_stable_pred_set": label_set_to_text(my_stable_pred),
                "xlmr_stable_pred_set": label_set_to_text(xlm_stable_pred),
                "my_correct_seed_count": int(my_exact_correct),
                "xlmr_correct_seed_count": int(xlm_exact_correct),
                "stable_false_positives": label_set_to_text(stable_false_positives),
                "stable_false_negatives": label_set_to_text(stable_false_negatives),
                "my_max_score_mean": round(max_score_mean, 4) if not np.isnan(max_score_mean) else "",
                "repair_tags": ";".join(tags),
                "priority_score": priority,
            }
        )
    return pd.DataFrame(rows)


def sample_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    candidates = candidates.copy()
    candidates["random_key"] = rng.random(len(candidates))
    candidates = candidates.sort_values(["priority_score", "random_key"], ascending=[False, True])

    selected = []
    seen = set()

    quotas = [
        ("other_false_positive", 65),
        ("location_access_false_positive", 65),
        ("zh_error_or_uncertain", 45),
        ("attraction_error_or_uncertain", 55),
        ("audit_error_or_uncertain", 45),
        ("xlmr_correct_my_wrong", 25),
    ]
    for tag, quota in quotas:
        subset = candidates[candidates["repair_tags"].str.contains(tag, regex=False)]
        count = 0
        for _, row in subset.iterrows():
            identity = (row["split"], int(row["row_num"]))
            if identity in seen:
                continue
            selected.append(row)
            seen.add(identity)
            count += 1
            if count >= quota or len(selected) >= TARGET_N:
                break
        if len(selected) >= TARGET_N:
            break

    for _, row in candidates.iterrows():
        identity = (row["split"], int(row["row_num"]))
        if identity in seen:
            continue
        selected.append(row)
        seen.add(identity)
        if len(selected) >= TARGET_N:
            break

    return pd.DataFrame(selected).drop(columns=["random_key"], errors="ignore").reset_index(drop=True)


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
            "old_multi_label_set",
            "my_stable_pred_set",
            "stable_false_positives",
            "stable_false_negatives",
            "repair_tags",
        ]
    ].copy()
    output.insert(0, "annotation_id", [f"R8-{idx:04d}" for idx in range(1, len(output) + 1)])
    output["round8_primary_label"] = ""
    output["round8_secondary_label"] = "no_secondary"
    output["round8_third_label"] = "no_secondary"
    output["round8_multi_label_set"] = ""
    output["is_multi_label"] = ""
    output["annotation_confidence"] = ""
    output["annotator_notes"] = ""
    return output


def write_instructions() -> None:
    text = """# Round 8 Targeted Repair Annotation Instructions

This worksheet targets the remaining weak cases after Round 7.

Please ignore the model prediction if it looks wrong. Read the review text and label the actual complaint topic or topics.

Allowed labels:

- food
- service
- facility_condition
- cleanliness
- value
- location_access
- other

Fill these columns:

1. `round8_primary_label`: the main complaint topic. Use exactly one label.
2. `round8_secondary_label`: a second clear topic, or `no_secondary`.
3. `round8_third_label`: a third clear topic, or `no_secondary`.
4. `round8_multi_label_set`: all valid labels joined by semicolon, for example `food;service;cleanliness`.
5. `is_multi_label`: `yes` if there are two or more labels, otherwise `no`.
6. `annotation_confidence`: `high`, `medium`, or `low`.
7. `annotator_notes`: one short reason if the case is difficult.

Special attention for Round 8:

- Do not use `other` if any specific label fits.
- Use `other` only when the complaint does not fit food, service, facility_condition, cleanliness, value, or location_access.
- Use `location_access` only for access problems such as parking, entrance, transport, route, map, distance, or hard-to-find location.
- Do not use `location_access` for long queues inside the attraction or restaurant. That is usually `service`.
- If a review says the attraction itself is boring, limited, confusing, or not worth visiting, consider `other` or `value` depending on the wording.
- If a review contains two clear complaints, mark both labels. Do not force it into one label.
"""
    (OUT_DIR / "ROUND8_ANNOTATION_INSTRUCTIONS.md").write_text(text, encoding="utf-8")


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
                    "Parking, transport, entrance, wayfinding, distance, hard-to-find location.",
                    "Only if no specific label fits.",
                    "Use only in secondary or third label columns when no extra topic exists.",
                ],
            }
        ).to_excel(writer, sheet_name="codebook", index=False)
        pd.DataFrame(
            {
                "focus": [
                    "other_false_positive",
                    "location_access_false_positive",
                    "zh_error_or_uncertain",
                    "attraction_error_or_uncertain",
                    "audit_error_or_uncertain",
                ],
                "what_to_check": [
                    "Check whether a specific topic is better than other.",
                    "Check whether the text really describes access, parking, entrance, transport, or route.",
                    "Check Chinese wording carefully. Do not translate too loosely.",
                    "Check whether attraction complaints are value, service, facility, location, or truly other.",
                    "Check natural audit rows carefully because they test real-world distribution.",
                ],
            }
        ).to_excel(writer, sheet_name="round8_focus", index=False)

        ws = writer.book["annotation"]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        widths = {
            "A": 14,
            "B": 12,
            "C": 10,
            "D": 14,
            "E": 14,
            "F": 16,
            "G": 18,
            "H": 18,
            "I": 72,
            "J": 28,
            "K": 28,
            "L": 24,
            "M": 24,
            "N": 44,
            "O": 22,
            "P": 24,
            "Q": 20,
            "R": 26,
            "S": 16,
            "T": 22,
            "U": 40,
        }
        for col, width in widths.items():
            ws.column_dimensions[col].width = width
        for row in ws.iter_rows(min_row=1, max_row=ws.max_row):
            for cell in row:
                cell.alignment = cell.alignment.copy(wrap_text=True, vertical="top")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions = load_predictions()
    candidates = build_row_summary(predictions)
    candidates.to_csv(OUT_DIR / "round8_targeted_candidates_internal_all.csv", index=False)
    sample = sample_candidates(candidates)
    sample.to_csv(OUT_DIR / "round8_targeted_annotation_250_internal_keys.csv", index=False)
    annotator_df = make_annotator_sheet(sample)
    annotator_df.to_csv(OUT_DIR / "round8_targeted_annotation_250_for_annotators.csv", index=False)
    write_workbook(annotator_df, OUT_DIR / "round8_targeted_annotation_250_for_annotators.xlsx")
    write_instructions()

    metadata = {
        "target_n": TARGET_N,
        "actual_n": int(len(annotator_df)),
        "random_state": RANDOM_STATE,
        "source_result_dir": str(RESULT_DIR.relative_to(ROOT)),
        "selection_focus": [
            "other_false_positive",
            "location_access_false_positive",
            "zh_error_or_uncertain",
            "attraction_error_or_uncertain",
            "audit_error_or_uncertain",
            "xlmr_correct_my_wrong",
        ],
        "split_distribution": sample["split"].value_counts().to_dict(),
        "language_distribution": sample["lang_group_final"].value_counts().to_dict(),
        "domain_distribution": sample["domain"].value_counts().to_dict(),
        "top_repair_tags": sample["repair_tags"].str.get_dummies(sep=";").sum().sort_values(ascending=False).head(20).to_dict(),
    }
    (OUT_DIR / "round8_targeted_annotation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(json.dumps(metadata, indent=2))
    print(OUT_DIR / "round8_targeted_annotation_250_for_annotators.xlsx")


if __name__ == "__main__":
    main()
