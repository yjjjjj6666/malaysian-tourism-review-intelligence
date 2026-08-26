from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import f1_score


LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
LANG_BUCKETS = ["en", "zh", "ms_related"]
SEEDS = [13, 42, 77, 123, 3407]

CODEBOOK = """# Error Analysis Codebook

For each of the 50 sampled errors, classify into exactly ONE category:

## E1. Ambiguous boundary (codebook overlap)
The review legitimately fits multiple categories per the codebook. The "correct" label is debatable.
*Example*: "Dirty restaurant + tasteless food" — could be cleanliness OR food.

## E2. True multi-label
Review contains 2+ distinct complaints, gold annotator picked one but model picked another (also valid) one.
*Example*: "Bad food and rude staff" — gold says food, model says service. Both right, single-label scheme limits.

## E3. Language-specific expression
Model failed because of sarcasm, code-switching, idiom, dialect that obscured the topic.
*Example*: Chinese sarcasm "差，太差，非常差" — annotator picked specific topic, model defaulted to "other".

## E4. Annotation likely wrong
On second look, the gold label seems off; model prediction is more defensible.
*Example*: A review clearly about parking labeled "facility_condition" instead of "location_access".

## E5. Model bias
Model defaulted to a high-frequency class (e.g., "service" or "food") even when text clearly indicates another category. Indicates training distribution bias.
*Example*: A clear "value" complaint predicted as "service" with no service mention in text.

## E6. Other
Doesn't fit E1–E5. Add explanation in user_notes.

---

## How to use

1. Open `error_analysis_50_blank.csv` in Excel
2. For each row, read `text` column carefully
3. Fill `error_category` with E1 / E2 / E3 / E4 / E5 / E6
4. Fill `user_notes` with brief explanation (1 sentence) for E1, E2, E3, E6
5. Save as `error_analysis_50_filled.csv`
"""


def find_model_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    preferred = Path("p2_tapt_xlmr_outputs_REPORTS/p2_tapt_xlmr_results/tapt_xlmr")
    if all((preferred / f"seed_{seed}" / "test_predictions.csv").exists() for seed in SEEDS):
        return preferred

    candidates: list[Path] = []
    for path in Path(".").rglob("test_predictions.csv"):
        if path.parent.name.startswith("seed_") and path.parent.parent.name == "tapt_xlmr":
            candidates.append(path.parent.parent)
    for candidate in sorted(set(candidates)):
        if all((candidate / f"seed_{seed}" / "test_predictions.csv").exists() for seed in SEEDS):
            return candidate
    raise FileNotFoundError("Could not find tapt_xlmr model directory with all five seed predictions.")


def majority_vote(labels: list[str]) -> tuple[str, int]:
    counts = pd.Series(labels).value_counts()
    max_count = int(counts.max())
    winners = sorted(counts[counts == max_count].index.tolist())
    return winners[0], max_count


def consistency_label(max_votes: int) -> str:
    if max_votes == 5:
        return "5/5"
    if max_votes == 4:
        return "4/5"
    if max_votes == 3:
        return "3/5"
    return "<=2/5"


def load_majority_predictions(model_dir: Path) -> pd.DataFrame:
    seed_dfs: dict[int, pd.DataFrame] = {}
    for seed in SEEDS:
        path = model_dir / f"seed_{seed}" / "test_predictions.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        if len(df) != 528:
            raise ValueError(f"Expected 528 rows for seed {seed}, got {len(df)}")
        if not df["row_num"].astype(str).is_unique:
            raise ValueError(f"row_num is not unique for seed {seed}")
        seed_dfs[seed] = df

    base_cols = ["row_num", "lang_bucket", "text", "label", "pred_complaint_topic"]
    if "domain_norm" in seed_dfs[SEEDS[0]].columns:
        base_cols.insert(2, "domain_norm")
    elif "domain" in seed_dfs[SEEDS[0]].columns:
        base_cols.insert(2, "domain")
    base = seed_dfs[SEEDS[0]][base_cols].copy()
    if "domain_norm" not in base.columns:
        base = base.rename(columns={"domain": "domain_norm"})
    base["domain_norm"] = base["domain_norm"].astype(str).str.strip().str.lower()
    base = base.rename(columns={"label": "gold_label"})

    pred_cols = []
    for seed in SEEDS:
        pred = seed_dfs[seed].set_index("row_num")["pred_complaint_topic"].astype(str)
        col = f"seed_{seed}_pred"
        base[col] = base["row_num"].map(pred)
        pred_cols.append(col)
    if base[pred_cols].isna().any().any():
        raise ValueError("Seed predictions did not align cleanly by row_num.")

    voted = base[pred_cols].apply(lambda row: majority_vote(row.astype(str).tolist()), axis=1)
    base["predicted_label"] = [item[0] for item in voted]
    base["_max_votes"] = [item[1] for item in voted]
    base["seed_consistency"] = base["_max_votes"].map(consistency_label)
    base["is_majority_correct"] = base["predicted_label"] == base["gold_label"]
    return base


def allocate_sample_sizes(errors: pd.DataFrame, target_n: int) -> dict[tuple[str, str], int]:
    counts = errors.groupby(["lang_bucket", "gold_label"]).size().to_dict()
    total = sum(counts.values())
    if total < target_n:
        raise ValueError(f"Only {total} majority errors available; cannot sample {target_n}.")

    raw = {cell: count / total * target_n for cell, count in counts.items()}
    alloc = {cell: min(counts[cell], int(raw[cell])) for cell in counts}
    remaining = target_n - sum(alloc.values())
    fractions = sorted(
        counts,
        key=lambda cell: (raw[cell] - int(raw[cell]), counts[cell]),
        reverse=True,
    )
    idx = 0
    while remaining > 0:
        cell = fractions[idx % len(fractions)]
        if alloc[cell] < counts[cell]:
            alloc[cell] += 1
            remaining -= 1
        idx += 1
        if idx > len(fractions) * (target_n + 1):
            raise RuntimeError("Could not allocate stratified sample sizes.")
    return alloc


def stratified_sample(errors: pd.DataFrame, target_n: int, seed: int) -> pd.DataFrame:
    alloc = allocate_sample_sizes(errors, target_n)
    samples = []
    for (lang, label), n in sorted(alloc.items()):
        cell = errors[(errors["lang_bucket"] == lang) & (errors["gold_label"] == label)].copy()
        cell = cell.assign(_rng=cell["row_num"].astype(str).sample(frac=1, random_state=seed).values)
        cell = cell.sort_values(["_max_votes", "_rng"], ascending=[False, True])
        samples.append(cell.head(n).drop(columns=["_rng"]))
    sampled = pd.concat(samples, ignore_index=True)
    return sampled.sample(frac=1, random_state=seed).reset_index(drop=True)


def build_metadata(
    majority_df: pd.DataFrame,
    errors: pd.DataFrame,
    sample: pd.DataFrame,
    model_dir: Path,
    sample_n: int,
    seed: int,
) -> dict[str, Any]:
    y_true = majority_df["gold_label"].astype(str)
    y_pred = majority_df["predicted_label"].astype(str)
    cell_counts = (
        sample.groupby(["lang_bucket", "gold_label"])
        .size()
        .sort_index()
        .to_dict()
    )
    consistency = (
        errors["seed_consistency"]
        .value_counts()
        .reindex(["5/5", "4/5", "3/5", "<=2/5"], fill_value=0)
        .to_dict()
    )
    return {
        "model_source": str(model_dir),
        "n_test_total": int(len(majority_df)),
        "n_majority_correct": int(majority_df["is_majority_correct"].sum()),
        "n_majority_errors": int(len(errors)),
        "majority_macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "stratified_sample_n": int(sample_n),
        "n_per_lang_x_class_cell": {
            f"{lang}|{label}": int(count)
            for (lang, label), count in cell_counts.items()
        },
        "seed_consistency_distribution": {
            key: int(value) for key, value in consistency.items()
        },
        "sampling_seed": int(seed),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/error_analysis"))
    parser.add_argument("--sample-n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260427)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_dir = find_model_dir(args.model_dir)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    majority_df = load_majority_predictions(model_dir)
    errors = majority_df[~majority_df["is_majority_correct"]].copy()
    sample = stratified_sample(errors, args.sample_n, args.seed)

    blank = sample[[
        "row_num",
        "lang_bucket",
        "domain_norm",
        "text",
        "gold_label",
        "predicted_label",
        "seed_consistency",
    ]].copy()
    blank["error_category"] = ""
    blank["user_notes"] = ""

    csv_path = out_dir / "error_analysis_50_blank.csv"
    metadata_path = out_dir / "error_analysis_metadata.json"
    codebook_path = out_dir / "ERROR_CATEGORY_CODEBOOK.md"

    blank.to_csv(csv_path, index=False, encoding="utf-8-sig")
    metadata = build_metadata(majority_df, errors, sample, model_dir, args.sample_n, args.seed)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    codebook_path.write_text(CODEBOOK, encoding="utf-8")

    print(f"Model source: {model_dir}")
    print(f"Total test rows: {len(majority_df)}")
    print(f"Majority correct: {metadata['n_majority_correct']}")
    print(f"Majority errors: {metadata['n_majority_errors']}")
    print(f"Majority macro-F1: {metadata['majority_macro_f1']:.4f}")
    print("\nSample lang x class distribution:")
    print(sample.groupby(["lang_bucket", "gold_label"]).size().sort_index().to_string())
    print("\nError seed consistency distribution:")
    print(errors["seed_consistency"].value_counts().reindex(["5/5", "4/5", "3/5", "<=2/5"], fill_value=0).to_string())
    print("\nWrote:")
    print(f"  {csv_path}")
    print(f"  {metadata_path}")
    print(f"  {codebook_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
