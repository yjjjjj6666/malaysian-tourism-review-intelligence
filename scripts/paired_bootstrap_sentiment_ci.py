"""
Paired bootstrap CI for two multi-seed sentiment models.

Expected input layout:
    model_dir/
      seed_42/test_predictions.csv
      seed_123/test_predictions.csv
      ...

Each prediction file must contain true_id, pred_id, and either review_id or a
stable row order. The script majority-votes across seeds before bootstrapping.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


LABELS = [0, 1, 2]
LANGS = ["en", "zh", "ms", "mixed", "unknown"]


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))


def neutral_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score((y_true == 1).astype(int), (y_pred == 1).astype(int), zero_division=0))


def load_seed_predictions(model_dir: Path, prediction_file: str) -> dict[int, pd.DataFrame]:
    out: dict[int, pd.DataFrame] = {}
    for seed_dir in sorted(model_dir.glob("seed_*")):
        try:
            seed = int(seed_dir.name.split("_", 1)[1])
        except ValueError:
            continue
        path = seed_dir / prediction_file
        if not path.exists():
            continue
        df = pd.read_csv(path)
        missing = {"true_id", "pred_id"} - set(df.columns)
        if missing:
            raise ValueError(f"{path} missing required columns: {sorted(missing)}")
        if "review_id" in df.columns and df["review_id"].astype(str).is_unique:
            df = df.assign(_row_key=df["review_id"].astype(str))
        else:
            df = df.assign(_row_key=df.index.astype(str))
        if "final_lang" not in df.columns:
            df["final_lang"] = "unknown"
        out[seed] = df
    if not out:
        raise FileNotFoundError(f"No seed_*/{prediction_file} files found under {model_dir}")
    return out


def aggregate_predictions(seed_dfs: dict[int, pd.DataFrame]) -> pd.DataFrame:
    seeds = sorted(seed_dfs)
    base = seed_dfs[seeds[0]][["_row_key", "true_id", "final_lang"]].copy()
    pred_matrix = pd.DataFrame({"_row_key": base["_row_key"]})
    for seed in seeds:
        pred_by_key = seed_dfs[seed].set_index("_row_key")["pred_id"]
        pred_matrix[f"seed_{seed}"] = pred_matrix["_row_key"].map(pred_by_key)

    def vote(row: pd.Series) -> int | None:
        counts = row.dropna().astype(int).value_counts()
        if counts.empty:
            return None
        top = counts.max()
        return int(sorted(counts[counts == top].index.tolist())[0])

    base["pred"] = pred_matrix.drop(columns=["_row_key"]).apply(vote, axis=1)
    base = base.dropna(subset=["pred"]).copy()
    base["true_id"] = base["true_id"].astype(int)
    base["pred"] = base["pred"].astype(int)
    return base


def seed_level_deltas(a_seeds: dict[int, pd.DataFrame], b_seeds: dict[int, pd.DataFrame]) -> dict[str, object]:
    records = []
    for seed in sorted(set(a_seeds) & set(b_seeds)):
        a = a_seeds[seed][["_row_key", "true_id", "pred_id"]].rename(columns={"pred_id": "pred_a"})
        b = b_seeds[seed][["_row_key", "pred_id"]].rename(columns={"pred_id": "pred_b"})
        merged = a.merge(b, on="_row_key", how="inner")
        if merged.empty:
            continue
        y_true = merged["true_id"].to_numpy(dtype=int)
        f1_a = macro_f1(y_true, merged["pred_a"].to_numpy(dtype=int))
        f1_b = macro_f1(y_true, merged["pred_b"].to_numpy(dtype=int))
        records.append(
            {
                "seed": int(seed),
                "n_aligned": int(len(merged)),
                "macro_f1_a": f1_a,
                "macro_f1_b": f1_b,
                "delta": float(f1_b - f1_a),
            }
        )
    wins = sum(1 for row in records if row["delta"] > 0)
    losses = sum(1 for row in records if row["delta"] < 0)
    ties = sum(1 for row in records if row["delta"] == 0)
    return {"records": records, "wins": int(wins), "losses": int(losses), "ties": int(ties)}


def paired_bootstrap(
    a_df: pd.DataFrame,
    b_df: pd.DataFrame,
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, object]:
    merged = a_df.merge(
        b_df[["_row_key", "pred"]].rename(columns={"pred": "pred_b"}),
        on="_row_key",
        how="inner",
    ).rename(columns={"pred": "pred_a"})
    if merged.empty:
        raise ValueError("No common rows between model predictions.")

    rng = np.random.default_rng(seed)
    y_true = merged["true_id"].to_numpy(dtype=int)
    pred_a = merged["pred_a"].to_numpy(dtype=int)
    pred_b = merged["pred_b"].to_numpy(dtype=int)

    def bootstrap_mask(mask: np.ndarray) -> dict[str, object]:
        idxs = np.where(mask)[0]
        m = len(idxs)
        if m == 0:
            return {
                "n": 0,
                "macro_f1_a": None,
                "macro_f1_b": None,
                "macro_delta_mean": None,
                "macro_ci_low": None,
                "macro_ci_high": None,
                "macro_frac_positive": None,
                "neutral_f1_a": None,
                "neutral_f1_b": None,
                "neutral_delta_mean": None,
                "neutral_ci_low": None,
                "neutral_ci_high": None,
                "neutral_frac_positive": None,
            }
        macro_deltas = []
        neutral_deltas = []
        for _ in range(n_resamples):
            sample = rng.choice(idxs, size=m, replace=True)
            macro_deltas.append(macro_f1(y_true[sample], pred_b[sample]) - macro_f1(y_true[sample], pred_a[sample]))
            neutral_deltas.append(neutral_f1(y_true[sample], pred_b[sample]) - neutral_f1(y_true[sample], pred_a[sample]))
        macro_arr = np.asarray(macro_deltas)
        neutral_arr = np.asarray(neutral_deltas)
        return {
            "n": int(m),
            "macro_f1_a": macro_f1(y_true[idxs], pred_a[idxs]),
            "macro_f1_b": macro_f1(y_true[idxs], pred_b[idxs]),
            "macro_delta_mean": float(macro_arr.mean()),
            "macro_ci_low": float(np.percentile(macro_arr, 2.5)),
            "macro_ci_high": float(np.percentile(macro_arr, 97.5)),
            "macro_frac_positive": float((macro_arr > 0).mean()),
            "neutral_f1_a": neutral_f1(y_true[idxs], pred_a[idxs]),
            "neutral_f1_b": neutral_f1(y_true[idxs], pred_b[idxs]),
            "neutral_delta_mean": float(neutral_arr.mean()),
            "neutral_ci_low": float(np.percentile(neutral_arr, 2.5)),
            "neutral_ci_high": float(np.percentile(neutral_arr, 97.5)),
            "neutral_frac_positive": float((neutral_arr > 0).mean()),
        }

    result = {
        "n_resamples": int(n_resamples),
        "n_total": int(len(merged)),
        "overall": bootstrap_mask(np.ones(len(merged), dtype=bool)),
        "per_language": {},
    }
    for lang in LANGS:
        result["per_language"][lang] = bootstrap_mask((merged["final_lang"] == lang).to_numpy())
    return result


def add_decision_fields(result: dict[str, object], seed_deltas: dict[str, object]) -> dict[str, object]:
    overall = result["overall"]
    result["seed_level"] = seed_deltas
    result["stable_positive_trend_rule"] = (
        "macro_delta_mean >= +0.005 AND macro_ci_high > +0.010 AND seed wins/losses >= 4/1"
    )
    result["stable_positive_trend"] = bool(
        overall["macro_delta_mean"] is not None
        and overall["macro_delta_mean"] >= 0.005
        and overall["macro_ci_high"] is not None
        and overall["macro_ci_high"] > 0.010
        and seed_deltas["wins"] >= 4
        and seed_deltas["losses"] <= 1
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prediction-file", default="test_predictions.csv")
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260427)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    a_seeds = load_seed_predictions(args.model_a, args.prediction_file)
    b_seeds = load_seed_predictions(args.model_b, args.prediction_file)
    result = paired_bootstrap(
        aggregate_predictions(a_seeds),
        aggregate_predictions(b_seeds),
        n_resamples=args.n_resamples,
        seed=args.seed,
    )
    result.update(
        {
            "model_a": str(args.model_a),
            "model_b": str(args.model_b),
            "prediction_file": args.prediction_file,
        }
    )
    result = add_decision_fields(result, seed_level_deltas(a_seeds, b_seeds))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
