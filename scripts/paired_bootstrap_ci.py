"""
Paired bootstrap 1000-resample 95% CI for two complaint-topic models.

Reads two seed-aggregated runs that produced per-row test_predictions.csv
(one per seed for each model), aligns them by (review_id or row_num),
and reports paired bootstrap confidence intervals on (model_B - model_A)
for: overall macro-F1, per-language macro-F1, per-domain macro-F1.

This is the formal hypothesis-test layer that the multi-seed runs by
themselves do not give you. A multi-seed mean delta of +0.005 with a 95%
CI of (-0.012, +0.022) means "no improvement" no matter how nice the
bar chart looks.

Usage (typical for thesis Table 2):
    python scripts/paired_bootstrap_ci.py \
        --model-a results/complaint_topic_training_round4/multiseed_run_<X>/xlmr_baseline \
        --model-b results/complaint_topic_training_round4/domain_gated_run_<Y>/xlmr_domain_gated \
        --out results/complaint_topic_training_round4/paired_bootstrap_gated_vs_baseline.json

Inputs expected under each --model-* directory:
    seed_*/test_predictions.csv  (with columns: text, label, pred_complaint_topic,
                                  lang_bucket, domain_norm, ...)

Output: a JSON file with mean delta + 95% CI (percentile method) for each
breakdown, plus the per-resample delta histogram bins.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

LABELS = [
    "food", "service", "facility_condition", "cleanliness",
    "value", "location_access", "other",
]
LANG_BUCKETS = ["en", "zh", "ms_related"]
DOMAINS = ["restaurant", "hotel", "attraction", "other_domain"]


def load_seed_predictions(
    model_dir: Path,
    prediction_file: str = "test_predictions.csv",
    split_name: str = "test",
) -> dict[int, pd.DataFrame]:
    """Return {seed: dataframe} for all seed_*/<prediction_file> under model_dir."""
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
        # Recover canonical row id. Prefer keys that are unique in every seed.
        # Some public review IDs repeat after manual augmentation, which breaks
        # pandas Series.map; row_num is stable for these Round-4 splits.
        for key in ("row_num", "round4_local_id", "text_key", "review_id"):
            if key in df.columns and df[key].astype(str).is_unique:
                df = df.assign(_row_key=split_name + ":" + df[key].astype(str))
                break
        else:
            df = df.assign(_row_key=split_name + ":" + df.index.astype(str))
        df = df.assign(_split=split_name)
        out[seed] = df
    return out


def combine_seed_predictions(*seed_maps: dict[int, pd.DataFrame]) -> dict[int, pd.DataFrame]:
    """Concatenate split-specific seed maps, keeping only seeds present in every split."""
    if not seed_maps:
        raise ValueError("No seed maps supplied.")
    common = set(seed_maps[0])
    for seed_map in seed_maps[1:]:
        common &= set(seed_map)
    if not common:
        raise ValueError("No common seeds across requested prediction files.")
    return {
        seed: pd.concat([seed_map[seed] for seed_map in seed_maps], ignore_index=True)
        for seed in sorted(common)
    }


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(
        y_true, y_pred, labels=LABELS, average="macro", zero_division=0
    ))


def aggregate_predictions(seed_dfs: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Majority-vote across seeds (ties broken by alphabetical label).

    For paired bootstrap we need ONE prediction per row per model.
    Multi-seed predictions are reduced via majority vote: this is the
    standard "ensemble of seeds" view used in thesis-style evaluation.
    """
    if not seed_dfs:
        raise ValueError("No seed prediction files found.")
    seeds = sorted(seed_dfs.keys())
    base_cols = ["_row_key", "text", "label", "lang_bucket"]
    if "_split" in seed_dfs[seeds[0]].columns:
        base_cols.append("_split")
    base = seed_dfs[seeds[0]][base_cols].copy()
    if "domain_norm" in seed_dfs[seeds[0]].columns:
        base["domain_norm"] = seed_dfs[seeds[0]]["domain_norm"].values
    elif "domain" in seed_dfs[seeds[0]].columns:
        base["domain_norm"] = seed_dfs[seeds[0]]["domain"].astype(str).str.lower().values
    else:
        base["domain_norm"] = "other_domain"

    pred_matrix = pd.DataFrame({"_row_key": base["_row_key"]})
    for seed in seeds:
        df = seed_dfs[seed].set_index("_row_key")["pred_complaint_topic"]
        pred_matrix[f"seed_{seed}"] = pred_matrix["_row_key"].map(df)

    # Majority vote
    def vote(row):
        counts = row.dropna().value_counts()
        if counts.empty:
            return None
        top = counts.max()
        winners = sorted(counts[counts == top].index.tolist())
        return winners[0]

    base["pred"] = pred_matrix.drop(columns=["_row_key"]).apply(vote, axis=1)
    return base


def seed_level_deltas(
    a_seeds: dict[int, pd.DataFrame],
    b_seeds: dict[int, pd.DataFrame],
) -> dict:
    """Compute per-seed macro-F1 deltas for the P2.5 transfer trigger."""
    common_seeds = sorted(set(a_seeds) & set(b_seeds))
    records = []
    for seed in common_seeds:
        a = a_seeds[seed][["_row_key", "label", "pred_complaint_topic"]].rename(
            columns={"pred_complaint_topic": "pred_a"}
        )
        b = b_seeds[seed][["_row_key", "pred_complaint_topic"]].rename(
            columns={"pred_complaint_topic": "pred_b"}
        )
        merged = a.merge(b, on="_row_key", how="inner")
        if merged.empty:
            continue
        y_true = merged["label"].to_numpy()
        f1_a = macro_f1(y_true, merged["pred_a"].to_numpy())
        f1_b = macro_f1(y_true, merged["pred_b"].to_numpy())
        records.append({
            "seed": int(seed),
            "n_aligned": int(len(merged)),
            "macro_f1_a": f1_a,
            "macro_f1_b": f1_b,
            "delta": float(f1_b - f1_a),
        })

    wins = sum(1 for row in records if row["delta"] > 0)
    losses = sum(1 for row in records if row["delta"] < 0)
    ties = sum(1 for row in records if row["delta"] == 0)
    return {
        "common_seeds": common_seeds,
        "records": records,
        "wins": int(wins),
        "losses": int(losses),
        "ties": int(ties),
    }


def paired_bootstrap(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    n_resamples: int = 1000,
    seed: int = 20260425,
) -> dict:
    """Paired bootstrap on macro-F1 (B - A), overall + per-language + per-domain."""
    merged = df_a.merge(
        df_b[["_row_key", "pred"]].rename(columns={"pred": "pred_b"}),
        on="_row_key", how="inner",
    ).rename(columns={"pred": "pred_a"})

    n = len(merged)
    if n == 0:
        raise ValueError("No common rows between model_a and model_b predictions.")

    rng = np.random.default_rng(seed)
    y_true = merged["label"].to_numpy()
    pa = merged["pred_a"].to_numpy()
    pb = merged["pred_b"].to_numpy()

    def bootstrap_for_mask(mask: np.ndarray) -> dict:
        idxs = np.where(mask)[0]
        m = len(idxs)
        if m == 0:
            return {"n": 0, "mean_delta": None, "ci_low": None, "ci_high": None,
                    "macro_f1_a": None, "macro_f1_b": None}
        f1_a = macro_f1(y_true[idxs], pa[idxs])
        f1_b = macro_f1(y_true[idxs], pb[idxs])
        deltas = []
        for _ in range(n_resamples):
            sample = rng.choice(idxs, size=m, replace=True)
            d = macro_f1(y_true[sample], pb[sample]) - macro_f1(y_true[sample], pa[sample])
            deltas.append(d)
        deltas = np.array(deltas)
        return {
            "n": int(m),
            "macro_f1_a": f1_a,
            "macro_f1_b": f1_b,
            "mean_delta": float(deltas.mean()),
            "ci_low": float(np.percentile(deltas, 2.5)),
            "ci_high": float(np.percentile(deltas, 97.5)),
            "frac_positive": float((deltas > 0).mean()),
        }

    result = {
        "n_resamples": n_resamples,
        "n_total": int(n),
        "overall": bootstrap_for_mask(np.ones(n, dtype=bool)),
        "per_language": {},
        "per_domain": {},
    }
    for lang in LANG_BUCKETS:
        mask = (merged["lang_bucket"] == lang).to_numpy()
        result["per_language"][lang] = bootstrap_for_mask(mask)
    for dom in DOMAINS:
        mask = (merged["domain_norm"] == dom).to_numpy()
        result["per_domain"][dom] = bootstrap_for_mask(mask)
    return result


def add_decision_fields(result: dict, seed_deltas: dict) -> dict:
    """Attach the frozen P2.5 trigger rule to a bootstrap result."""
    result["seed_level"] = seed_deltas
    overall = result["overall"]
    result["p25_trigger_rule"] = (
        "mean_delta >= +0.005 AND ci_high > +0.010 AND seed wins/losses >= 4/1"
    )
    result["triggers_p25_transfer"] = bool(
        overall.get("mean_delta") is not None
        and overall["mean_delta"] >= 0.005
        and overall.get("ci_high") is not None
        and overall["ci_high"] > 0.010
        and seed_deltas["wins"] >= 4
        and seed_deltas["losses"] <= 1
    )
    return result


def evaluate_seed_maps(
    a_seeds: dict[int, pd.DataFrame],
    b_seeds: dict[int, pd.DataFrame],
    n_resamples: int,
    seed: int,
) -> dict:
    df_a = aggregate_predictions(a_seeds)
    df_b = aggregate_predictions(b_seeds)
    result = paired_bootstrap(df_a, df_b, n_resamples=n_resamples, seed=seed)
    seed_deltas = seed_level_deltas(a_seeds, b_seeds)
    return add_decision_fields(result, seed_deltas)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-a", type=Path, required=True,
                   help="Directory containing seed_*/test_predictions.csv (baseline).")
    p.add_argument("--model-b", type=Path, required=True,
                   help="Directory containing seed_*/test_predictions.csv (proposed).")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20260425)
    p.add_argument(
        "--include-audit",
        action="store_true",
        help=(
            "Also load seed_*/natural_audit_predictions.csv and report both "
            "test_only and test_plus_audit bootstrap results."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    a_test = load_seed_predictions(args.model_a, "test_predictions.csv", "test")
    b_test = load_seed_predictions(args.model_b, "test_predictions.csv", "test")
    print(f"model_a test seeds: {sorted(a_test)}  (n={len(a_test)})")
    print(f"model_b test seeds: {sorted(b_test)}  (n={len(b_test)})")

    test_only = evaluate_seed_maps(
        a_test, b_test, n_resamples=args.n_resamples, seed=args.seed
    )

    result = test_only
    if args.include_audit:
        a_audit = load_seed_predictions(
            args.model_a, "natural_audit_predictions.csv", "natural_audit"
        )
        b_audit = load_seed_predictions(
            args.model_b, "natural_audit_predictions.csv", "natural_audit"
        )
        print(f"model_a audit seeds: {sorted(a_audit)}  (n={len(a_audit)})")
        print(f"model_b audit seeds: {sorted(b_audit)}  (n={len(b_audit)})")
        if not a_audit or not b_audit:
            raise ValueError(
                "--include-audit requires seed_*/natural_audit_predictions.csv "
                "under both --model-a and --model-b."
            )
        a_plus = combine_seed_predictions(a_test, a_audit)
        b_plus = combine_seed_predictions(b_test, b_audit)
        test_plus_audit = evaluate_seed_maps(
            a_plus, b_plus, n_resamples=args.n_resamples, seed=args.seed
        )
        result = {
            "include_audit": True,
            "primary_scope": "test_plus_audit",
            "test_only": test_only,
            "test_plus_audit": test_plus_audit,
            # Keep the historical top-level keys pointed at the primary scope
            # so downstream quick readers can still inspect result["overall"].
            **test_plus_audit,
        }
    else:
        result["include_audit"] = False
        result["primary_scope"] = "test_only"

    result["model_a"] = str(args.model_a)
    result["model_b"] = str(args.model_b)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    def print_summary(label: str, summary: dict) -> None:
        o = summary["overall"]
        seed_deltas = summary["seed_level"]
        print(f"\n{label} paired bootstrap (B - A) macro-F1:")
        print(f"  A={o['macro_f1_a']:.4f}  B={o['macro_f1_b']:.4f}  "
              f"delta_mean={o['mean_delta']:+.4f}  "
              f"95% CI=({o['ci_low']:+.4f}, {o['ci_high']:+.4f})  "
              f"frac>0={o['frac_positive']:.2f}")
        sig = (o["ci_low"] is not None) and (o["ci_low"] > 0 or o["ci_high"] < 0)
        print(f"  significant (CI excludes 0): {sig}")
        print(
            "  seed wins/losses/ties: "
            f"{seed_deltas['wins']} / {seed_deltas['losses']} / {seed_deltas['ties']}"
        )
        print(f"  triggers P2.5 transfer: {summary['triggers_p25_transfer']}")

    if args.include_audit:
        print_summary("Test-only", result["test_only"])
        print_summary("Test+audit", result["test_plus_audit"])
    else:
        print_summary("Overall", result)
    print(f"\nWrote: {args.out}")


if __name__ == "__main__":
    main()
