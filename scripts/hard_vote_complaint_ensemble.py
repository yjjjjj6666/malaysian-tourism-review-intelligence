"""
P5 hard-voting ensemble for Round-4 complaint topic classification.

This script is intentionally CPU-only and prediction-only. It does not train
models. By default it combines all available 5-seed complaint predictions from:

- plain XLM-R baseline
- mBERT baseline
- XLM-R focal
- Domain-Gated XLM-R v1
- TAPT XLM-R
- DAG-XLM-R v2-lite

The ensemble prediction is a majority vote over all model-seed predictions
for each row. The reference baseline is the seed-voted plain XLM-R baseline.
Outputs include test-only and test+natural-audit paired bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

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
LANG_BUCKETS = ["en", "zh", "ms_related"]
DOMAINS = ["restaurant", "hotel", "attraction", "other_domain"]


@dataclass(frozen=True)
class ModelSource:
    name: str
    path: Path


DEFAULT_SOURCES = [
    ModelSource(
        "xlmr_baseline",
        ROOT
        / "results"
        / "complaint_topic_training_round4"
        / "complaint_topic_round4_multiseed_results_20260424_060226"
        / "xlmr_baseline",
    ),
    ModelSource(
        "mbert_baseline",
        ROOT / "journal_gpu_results" / "G1_mbert_complaint_round4_5seed" / "mbert_baseline",
    ),
    ModelSource(
        "xlmr_focal",
        ROOT
        / "results"
        / "complaint_topic_training_round4"
        / "complaint_topic_round4_multiseed_results_20260424_060226"
        / "xlmr_focal",
    ),
    ModelSource(
        "domain_gated_v1",
        ROOT / "journal_gpu_results" / "G3_domain_gated_xlmr_round4_5seed" / "xlmr_domain_gated",
    ),
    ModelSource(
        "tapt_xlmr",
        ROOT / "p2_tapt_xlmr_outputs_REPORTS" / "p2_tapt_xlmr_results" / "tapt_xlmr",
    ),
    ModelSource(
        "dag_xlmr_v2_lite",
        ROOT
        / "p3_dag_xlmr_v2_lite_outputs_REPORTS"
        / "P3_dag_xlmr_v2_lite"
        / "dag_xlmr_v2_lite",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "complaint_topic_training_round4" / "p5_hard_vote_ensemble",
    )
    parser.add_argument("--n-resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260427)
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        help="Optional model source names to exclude from the ensemble.",
    )
    return parser.parse_args()


def normalize_domain(value: str) -> str:
    v = (value or "").strip().lower()
    if v in DOMAINS:
        return v
    if v.startswith("rest"):
        return "restaurant"
    if v.startswith("hot"):
        return "hotel"
    if v.startswith("attr") or v.startswith("sight") or v.startswith("poi"):
        return "attraction"
    return "other_domain"


def row_key_for(df: pd.DataFrame, split_name: str) -> pd.Series:
    for key in ("row_num", "round4_local_id", "text_key", "review_id"):
        if key in df.columns and df[key].astype(str).is_unique:
            return split_name + ":" + df[key].astype(str)
    return pd.Series([f"{split_name}:{i}" for i in range(len(df))], index=df.index)


def load_prediction_file(path: Path, split_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"label", "pred_complaint_topic", "text", "lang_bucket"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    df = df.copy()
    df["_row_key"] = row_key_for(df, split_name)
    df["_split"] = split_name
    if "domain_norm" not in df.columns:
        if "domain" in df.columns:
            df["domain_norm"] = df["domain"].fillna("").astype(str).map(normalize_domain)
        else:
            df["domain_norm"] = "other_domain"
    return df


def load_model_split(source: ModelSource, split_name: str, prediction_file: str) -> dict[str, pd.DataFrame]:
    if not source.path.exists():
        raise FileNotFoundError(f"Missing model source {source.name}: {source.path}")
    out: dict[str, pd.DataFrame] = {}
    for seed_dir in sorted(source.path.glob("seed_*")):
        try:
            seed = int(seed_dir.name.split("_", 1)[1])
        except ValueError:
            continue
        path = seed_dir / prediction_file
        if not path.exists():
            raise FileNotFoundError(f"Missing prediction file for {source.name} {seed_dir.name}: {path}")
        voter_id = f"{source.name}__seed_{seed}"
        out[voter_id] = load_prediction_file(path, split_name)
    if not out:
        raise ValueError(f"No seed predictions found for {source.name}: {source.path}")
    return out


def majority_vote(labels: list[str]) -> tuple[str, int, int]:
    counts = pd.Series(labels).value_counts()
    top = int(counts.max())
    winners = sorted(counts[counts == top].index.tolist())
    pred = str(winners[0])
    second = int(counts.iloc[1]) if len(counts) > 1 else 0
    return pred, top, top - second


def aggregate_voters(
    voter_frames: dict[str, pd.DataFrame],
    output_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not voter_frames:
        raise ValueError("No voter frames provided.")
    common_keys: set[str] | None = None
    for df in voter_frames.values():
        keys = set(df["_row_key"].astype(str))
        common_keys = keys if common_keys is None else common_keys & keys
    if not common_keys:
        raise ValueError(f"No common row keys across voters for {output_name}.")

    first_id = sorted(voter_frames)[0]
    base = voter_frames[first_id].set_index("_row_key")
    rows = base.loc[sorted(common_keys), ["text", "label", "lang_bucket", "domain_norm", "_split"]].copy()
    vote_columns = {}
    for voter_id, df in voter_frames.items():
        pred = df.set_index("_row_key").loc[rows.index, "pred_complaint_topic"].astype(str)
        vote_columns[voter_id] = pred
    vote_df = pd.DataFrame(vote_columns, index=rows.index)

    preds = []
    top_counts = []
    margins = []
    for _, row in vote_df.iterrows():
        pred, top_count, margin = majority_vote(row.dropna().astype(str).tolist())
        preds.append(pred)
        top_counts.append(top_count)
        margins.append(margin)

    out = rows.reset_index().rename(columns={"index": "_row_key"})
    out["pred_complaint_topic"] = preds
    out["correct"] = out["pred_complaint_topic"].eq(out["label"])
    out["vote_top_count"] = top_counts
    out["vote_margin"] = margins
    out["n_voters"] = len(voter_frames)
    out["voter_group"] = output_name
    return out, vote_df.reset_index()


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))


def score_prediction_frame(df: pd.DataFrame) -> dict:
    y_true = df["label"].to_numpy()
    y_pred = df["pred_complaint_topic"].to_numpy()
    return {
        "n": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": macro_f1(y_true, y_pred),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
    }


def paired_bootstrap(
    baseline: pd.DataFrame,
    ensemble: pd.DataFrame,
    n_resamples: int,
    seed: int,
) -> dict:
    merged = baseline[["_row_key", "label", "lang_bucket", "domain_norm", "pred_complaint_topic"]].rename(
        columns={"pred_complaint_topic": "pred_a"}
    ).merge(
        ensemble[["_row_key", "pred_complaint_topic"]].rename(columns={"pred_complaint_topic": "pred_b"}),
        on="_row_key",
        how="inner",
    )
    if merged.empty:
        raise ValueError("No aligned rows for bootstrap.")

    rng = np.random.default_rng(seed)
    y_true = merged["label"].to_numpy()
    pa = merged["pred_a"].to_numpy()
    pb = merged["pred_b"].to_numpy()

    def bootstrap_for_mask(mask: np.ndarray) -> dict:
        idxs = np.where(mask)[0]
        m = len(idxs)
        if m == 0:
            return {
                "n": 0,
                "macro_f1_a": None,
                "macro_f1_b": None,
                "mean_delta": None,
                "ci_low": None,
                "ci_high": None,
                "frac_positive": None,
            }
        f1_a = macro_f1(y_true[idxs], pa[idxs])
        f1_b = macro_f1(y_true[idxs], pb[idxs])
        deltas = []
        for _ in range(n_resamples):
            sample = rng.choice(idxs, size=m, replace=True)
            deltas.append(macro_f1(y_true[sample], pb[sample]) - macro_f1(y_true[sample], pa[sample]))
        arr = np.asarray(deltas)
        return {
            "n": int(m),
            "macro_f1_a": f1_a,
            "macro_f1_b": f1_b,
            "mean_delta": float(arr.mean()),
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
            "frac_positive": float((arr > 0).mean()),
        }

    result = {
        "n_resamples": n_resamples,
        "n_total": int(len(merged)),
        "overall": bootstrap_for_mask(np.ones(len(merged), dtype=bool)),
        "per_language": {},
        "per_domain": {},
    }
    for lang in LANG_BUCKETS:
        result["per_language"][lang] = bootstrap_for_mask((merged["lang_bucket"] == lang).to_numpy())
    for dom in DOMAINS:
        result["per_domain"][dom] = bootstrap_for_mask((merged["domain_norm"] == dom).to_numpy())
    return result


def build_split_outputs(
    sources: list[ModelSource],
    baseline_source: ModelSource,
    split_name: str,
    prediction_file: str,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    all_voters: dict[str, pd.DataFrame] = {}
    source_counts = {}
    for source in sources:
        frames = load_model_split(source, split_name, prediction_file)
        source_counts[source.name] = len(frames)
        all_voters.update(frames)

    baseline_voters = load_model_split(baseline_source, split_name, prediction_file)
    baseline_pred, baseline_votes = aggregate_voters(baseline_voters, f"{baseline_source.name}_seed_vote")
    ensemble_pred, ensemble_votes = aggregate_voters(all_voters, "hard_vote_all_models")

    common = set(baseline_pred["_row_key"]) & set(ensemble_pred["_row_key"])
    if len(common) != len(baseline_pred) or len(common) != len(ensemble_pred):
        raise ValueError(
            f"Alignment mismatch for {split_name}: baseline={len(baseline_pred)} "
            f"ensemble={len(ensemble_pred)} common={len(common)}"
        )

    baseline_pred.to_csv(out_dir / f"{split_name}_xlmr_seed_vote_predictions.csv", index=False, encoding="utf-8-sig")
    ensemble_pred.to_csv(out_dir / f"{split_name}_hard_vote_predictions.csv", index=False, encoding="utf-8-sig")
    baseline_votes.to_csv(out_dir / f"{split_name}_xlmr_seed_vote_matrix.csv", index=False, encoding="utf-8-sig")
    ensemble_votes.to_csv(out_dir / f"{split_name}_hard_vote_matrix.csv", index=False, encoding="utf-8-sig")

    meta = {
        "split": split_name,
        "prediction_file": prediction_file,
        "source_vote_counts": source_counts,
        "n_total_voters": int(sum(source_counts.values())),
        "baseline": score_prediction_frame(baseline_pred),
        "ensemble": score_prediction_frame(ensemble_pred),
    }
    return baseline_pred, ensemble_pred, meta


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded = set(args.exclude)
    sources = [s for s in DEFAULT_SOURCES if s.name not in excluded]
    if not sources:
        raise ValueError("All sources were excluded.")
    baseline_source = next(s for s in DEFAULT_SOURCES if s.name == "xlmr_baseline")

    test_a, test_b, test_meta = build_split_outputs(
        sources, baseline_source, "test", "test_predictions.csv", out_dir
    )
    audit_a, audit_b, audit_meta = build_split_outputs(
        sources, baseline_source, "natural_audit", "natural_audit_predictions.csv", out_dir
    )
    plus_a = pd.concat([test_a, audit_a], ignore_index=True)
    plus_b = pd.concat([test_b, audit_b], ignore_index=True)

    test_boot = paired_bootstrap(test_a, test_b, args.n_resamples, args.seed)
    plus_boot = paired_bootstrap(plus_a, plus_b, args.n_resamples, args.seed)

    test_result = {
        "scope": "test_only",
        "model_a": "xlmr_baseline_seed_vote",
        "model_b": "p5_hard_vote_ensemble",
        "sources": [{"name": s.name, "path": str(s.path)} for s in sources],
        "metadata": test_meta,
        **test_boot,
    }
    plus_result = {
        "scope": "test_plus_audit",
        "model_a": "xlmr_baseline_seed_vote",
        "model_b": "p5_hard_vote_ensemble",
        "sources": [{"name": s.name, "path": str(s.path)} for s in sources],
        "metadata": {
            "test": test_meta,
            "natural_audit": audit_meta,
            "combined": {
                "baseline": score_prediction_frame(plus_a),
                "ensemble": score_prediction_frame(plus_b),
            },
        },
        **plus_boot,
    }

    (out_dir / "p5_hard_vote_vs_xlmr_test_only_bootstrap.json").write_text(
        json.dumps(test_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "p5_hard_vote_vs_xlmr_test_plus_audit_bootstrap.json").write_text(
        json.dumps(plus_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary_rows = [
        {
            "scope": "test_only",
            "n": test_result["overall"]["n"],
            "xlmr_seed_vote_macro_f1": test_result["overall"]["macro_f1_a"],
            "hard_vote_macro_f1": test_result["overall"]["macro_f1_b"],
            "mean_delta": test_result["overall"]["mean_delta"],
            "ci_low": test_result["overall"]["ci_low"],
            "ci_high": test_result["overall"]["ci_high"],
            "frac_positive": test_result["overall"]["frac_positive"],
        },
        {
            "scope": "test_plus_audit",
            "n": plus_result["overall"]["n"],
            "xlmr_seed_vote_macro_f1": plus_result["overall"]["macro_f1_a"],
            "hard_vote_macro_f1": plus_result["overall"]["macro_f1_b"],
            "mean_delta": plus_result["overall"]["mean_delta"],
            "ci_low": plus_result["overall"]["ci_low"],
            "ci_high": plus_result["overall"]["ci_high"],
            "frac_positive": plus_result["overall"]["frac_positive"],
        },
    ]
    pd.DataFrame(summary_rows).to_csv(out_dir / "p5_hard_vote_summary.csv", index=False, encoding="utf-8-sig")

    lines = [
        "# P5 Hard-Voting Ensemble Report",
        "",
        f"Output directory: `{out_dir}`",
        "",
        "## Sources",
        "",
    ]
    for source in sources:
        lines.append(f"- {source.name}: `{source.path}`")
    lines.extend(["", "## Bootstrap Summary", ""])
    for row in summary_rows:
        lines.append(
            f"- {row['scope']}: XLM-R={row['xlmr_seed_vote_macro_f1']:.4f}, "
            f"hard-vote={row['hard_vote_macro_f1']:.4f}, "
            f"delta={row['mean_delta']:+.4f}, "
            f"95% CI=({row['ci_low']:+.4f}, {row['ci_high']:+.4f}), "
            f"frac_positive={row['frac_positive']:.3f}"
        )
    lines.append("")
    lines.append("Claim improvement only if the 95% CI excludes zero on the positive side.")
    (out_dir / "final_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\nP5 hard-vote completed:", out_dir)
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
