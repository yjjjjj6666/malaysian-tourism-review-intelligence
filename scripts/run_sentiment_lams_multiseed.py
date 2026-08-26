"""
Run multi-seed sentiment experiments for the thesis main model-selection line.

Target comparison:
1. plain review-level mBERT
2. LAMS-mBERT
3. plain review-level XLM-R
4. Route-B XLM-R + LangGate

This wrapper reuses `pipelines/47_run_lams_backbone_study.py` so that all
variants are trained with the same code path and preprocessing stack.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_ROOT = ROOT / "results" / "sentiment_lams_multiseed"
PIPELINE_SCRIPT = ROOT / "pipelines" / "47_run_lams_backbone_study.py"

MODEL_CONFIG = {
    "plain_mbert": {
        "backbone": "mbert",
        "display_name": "plain review-level mBERT",
        "variant_name": "Selected backbone plain mBERT (review-level)",
        "run_dir": "selected_backbone_plain_reference",
    },
    "lams_mbert": {
        "backbone": "mbert",
        "display_name": "LAMS-mBERT",
        "variant_name": "LAMS-mBERT (LA-Focal + Multi-Task + LangEmbedding)",
        "run_dir": "selected_backbone_lams",
    },
    "plain_xlmr": {
        "backbone": "xlmr",
        "display_name": "plain review-level XLM-R",
        "variant_name": "Selected backbone plain XLM-R (review-level)",
        "run_dir": "selected_backbone_plain_reference",
    },
    "xlmr_langgate": {
        "backbone": "xlmr",
        "display_name": "Route-B XLM-R + LangGate",
        "variant_name": "Route-B XLM-R Tri-Task + LangGate",
        "run_dir": "selected_backbone_routeb_langgate",
    },
}

LANGS = ["en", "zh", "ms", "mixed"]

BACKBONE_PRIMARY_RUN = {
    "mbert": "selected_backbone_lams",
    "xlmr": "selected_backbone_routeb_langgate",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["plain_mbert", "lams_mbert", "plain_xlmr", "xlmr_langgate"],
        choices=sorted(MODEL_CONFIG.keys()),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 2024, 7, 2026],
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--num-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gold-refine-epochs", type=int, default=2)
    parser.add_argument("--gold-refine-learning-rate", type=float, default=5e-6)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def paired_bootstrap_delta(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    macro_deltas: list[float] = []
    neutral_deltas: list[float] = []
    neutral_idx = 1

    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        sample_true = y_true[indices]
        sample_a = pred_a[indices]
        sample_b = pred_b[indices]
        macro_a = _macro_f1(sample_true, sample_a)
        macro_b = _macro_f1(sample_true, sample_b)
        neu_a = _binary_f1(sample_true, sample_a, neutral_idx)
        neu_b = _binary_f1(sample_true, sample_b, neutral_idx)
        macro_deltas.append(macro_b - macro_a)
        neutral_deltas.append(neu_b - neu_a)

    macro_arr = np.asarray(macro_deltas)
    neutral_arr = np.asarray(neutral_deltas)
    return {
        "macro_delta_mean": float(np.mean(macro_arr)),
        "macro_delta_ci_low": float(np.percentile(macro_arr, 2.5)),
        "macro_delta_ci_high": float(np.percentile(macro_arr, 97.5)),
        "macro_delta_prob_positive": float(np.mean(macro_arr > 0.0)),
        "neutral_delta_mean": float(np.mean(neutral_arr)),
        "neutral_delta_ci_low": float(np.percentile(neutral_arr, 2.5)),
        "neutral_delta_ci_high": float(np.percentile(neutral_arr, 97.5)),
        "neutral_delta_prob_positive": float(np.mean(neutral_arr > 0.0)),
    }


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = [0, 1, 2]
    per_label = [_binary_f1(y_true, y_pred, label) for label in labels]
    return float(np.mean(per_label))


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray, label: int) -> float:
    true_pos = int(np.sum((y_true == label) & (y_pred == label)))
    false_pos = int(np.sum((y_true != label) & (y_pred == label)))
    false_neg = int(np.sum((y_true == label) & (y_pred != label)))
    denom = (2 * true_pos) + false_pos + false_neg
    if denom == 0:
        return 0.0
    return float((2 * true_pos) / denom)


def collect_variant_rows(
    seed: int,
    backbone: str,
    run_output_dir: Path,
    models_to_keep: set[str],
) -> list[dict[str, object]]:
    summary_path = run_output_dir / "lams_summary.csv"
    by_lang_path = run_output_dir / "lams_by_language.csv"
    summary_df = pd.read_csv(summary_path)
    by_lang_df = pd.read_csv(by_lang_path)
    rows: list[dict[str, object]] = []

    for model_key, spec in MODEL_CONFIG.items():
        if spec["backbone"] != backbone or model_key not in models_to_keep:
            continue
        variant_name = spec["variant_name"]
        metric_row = summary_df.loc[summary_df["Model_Variant"] == variant_name]
        if metric_row.empty:
            raise KeyError(f"Missing variant row for {variant_name} in {summary_path}")
        metric_row = metric_row.iloc[0]

        row: dict[str, object] = {
            "model_key": model_key,
            "display_name": spec["display_name"],
            "backbone": backbone,
            "seed": seed,
            "val_macro_f1": float(metric_row["Val_Macro_F1"]),
            "val_neutral_f1": float(metric_row["Val_Neutral_F1"]),
            "test_macro_f1": float(metric_row["Test_Macro_F1"]),
            "test_neutral_f1": float(metric_row["Test_Neutral_F1"]),
            "test_accuracy": float(metric_row["Test_Accuracy"]),
        }

        lang_rows = by_lang_df[
            (by_lang_df["Model_Variant"] == variant_name)
            & (by_lang_df["Split"] == "Test")
        ]
        for lang in LANGS:
            subset = lang_rows[lang_rows["Language"] == lang]
            row[f"test_{lang}_macro_f1"] = float(subset.iloc[0]["Macro_F1"]) if not subset.empty else float("nan")
            row[f"test_{lang}_neutral_f1"] = float(subset.iloc[0]["Neutral_F1"]) if not subset.empty else float("nan")
            row[f"test_{lang}_support"] = int(subset.iloc[0]["Support"]) if not subset.empty else 0

        rows.append(row)

    return rows


def load_predictions(run_output_dir: Path, model_key: str) -> pd.DataFrame:
    spec = MODEL_CONFIG[model_key]
    pred_path = run_output_dir / spec["run_dir"] / "test_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions for {model_key}: {pred_path}")
    return pd.read_csv(pred_path)


def run_complete(run_output_dir: Path, backbone: str, selected_models: set[str]) -> bool:
    summary_path = run_output_dir / "lams_summary.csv"
    by_lang_path = run_output_dir / "lams_by_language.csv"
    plain_preds = run_output_dir / "selected_backbone_plain_reference" / "test_predictions.csv"
    if not (summary_path.exists() and by_lang_path.exists() and plain_preds.exists()):
        return False
    for model_key, spec in MODEL_CONFIG.items():
        if spec["backbone"] != backbone or model_key not in selected_models:
            continue
        if model_key.startswith("plain_"):
            continue
        needed = run_output_dir / spec["run_dir"] / "test_predictions.csv"
        if not needed.exists():
            return False
    return True


def mean_std(series: pd.Series) -> tuple[float, float]:
    values = [float(x) for x in series.tolist()]
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return float(statistics.mean(values)), float(statistics.stdev(values))


def build_report(
    out_dir: Path,
    agg_df: pd.DataFrame,
    bootstrap_summary: dict[str, object],
) -> None:
    lines = [
        "# Sentiment Multi-Seed Report",
        "",
        "## Main Stability Summary",
        "",
        agg_df.to_markdown(index=False),
        "",
        "## LAMS-mBERT vs plain mBERT paired bootstrap",
        "",
        f"- Seeds: {bootstrap_summary['seeds']}",
        f"- Bootstrap resamples per seed: {bootstrap_summary['n_bootstrap']}",
        f"- Mean macro delta across seeds: {bootstrap_summary['macro_delta_mean']:.6f}",
        f"- Macro delta 95% CI envelope across seed-specific bootstrap CIs: [{bootstrap_summary['macro_ci_low_envelope']:.6f}, {bootstrap_summary['macro_ci_high_envelope']:.6f}]",
        f"- Mean neutral delta across seeds: {bootstrap_summary['neutral_delta_mean']:.6f}",
        f"- Neutral delta 95% CI envelope across seed-specific bootstrap CIs: [{bootstrap_summary['neutral_ci_low_envelope']:.6f}, {bootstrap_summary['neutral_ci_high_envelope']:.6f}]",
        "",
        "Interpretation rule:",
        "- If the 95% CI crosses 0, write `no significant improvement` in the paper.",
        "",
    ]
    (out_dir / "final_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    selected_models = set(args.models)
    selected_backbones = sorted({MODEL_CONFIG[item]["backbone"] for item in selected_models})

    out_dir = args.out_dir
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = RESULTS_ROOT / f"sentiment_lams_multiseed_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "models": args.models,
        "seeds": args.seeds,
        "device": args.device,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "num_epochs": args.num_epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "gold_refine_epochs": args.gold_refine_epochs,
        "gold_refine_learning_rate": args.gold_refine_learning_rate,
        "n_bootstrap": args.n_bootstrap,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    all_rows: list[dict[str, object]] = []
    bootstrap_records: list[dict[str, object]] = []

    for seed in args.seeds:
        for backbone in selected_backbones:
            run_output_dir = out_dir / "raw_runs" / f"{backbone}_seed_{seed}"
            target_run_name = BACKBONE_PRIMARY_RUN[backbone]
            if args.dry_run:
                print(
                    f"[DRY RUN] Would run {backbone} seed={seed} "
                    f"only_run={target_run_name} -> {run_output_dir}"
                )
                continue

            should_run = not (args.resume and run_complete(run_output_dir, backbone, selected_models))

            if should_run:
                cmd = [
                    sys.executable,
                    str(PIPELINE_SCRIPT),
                    "--backbone",
                    backbone,
                    "--suite",
                    "routeb",
                    "--seed",
                    str(seed),
                    "--output-dir",
                    str(run_output_dir),
                    "--batch-size",
                    str(args.batch_size),
                    "--grad-accum-steps",
                    str(args.grad_accum_steps),
                    "--num-epochs",
                    str(args.num_epochs),
                    "--learning-rate",
                    str(args.learning_rate),
                    "--weight-decay",
                    str(args.weight_decay),
                    "--gold-refine-epochs",
                    str(args.gold_refine_epochs),
                    "--gold-refine-learning-rate",
                    str(args.gold_refine_learning_rate),
                    "--only-run-names",
                    target_run_name,
                ]
                if args.device == "cpu":
                    pass
                elif args.device == "cuda":
                    pass
                print("Running:", " ".join(cmd))
                subprocess.run(cmd, check=True, cwd=ROOT)
            else:
                print(f"[resume] Skipping completed run: backbone={backbone} seed={seed} -> {run_output_dir}")

            all_rows.extend(collect_variant_rows(seed, backbone, run_output_dir, selected_models))

            if backbone == "mbert" and {"plain_mbert", "lams_mbert"}.issubset(selected_models):
                plain_df = load_predictions(run_output_dir, "plain_mbert")
                lams_df = load_predictions(run_output_dir, "lams_mbert")
                y_true = plain_df["true_id"].to_numpy()
                pred_plain = plain_df["pred_id"].to_numpy()
                pred_lams = lams_df["pred_id"].to_numpy()
                bootstrap = paired_bootstrap_delta(
                    y_true,
                    pred_plain,
                    pred_lams,
                    n_boot=args.n_bootstrap,
                    seed=seed,
                )
                bootstrap["seed"] = seed
                bootstrap_records.append(bootstrap)

    if args.dry_run:
        return 0

    per_seed_df = pd.DataFrame(all_rows).sort_values(["model_key", "seed"]).reset_index(drop=True)
    per_seed_path = out_dir / "per_seed_summary.csv"
    per_seed_df.to_csv(per_seed_path, index=False, encoding="utf-8-sig")

    agg_rows: list[dict[str, object]] = []
    for model_key, model_df in per_seed_df.groupby("model_key"):
        row = {
            "model_key": model_key,
            "display_name": model_df["display_name"].iloc[0],
            "n_seeds": int(len(model_df)),
        }
        for metric in ["test_accuracy", "test_macro_f1", "test_neutral_f1", "val_macro_f1", "val_neutral_f1"]:
            mean_value, std_value = mean_std(model_df[metric])
            row[f"{metric}_mean"] = mean_value
            row[f"{metric}_std"] = std_value
        for lang in LANGS:
            metric = f"test_{lang}_macro_f1"
            mean_value, std_value = mean_std(model_df[metric])
            row[f"{metric}_mean"] = mean_value
            row[f"{metric}_std"] = std_value
        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows).sort_values("model_key").reset_index(drop=True)
    agg_df.to_csv(out_dir / "aggregate_summary.csv", index=False, encoding="utf-8-sig")

    bootstrap_df = pd.DataFrame(bootstrap_records)
    if not bootstrap_df.empty:
        bootstrap_df = bootstrap_df.sort_values("seed").reset_index(drop=True)
    bootstrap_df.to_csv(out_dir / "paired_bootstrap_lams_vs_plain_per_seed.csv", index=False, encoding="utf-8-sig")

    if not bootstrap_df.empty:
        bootstrap_summary = {
            "seeds": args.seeds,
            "n_bootstrap": args.n_bootstrap,
            "macro_delta_mean": float(bootstrap_df["macro_delta_mean"].mean()),
            "macro_ci_low_envelope": float(bootstrap_df["macro_delta_ci_low"].min()),
            "macro_ci_high_envelope": float(bootstrap_df["macro_delta_ci_high"].max()),
            "neutral_delta_mean": float(bootstrap_df["neutral_delta_mean"].mean()),
            "neutral_ci_low_envelope": float(bootstrap_df["neutral_delta_ci_low"].min()),
            "neutral_ci_high_envelope": float(bootstrap_df["neutral_delta_ci_high"].max()),
            "per_seed": bootstrap_records,
        }
    else:
        bootstrap_summary = {
            "seeds": args.seeds,
            "n_bootstrap": args.n_bootstrap,
            "per_seed": [],
        }
    (out_dir / "paired_bootstrap_lams_vs_plain_summary.json").write_text(
        json.dumps(bootstrap_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    build_report(out_dir, agg_df, bootstrap_summary)
    print("Outputs saved to", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
