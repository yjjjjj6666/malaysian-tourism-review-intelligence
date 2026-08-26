from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, hamming_loss, precision_recall_fscore_support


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
SPLITS = ["val", "test", "natural_audit"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=Path("results/round7_targeted_eval_outputs/round7_targeted_eval_5seed_len256_ep12_per_label"),
    )
    parser.add_argument("--model", default="my_tourxlm_r_ml")
    parser.add_argument("--out-dir", type=Path, default=Path("results/round7_decision_rule_calibration"))
    parser.add_argument("--file-prefix", default="round7")
    parser.add_argument("--round-label", default="Round 7")
    return parser.parse_args()


def parse_label_set(value: object) -> set[str]:
    if value is None or pd.isna(value):
        return set()
    return {part.strip() for part in str(value).split(";") if part.strip() in LABELS}


def y_true_from_frame(df: pd.DataFrame) -> np.ndarray:
    return np.asarray(
        [[1 if label in parse_label_set(value) else 0 for label in LABELS] for value in df["true_label_set"]],
        dtype=int,
    )


def scores_from_frame(df: pd.DataFrame) -> np.ndarray:
    return df[[f"score_{label}" for label in LABELS]].to_numpy(dtype=float)


def ensure_at_least_one_label(scores: np.ndarray, pred: np.ndarray) -> np.ndarray:
    fixed = pred.copy()
    empty = fixed.sum(axis=1) == 0
    if empty.any():
        fixed[np.where(empty)[0], scores[empty].argmax(axis=1)] = 1
    return fixed


def predict(
    scores: np.ndarray,
    thresholds: np.ndarray,
    other_margin: float | None = None,
    max_labels: int | None = None,
) -> np.ndarray:
    pred = (scores >= thresholds.reshape(1, -1)).astype(int)
    other_idx = LABELS.index("other")
    location_idx = LABELS.index("location_access")
    specific = [idx for idx, label in enumerate(LABELS) if label != "other"]

    if other_margin is not None:
        for row_idx in range(pred.shape[0]):
            if pred[row_idx, other_idx] and pred[row_idx, specific].any():
                max_specific = float(scores[row_idx, specific].max())
                if float(scores[row_idx, other_idx]) <= max_specific + other_margin:
                    pred[row_idx, other_idx] = 0

    if max_labels is not None:
        for row_idx in range(pred.shape[0]):
            active = np.where(pred[row_idx] == 1)[0]
            if len(active) <= max_labels:
                continue
            ordered = active[np.argsort(scores[row_idx, active])[::-1]]
            keep = set(ordered[:max_labels].tolist())
            # Prefer dropping broad labels first when scores are close.
            for broad_idx in [other_idx, location_idx]:
                if broad_idx in active and broad_idx not in keep:
                    pred[row_idx, broad_idx] = 0
            active = np.where(pred[row_idx] == 1)[0]
            if len(active) > max_labels:
                ordered = active[np.argsort(scores[row_idx, active])[::-1]]
                remove = ordered[max_labels:]
                pred[row_idx, remove] = 0

    return ensure_at_least_one_label(scores, pred)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "subset_accuracy": float((y_true == y_pred).all(axis=1).mean()),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "pred_label_cardinality": float(y_pred.sum(axis=1).mean()),
    }


def load_current_thresholds(seed_dir: Path) -> np.ndarray:
    payload = json.loads((seed_dir / "metrics.json").read_text(encoding="utf-8"))
    threshold = payload.get("threshold", [0.5] * len(LABELS))
    return np.asarray(threshold, dtype=float)


def coordinate_search(y_true: np.ndarray, scores: np.ndarray, start: np.ndarray) -> np.ndarray:
    grid = np.round(np.arange(0.15, 0.91, 0.05), 2)
    thresholds = start.copy()
    best = compute_metrics(y_true, predict(scores, thresholds))["macro_f1"]
    for _ in range(5):
        improved = False
        for idx in range(len(LABELS)):
            local_best = best
            local_value = thresholds[idx]
            for value in grid:
                trial = thresholds.copy()
                trial[idx] = float(value)
                score = compute_metrics(y_true, predict(scores, trial))["macro_f1"]
                if score > local_best:
                    local_best = score
                    local_value = float(value)
            if local_best > best:
                thresholds[idx] = local_value
                best = local_best
                improved = True
        if not improved:
            break
    return thresholds


def search_target_thresholds(y_true: np.ndarray, scores: np.ndarray, start: np.ndarray) -> np.ndarray:
    grid = np.round(np.arange(0.15, 0.91, 0.05), 2)
    other_idx = LABELS.index("other")
    location_idx = LABELS.index("location_access")
    best_thresholds = start.copy()
    best = compute_metrics(y_true, predict(scores, best_thresholds))["macro_f1"]
    for other_value in grid:
        for location_value in grid:
            trial = start.copy()
            trial[other_idx] = float(other_value)
            trial[location_idx] = float(location_value)
            score = compute_metrics(y_true, predict(scores, trial))["macro_f1"]
            if score > best:
                best = score
                best_thresholds = trial
    return best_thresholds


def search_margin_and_cardinality(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray,
) -> tuple[float | None, int | None]:
    margins: list[float | None] = [None] + [round(value, 2) for value in np.arange(-0.25, 0.36, 0.05)]
    max_label_options: list[int | None] = [None, 1, 2, 3]
    best_margin = None
    best_max_labels = None
    best = compute_metrics(y_true, predict(scores, thresholds))["macro_f1"]
    for margin in margins:
        for max_labels in max_label_options:
            pred = predict(scores, thresholds, other_margin=margin, max_labels=max_labels)
            score = compute_metrics(y_true, pred)["macro_f1"]
            if score > best:
                best = score
                best_margin = margin
                best_max_labels = max_labels
    return best_margin, best_max_labels


def label_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    return pd.DataFrame(
        {
            "label": LABELS,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "pred_count": y_pred.sum(axis=0),
        }
    )


def evaluate_seed(result_dir: Path, model: str, seed: int) -> tuple[list[dict[str, object]], list[dict[str, object]], list[pd.DataFrame]]:
    seed_dir = result_dir / model / f"seed_{seed}"
    frames = {split: pd.read_csv(seed_dir / f"{split}_predictions.csv") for split in SPLITS}
    y_val = y_true_from_frame(frames["val"])
    val_scores = scores_from_frame(frames["val"])
    current_thresholds = load_current_thresholds(seed_dir)

    strategies: dict[str, dict[str, object]] = {
        "current": {"thresholds": current_thresholds, "other_margin": None, "max_labels": None},
        "target_other_location_macro": {
            "thresholds": search_target_thresholds(y_val, val_scores, current_thresholds),
            "other_margin": None,
            "max_labels": None,
        },
        "all_label_coordinate_macro": {
            "thresholds": coordinate_search(y_val, val_scores, current_thresholds),
            "other_margin": None,
            "max_labels": None,
        },
    }

    for name in ["target_other_location_macro", "all_label_coordinate_macro"]:
        thresholds = strategies[name]["thresholds"]
        margin, max_labels = search_margin_and_cardinality(y_val, val_scores, thresholds)  # type: ignore[arg-type]
        strategies[f"{name}_plus_rules"] = {
            "thresholds": thresholds,
            "other_margin": margin,
            "max_labels": max_labels,
        }

    val_scores_by_strategy = {}
    for name, config in strategies.items():
        pred = predict(
            val_scores,
            config["thresholds"],  # type: ignore[arg-type]
            other_margin=config["other_margin"],  # type: ignore[arg-type]
            max_labels=config["max_labels"],  # type: ignore[arg-type]
        )
        val_scores_by_strategy[name] = compute_metrics(y_val, pred)["macro_f1"]
    selected_name = max(val_scores_by_strategy, key=val_scores_by_strategy.get)

    rows: list[dict[str, object]] = []
    configs: list[dict[str, object]] = []
    label_frames: list[pd.DataFrame] = []
    for split, frame in frames.items():
        y_true = y_true_from_frame(frame)
        scores = scores_from_frame(frame)
        for strategy_name, config in strategies.items():
            pred = predict(
                scores,
                config["thresholds"],  # type: ignore[arg-type]
                other_margin=config["other_margin"],  # type: ignore[arg-type]
                max_labels=config["max_labels"],  # type: ignore[arg-type]
            )
            row: dict[str, object] = {
                "seed": seed,
                "split": split,
                "strategy": strategy_name,
                "selected_by_val_macro_f1": strategy_name == selected_name,
            }
            row.update(compute_metrics(y_true, pred))
            rows.append(row)

            per_label = label_metrics(y_true, pred)
            per_label["seed"] = seed
            per_label["split"] = split
            per_label["strategy"] = strategy_name
            label_frames.append(per_label)

    for strategy_name, config in strategies.items():
        configs.append(
            {
                "seed": seed,
                "strategy": strategy_name,
                "selected_by_val_macro_f1": strategy_name == selected_name,
                "val_macro_f1": val_scores_by_strategy[strategy_name],
                "thresholds": dict(zip(LABELS, np.asarray(config["thresholds"]).tolist())),  # type: ignore[arg-type]
                "other_margin": config["other_margin"],
                "max_labels": config["max_labels"],
            }
        )
    return rows, configs, label_frames


def aggregate(per_seed: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "macro_f1",
        "micro_f1",
        "samples_f1",
        "subset_accuracy",
        "hamming_loss",
        "pred_label_cardinality",
    ]
    return (
        per_seed.groupby(["split", "strategy"], as_index=False)
        .agg({col: "mean" for col in metric_cols})
        .sort_values(["split", "strategy"])
    )


def write_report(out_dir: Path, prefix: str, round_label: str, summary: pd.DataFrame, configs: list[dict[str, object]]) -> None:
    selected = summary[summary["strategy"].ne("current")].copy()
    current = summary[summary["strategy"].eq("current")].copy()
    merged = selected.merge(current, on="split", suffixes=("_strategy", "_current"))
    if "strategy_strategy" in merged.columns:
        merged = merged.rename(columns={"strategy_strategy": "strategy"})
    for metric in ["macro_f1", "micro_f1", "samples_f1", "subset_accuracy", "hamming_loss"]:
        merged[f"{metric}_delta_vs_current"] = merged[f"{metric}_strategy"] - merged[f"{metric}_current"]

    best_by_val = pd.DataFrame(configs)
    selected_counts = (
        best_by_val[best_by_val["selected_by_val_macro_f1"]]
        .groupby("strategy")
        .size()
        .reset_index(name="selected_seed_count")
        .sort_values("selected_seed_count", ascending=False)
    )

    def md_table(frame: pd.DataFrame) -> str:
        display = frame.copy()
        for col in display.columns:
            if pd.api.types.is_float_dtype(display[col]):
                display[col] = display[col].map(lambda value: f"{value:.4f}")
        lines = [
            "| " + " | ".join(display.columns) + " |",
            "| " + " | ".join(["---"] * len(display.columns)) + " |",
        ]
        for _, row in display.iterrows():
            lines.append("| " + " | ".join(str(row[col]) for col in display.columns) + " |")
        return "\n".join(lines)

    lines = [
        f"# {round_label} Decision Rule Calibration",
        "",
        "Thresholds and rules are selected on the validation split only. Test and natural audit are used only for evaluation.",
        "",
        "## Strategy Selection Counts",
        "",
        md_table(selected_counts),
        "",
        "## Mean Metrics by Split and Strategy",
        "",
        md_table(summary),
        "",
        "## Delta Versus Current Strategy",
        "",
        md_table(
            merged[
                [
                    "split",
                    "strategy",
                    "macro_f1_delta_vs_current",
                    "micro_f1_delta_vs_current",
                    "samples_f1_delta_vs_current",
                    "subset_accuracy_delta_vs_current",
                    "hamming_loss_delta_vs_current",
                ]
            ]
        ),
        "",
        "## Interpretation",
        "",
        "Adopt a calibrated strategy only if it improves validation macro-F1 and does not damage controlled test or natural audit macro-F1.",
    ]
    (out_dir / f"{prefix}_decision_rule_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    configs: list[dict[str, object]] = []
    label_frames: list[pd.DataFrame] = []
    for seed in SEEDS:
        seed_rows, seed_configs, seed_label_frames = evaluate_seed(args.result_dir, args.model, seed)
        rows.extend(seed_rows)
        configs.extend(seed_configs)
        label_frames.extend(seed_label_frames)

    per_seed = pd.DataFrame(rows)
    summary = aggregate(per_seed)
    labels = pd.concat(label_frames, ignore_index=True)

    prefix = args.file_prefix
    per_seed.to_csv(args.out_dir / f"{prefix}_decision_rule_per_seed.csv", index=False)
    summary.to_csv(args.out_dir / f"{prefix}_decision_rule_summary.csv", index=False)
    labels.to_csv(args.out_dir / f"{prefix}_decision_rule_by_label.csv", index=False)
    (args.out_dir / f"{prefix}_decision_rule_configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    write_report(args.out_dir, prefix, args.round_label, summary, configs)

    print(summary.to_string(index=False))
    print(f"Wrote decision-rule calibration to {args.out_dir}")


if __name__ == "__main__":
    main()
