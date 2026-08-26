from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, hamming_loss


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
RESULT_DIR = Path("results/round6_targeted_eval_outputs/round6_targeted_eval_5seed_len256_ep12_per_label")
OUT_DIR = Path("results/round6_decision_rule_calibration")


def parse_label_set(value: object) -> set[str]:
    if value is None or pd.isna(value):
        return set()
    return {part.strip() for part in str(value).split(";") if part.strip() in LABELS}


def y_true_from_frame(df: pd.DataFrame) -> np.ndarray:
    return np.asarray([[1 if label in parse_label_set(value) else 0 for label in LABELS] for value in df["true_label_set"]], dtype=int)


def scores_from_frame(df: pd.DataFrame) -> np.ndarray:
    return df[[f"score_{label}" for label in LABELS]].to_numpy(dtype=float)


def predict_with_thresholds(scores: np.ndarray, thresholds: np.ndarray, other_margin: float | None = None) -> np.ndarray:
    pred = (scores >= thresholds.reshape(1, -1)).astype(int)
    other_idx = LABELS.index("other")
    if other_margin is not None:
        specific = [idx for idx, label in enumerate(LABELS) if label != "other"]
        for row_idx in range(pred.shape[0]):
            if pred[row_idx, other_idx] and pred[row_idx, specific].any():
                max_specific = float(scores[row_idx, specific].max())
                if float(scores[row_idx, other_idx]) <= max_specific + other_margin:
                    pred[row_idx, other_idx] = 0
    empty = pred.sum(axis=1) == 0
    if empty.any():
        pred[empty, scores[empty].argmax(axis=1)] = 1
    return pred


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "subset_accuracy": float((y_true == y_pred).all(axis=1).mean()),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "pred_label_cardinality": float(y_pred.sum(axis=1).mean()),
    }


def score_for_selection(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    # Use a balanced objective instead of only macro-F1, because the P2 demo needs fewer false multi-label sets.
    m = metrics(y_true, y_pred)
    return (m["macro_f1"] * 0.55) + (m["samples_f1"] * 0.25) + (m["subset_accuracy"] * 0.20)


def coordinate_search_thresholds(y_true: np.ndarray, scores: np.ndarray, start: np.ndarray) -> np.ndarray:
    grid = np.round(np.arange(0.20, 0.91, 0.05), 2)
    thresholds = start.copy()
    best_pred = predict_with_thresholds(scores, thresholds)
    best_score = score_for_selection(y_true, best_pred)
    for _ in range(4):
        improved = False
        for label_idx in range(len(LABELS)):
            local_best_value = thresholds[label_idx]
            local_best_score = best_score
            for value in grid:
                trial = thresholds.copy()
                trial[label_idx] = float(value)
                pred = predict_with_thresholds(scores, trial)
                score = score_for_selection(y_true, pred)
                if score > local_best_score:
                    local_best_score = score
                    local_best_value = float(value)
            if local_best_score > best_score:
                thresholds[label_idx] = local_best_value
                best_score = local_best_score
                improved = True
        if not improved:
            break
    return thresholds


def optimize_other_margin(y_true: np.ndarray, scores: np.ndarray, thresholds: np.ndarray) -> float | None:
    candidates = [None] + [round(value, 2) for value in np.arange(-0.20, 0.41, 0.05)]
    best_margin = None
    best_score = score_for_selection(y_true, predict_with_thresholds(scores, thresholds))
    for margin in candidates:
        pred = predict_with_thresholds(scores, thresholds, other_margin=margin)
        score = score_for_selection(y_true, pred)
        if score > best_score:
            best_score = score
            best_margin = margin
    return best_margin


def load_current_thresholds(seed_dir: Path) -> np.ndarray:
    payload = json.loads((seed_dir / "metrics.json").read_text(encoding="utf-8"))
    values = payload.get("threshold", [0.5] * len(LABELS))
    return np.asarray(values, dtype=float)


def evaluate_seed(seed: int) -> tuple[list[dict], dict]:
    seed_dir = RESULT_DIR / "my_tourxlm_r_ml" / f"seed_{seed}"
    val = pd.read_csv(seed_dir / "val_predictions.csv")
    test = pd.read_csv(seed_dir / "test_predictions.csv")
    audit = pd.read_csv(seed_dir / "natural_audit_predictions.csv")

    y_val = y_true_from_frame(val)
    val_scores = scores_from_frame(val)
    current_thresholds = load_current_thresholds(seed_dir)
    tuned_thresholds = coordinate_search_thresholds(y_val, val_scores, current_thresholds)
    other_margin = optimize_other_margin(y_val, val_scores, tuned_thresholds)

    rows = []
    for split, frame in [("val", val), ("test", test), ("natural_audit", audit)]:
        y_true = y_true_from_frame(frame)
        scores = scores_from_frame(frame)
        current_pred = predict_with_thresholds(scores, current_thresholds)
        tuned_pred = predict_with_thresholds(scores, tuned_thresholds, other_margin=other_margin)
        for mode, pred in [("current", current_pred), ("tuned", tuned_pred)]:
            row = {"seed": seed, "split": split, "mode": mode}
            row.update(metrics(y_true, pred))
            rows.append(row)

    config = {
        "seed": seed,
        "current_thresholds": dict(zip(LABELS, current_thresholds.tolist())),
        "tuned_thresholds": dict(zip(LABELS, tuned_thresholds.tolist())),
        "other_margin": other_margin,
    }
    return rows, config


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    configs = []
    for seed in SEEDS:
        seed_rows, seed_config = evaluate_seed(seed)
        rows.extend(seed_rows)
        configs.append(seed_config)

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT_DIR / "round6_decision_rule_per_seed.csv", index=False)
    summary = (
        per_seed.groupby(["split", "mode"], as_index=False)
        .agg(
            macro_f1=("macro_f1", "mean"),
            micro_f1=("micro_f1", "mean"),
            samples_f1=("samples_f1", "mean"),
            subset_accuracy=("subset_accuracy", "mean"),
            hamming_loss=("hamming_loss", "mean"),
            pred_label_cardinality=("pred_label_cardinality", "mean"),
        )
        .sort_values(["split", "mode"])
    )
    summary.to_csv(OUT_DIR / "round6_decision_rule_summary.csv", index=False)
    (OUT_DIR / "round6_decision_rule_configs.json").write_text(
        json.dumps(configs, indent=2),
        encoding="utf-8",
    )

    print(summary.to_string(index=False))
    print(f"Wrote decision-rule calibration to {OUT_DIR}")


if __name__ == "__main__":
    main()
