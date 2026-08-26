"""Audit final-v2 evaluation exposure to the historical continued-pretraining corpus.

This is a post-hoc sensitivity analysis. It removes exact or
punctuation-insensitive text matches to either the continued-pretraining train
corpus or its validation corpus, then recomputes the matched five-seed
XLM-R-ML versus MY-TourXLM-R-ML comparison. It reports both the original
validation-only thresholds and a stricter check that reselects thresholds using
only validation rows without a continued-pretraining text match. The selected
model epochs remain the historical checkpoints chosen on the full validation
split, so neither check is described as a fully exposure-free retraining.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from paired_bootstrap_multilabel_ci import (
    DEFAULT_SEEDS,
    LABELS,
    bootstrap_seed_metrics,
    load_arrays,
    point_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data/path_ab_native_malay_expanded_benchmark_20260807"
RESULT_ROOT = ROOT / "results/path_ab_native_malay_v2_20260807"
MODEL_ROOT = RESULT_ROOT / "v2_augmented_topic_5seed"
MODEL_A = MODEL_ROOT / "xlmr_ml"
MODEL_B = MODEL_ROOT / "my_tourxlm_r_ml"
OUTPUT = RESULT_ROOT / "tapt_exposure_sensitivity_20260808"
TAPT_TRAIN = ROOT / "data/tapt_corpus.txt"
TAPT_VALIDATION = ROOT / "data/tapt_corpus_val.txt"


def normalize_text(value: object, *, alnum_only: bool = False) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    if alnum_only:
        text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def text_digest(value: object, *, alnum_only: bool = False) -> str:
    normalized = normalize_text(value, alnum_only=alnum_only)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_corpus_hashes(path: Path) -> tuple[set[str], set[str]]:
    exact: set[str] = set()
    alnum: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            exact.add(text_digest(line))
            alnum.add(text_digest(line, alnum_only=True))
    return exact, alnum


def exposure_mask(
    frame: pd.DataFrame,
    corpus: tuple[set[str], set[str]],
) -> pd.Series:
    exact = frame["text"].map(text_digest).isin(corpus[0])
    alnum = frame["text"].map(lambda value: text_digest(value, alnum_only=True)).isin(
        corpus[1]
    )
    return exact | alnum


def evaluation_overlap_summary(
    path: Path,
    train_corpus: tuple[set[str], set[str]],
    validation_corpus: tuple[set[str], set[str]],
) -> tuple[dict[str, object], pd.DataFrame]:
    frame = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    in_train = exposure_mask(frame, train_corpus)
    in_validation = exposure_mask(frame, validation_corpus)
    union = in_train | in_validation
    summary = {
        "path": str(path.relative_to(ROOT)),
        "rows": int(len(frame)),
        "in_tapt_train": int(in_train.sum()),
        "in_tapt_validation": int(in_validation.sum()),
        "in_either_corpus": int(union.sum()),
        "percent_in_either_corpus": float(100.0 * union.mean()),
    }
    exposed = frame.loc[union].copy()
    exposed.insert(0, "evaluation_file", str(path.relative_to(ROOT)))
    exposed.insert(1, "in_tapt_train", in_train.loc[union].astype(int).to_numpy())
    exposed.insert(
        2,
        "in_tapt_validation",
        in_validation.loc[union].astype(int).to_numpy(),
    )
    return summary, exposed


def subset_arrays(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    return y_true[mask], y_pred[mask]


def apply_per_label_thresholds(
    scores: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    predictions = (scores >= thresholds).astype(int)
    empty_rows = predictions.sum(axis=1) == 0
    if empty_rows.any():
        best_labels = np.argmax(scores[empty_rows], axis=1)
        predictions[np.where(empty_rows)[0], best_labels] = 1
    return predictions


def tune_per_label_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    thresholds = np.full(len(LABELS), 0.50, dtype=float)
    for label_index in range(len(LABELS)):
        best_threshold = 0.50
        best_f1 = -1.0
        for threshold in np.arange(0.15, 0.86, 0.05):
            predicted = (scores[:, label_index] >= threshold).astype(int)
            truth = y_true[:, label_index]
            true_positive = int(((truth == 1) & (predicted == 1)).sum())
            false_positive = int(((truth == 0) & (predicted == 1)).sum())
            false_negative = int(((truth == 1) & (predicted == 0)).sum())
            denominator = 2 * true_positive + false_positive + false_negative
            f1 = 0.0 if denominator == 0 else 2 * true_positive / denominator
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(threshold)
        thresholds[label_index] = best_threshold
    return thresholds


def predictions_with_unmatched_validation_thresholds(
    model_root: Path,
    combined_corpus: tuple[set[str], set[str]],
) -> tuple[
    dict[int, tuple[np.ndarray, np.ndarray]],
    dict[int, list[float]],
    int,
]:
    predictions: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    threshold_records: dict[int, list[float]] = {}
    unmatched_validation_rows: int | None = None
    score_columns = [f"score_{label}" for label in LABELS]

    for seed in DEFAULT_SEEDS:
        y_validation, _, validation_frame = load_arrays(model_root, seed, "val")
        y_test, _, test_frame = load_arrays(model_root, seed, "test")
        validation_unmatched = ~exposure_mask(
            validation_frame, combined_corpus
        ).to_numpy(dtype=bool)
        current_count = int(validation_unmatched.sum())
        if unmatched_validation_rows is None:
            unmatched_validation_rows = current_count
        elif current_count != unmatched_validation_rows:
            raise ValueError("Validation exposure mask differs across seeds")

        validation_scores = validation_frame[score_columns].to_numpy(dtype=float)
        test_scores = test_frame[score_columns].to_numpy(dtype=float)
        thresholds = tune_per_label_thresholds(
            y_validation[validation_unmatched],
            validation_scores[validation_unmatched],
        )
        predictions[seed] = (
            y_test,
            apply_per_label_thresholds(test_scores, thresholds),
        )
        threshold_records[seed] = thresholds.tolist()

    if unmatched_validation_rows is None:
        raise ValueError("No validation predictions were loaded")
    return predictions, threshold_records, unmatched_validation_rows


def compare_subset(
    model_a: dict[int, tuple[np.ndarray, np.ndarray]],
    model_b: dict[int, tuple[np.ndarray, np.ndarray]],
    mask: np.ndarray,
    *,
    n_bootstrap: int,
    bootstrap_seed: int,
) -> dict[str, object]:
    if not mask.any():
        raise ValueError("The requested sensitivity subset is empty")
    first_seed = DEFAULT_SEEDS[0]
    y_true_first = model_a[first_seed][0][mask]
    supported_indices = np.where(y_true_first.sum(axis=0) > 0)[0]
    if len(supported_indices) == 0:
        raise ValueError("The requested sensitivity subset has no supported labels")

    rng = np.random.default_rng(bootstrap_seed)
    n_rows = int(mask.sum())
    sampled = rng.integers(0, n_rows, size=(n_bootstrap, n_rows), endpoint=False)
    counts = np.zeros((n_bootstrap, n_rows), dtype=np.int16)
    for index, rows in enumerate(sampled):
        counts[index] = np.bincount(rows, minlength=n_rows)

    metric_names = [
        "macro_f1",
        "supported_macro_f1",
        "micro_f1",
        "samples_f1",
        "subset_accuracy",
        "hamming_loss",
    ]
    point_values = {
        metric: {"model_a": [], "model_b": []} for metric in metric_names
    }
    bootstrap_deltas = {metric: [] for metric in metric_names}
    seed_rows: list[dict[str, float | int]] = []

    for seed in DEFAULT_SEEDS:
        y_true_a, y_pred_a = subset_arrays(*model_a[seed], mask)
        y_true_b, y_pred_b = subset_arrays(*model_b[seed], mask)
        if not np.array_equal(y_true_a, y_true_b):
            raise ValueError(f"Gold labels differ for seed {seed}")
        metrics_a = point_metrics(y_true_a, y_pred_a, supported_indices)
        metrics_b = point_metrics(y_true_b, y_pred_b, supported_indices)
        seed_rows.append(
            {
                "seed": seed,
                "model_a_macro_f1": metrics_a["macro_f1"],
                "model_b_macro_f1": metrics_b["macro_f1"],
                "delta_macro_f1": metrics_b["macro_f1"] - metrics_a["macro_f1"],
            }
        )
        for metric in metric_names:
            point_values[metric]["model_a"].append(metrics_a[metric])
            point_values[metric]["model_b"].append(metrics_b[metric])
        boot_a = bootstrap_seed_metrics(
            y_true_a, y_pred_a, counts, supported_indices
        )
        boot_b = bootstrap_seed_metrics(
            y_true_b, y_pred_b, counts, supported_indices
        )
        for metric in metric_names:
            bootstrap_deltas[metric].append(boot_b[metric] - boot_a[metric])

    point_summary: dict[str, dict[str, float]] = {}
    for metric, values in point_values.items():
        mean_a = float(np.mean(values["model_a"]))
        mean_b = float(np.mean(values["model_b"]))
        point_summary[metric] = {
            "model_a": mean_a,
            "model_b": mean_b,
            "delta_model_b_minus_model_a": mean_b - mean_a,
        }

    bootstrap_summary: dict[str, dict[str, float]] = {}
    for metric, arrays in bootstrap_deltas.items():
        deltas = np.mean(np.stack(arrays, axis=0), axis=0)
        bootstrap_summary[metric] = {
            "mean_delta": float(np.mean(deltas)),
            "ci_low": float(np.quantile(deltas, 0.025)),
            "ci_high": float(np.quantile(deltas, 0.975)),
            "frac_positive": float(np.mean(deltas > 0)),
        }

    return {
        "n_rows": n_rows,
        "supported_labels": [LABELS[index] for index in supported_indices],
        "point_estimates": point_summary,
        "bootstrap": bootstrap_summary,
        "seed_level_macro_f1": seed_rows,
        "seed_wins_macro_f1": {
            "wins": int(sum(row["delta_macro_f1"] > 0 for row in seed_rows)),
            "losses": int(sum(row["delta_macro_f1"] < 0 for row in seed_rows)),
            "ties": int(sum(row["delta_macro_f1"] == 0 for row in seed_rows)),
        },
    }


def main() -> int:
    required = [TAPT_TRAIN, TAPT_VALIDATION, MODEL_A, MODEL_B]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required artifacts:\n" + "\n".join(missing))

    train_corpus = load_corpus_hashes(TAPT_TRAIN)
    validation_corpus = load_corpus_hashes(TAPT_VALIDATION)
    combined_corpus = (
        train_corpus[0] | validation_corpus[0],
        train_corpus[1] | validation_corpus[1],
    )

    evaluation_files = {
        "topic_validation": DATA_ROOT / "topic_model/val.csv",
        "topic_test": DATA_ROOT / "topic_model/test.csv",
        "gate_validation": DATA_ROOT / "gate_model/val.csv",
        "gate_test": DATA_ROOT / "gate_model/test.csv",
        "path_b": DATA_ROOT / "topic_model/path_b_full_for_end_to_end.csv",
        "native_malay_topic": DATA_ROOT / "topic_model/native_malay_heldout.csv",
        "native_malay_gate": DATA_ROOT / "gate_model/native_malay_heldout.csv",
    }
    overlap_summary: dict[str, object] = {
        "tapt_train_unique_exact": len(train_corpus[0]),
        "tapt_validation_unique_exact": len(validation_corpus[0]),
        "tapt_union_unique_exact": len(combined_corpus[0]),
        "evaluation_sets": {},
    }
    exposed_frames: list[pd.DataFrame] = []
    for name, path in evaluation_files.items():
        summary, exposed = evaluation_overlap_summary(
            path, train_corpus, validation_corpus
        )
        overlap_summary["evaluation_sets"][name] = summary
        if not exposed.empty:
            exposed_frames.append(exposed)

    canonical_frame: pd.DataFrame | None = None
    model_a: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    model_b: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for seed in DEFAULT_SEEDS:
        y_true_a, y_pred_a, frame_a = load_arrays(MODEL_A, seed, "test")
        y_true_b, y_pred_b, frame_b = load_arrays(MODEL_B, seed, "test")
        identity_columns = ["source_record_id", "text", "true_label_set"]
        if not frame_a[identity_columns].equals(frame_b[identity_columns]):
            raise ValueError(f"Prediction row identity differs between models at seed {seed}")
        if canonical_frame is None:
            canonical_frame = frame_a.copy()
        elif not canonical_frame[identity_columns].equals(frame_a[identity_columns]):
            raise ValueError(f"Prediction row identity differs across seeds at seed {seed}")
        if not np.array_equal(y_true_a, y_true_b):
            raise ValueError(f"Gold arrays differ between models at seed {seed}")
        model_a[seed] = (y_true_a, y_pred_a)
        model_b[seed] = (y_true_b, y_pred_b)

    if canonical_frame is None:
        raise ValueError("No prediction rows were loaded")
    exposed_mask = exposure_mask(canonical_frame, combined_corpus).to_numpy(dtype=bool)
    clean_mask = ~exposed_mask
    if int(exposed_mask.sum()) != 62 or int(clean_mask.sum()) != 413:
        raise ValueError(
            f"Unexpected final-v2 topic test exposure: exposed={exposed_mask.sum()}, "
            f"clean={clean_mask.sum()}"
        )

    model_a_rethresholded, model_a_thresholds, unmatched_validation_rows_a = (
        predictions_with_unmatched_validation_thresholds(MODEL_A, combined_corpus)
    )
    model_b_rethresholded, model_b_thresholds, unmatched_validation_rows_b = (
        predictions_with_unmatched_validation_thresholds(MODEL_B, combined_corpus)
    )
    if unmatched_validation_rows_a != 420 or unmatched_validation_rows_b != 420:
        raise ValueError(
            "Unexpected unmatched validation row count: "
            f"model_a={unmatched_validation_rows_a}, "
            f"model_b={unmatched_validation_rows_b}"
        )

    sensitivity = {
        "comparison": "MY-TourXLM-R-ML v2 minus XLM-R-ML on unchanged exported predictions",
        "threshold_rule": "Original validation-only per-label thresholds; no held-out retuning.",
        "exposure_definition": "Exact or punctuation-insensitive normalized-text match to either the historical continued-pretraining train corpus or validation corpus.",
        "remaining_validity_boundary": "The selected checkpoints and early stopping came from the full historical validation split. The unmatched-validation threshold check does not replace full retraining with a rebuilt continued-pretraining corpus.",
        "n_bootstrap": 10_000,
        "bootstrap_seed": 20260808,
        "full_test": compare_subset(
            model_a,
            model_b,
            np.ones(len(canonical_frame), dtype=bool),
            n_bootstrap=10_000,
            bootstrap_seed=20260808,
        ),
        "unmatched_test_original_thresholds": compare_subset(
            model_a,
            model_b,
            clean_mask,
            n_bootstrap=10_000,
            bootstrap_seed=20260808,
        ),
        "unmatched_test_unmatched_validation_thresholds": compare_subset(
            model_a_rethresholded,
            model_b_rethresholded,
            clean_mask,
            n_bootstrap=10_000,
            bootstrap_seed=20260808,
        ),
        "unmatched_validation_thresholds": {
            "rows": unmatched_validation_rows_a,
            "model_a_by_seed": model_a_thresholds,
            "model_b_by_seed": model_b_thresholds,
        },
        "exposed_only_test": compare_subset(
            model_a,
            model_b,
            exposed_mask,
            n_bootstrap=10_000,
            bootstrap_seed=20260808,
        ),
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "tapt_eval_overlap_summary.json").write_text(
        json.dumps(overlap_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    exposed_output = pd.concat(exposed_frames, ignore_index=True, sort=False)
    exposed_output.to_csv(
        OUTPUT / "tapt_exposed_evaluation_rows.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (OUTPUT / "clean_test_sensitivity.json").write_text(
        json.dumps(sensitivity, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUTPUT / "tapt_exposure_sensitivity.json").write_text(
        json.dumps(sensitivity, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        sensitivity["unmatched_test_unmatched_validation_thresholds"][
            "seed_level_macro_f1"
        ]
    ).to_csv(
        OUTPUT / "clean_test_seed_metrics.csv", index=False, encoding="utf-8-sig"
    )

    full = sensitivity["full_test"]
    clean = sensitivity["unmatched_test_original_thresholds"]
    stricter = sensitivity["unmatched_test_unmatched_validation_thresholds"]
    exposed = sensitivity["exposed_only_test"]
    full_macro = full["point_estimates"]["macro_f1"]
    clean_macro = clean["point_estimates"]["macro_f1"]
    stricter_macro = stricter["point_estimates"]["macro_f1"]
    exposed_macro = exposed["point_estimates"]["macro_f1"]
    clean_ci = clean["bootstrap"]["macro_f1"]
    stricter_ci = stricter["bootstrap"]["macro_f1"]
    report = f"""# Continued-Pretraining Exposure Sensitivity Audit

## Exposure audit

- Final v2 topic controlled test: 62/475 rows (13.05%) match the historical continued-pretraining train or validation corpus; 413 rows have no matching text.
- Final v2 topic validation: 56/476 rows (11.76%) match.
- Final v2 gate controlled test: 72/536 rows (13.43%) match.
- Path B and native Malay held-out sets: zero matching exposure.
- This is unlabelled MLM exposure, not label leakage. It is nevertheless asymmetric because only MY-TourXLM-R uses the continued-pretrained encoder.

## Five-seed sensitivity result

| Subset | Rows | XLM-R-ML macro-F1 | MY-TourXLM-R-ML macro-F1 | Delta | 95% paired bootstrap CI | Seed wins |
|---|---:|---:|---:|---:|---:|---:|
| Full controlled test | {full['n_rows']} | {full_macro['model_a']:.4f} | {full_macro['model_b']:.4f} | {full_macro['delta_model_b_minus_model_a']:+.4f} | [{full['bootstrap']['macro_f1']['ci_low']:.4f}, {full['bootstrap']['macro_f1']['ci_high']:.4f}] | {full['seed_wins_macro_f1']['wins']}/5 |
| Unmatched test rows; original thresholds | {clean['n_rows']} | {clean_macro['model_a']:.4f} | {clean_macro['model_b']:.4f} | {clean_macro['delta_model_b_minus_model_a']:+.4f} | [{clean_ci['ci_low']:.4f}, {clean_ci['ci_high']:.4f}] | {clean['seed_wins_macro_f1']['wins']}/5 |
| Unmatched test rows; thresholds reselected on 420 unmatched validation rows | {stricter['n_rows']} | {stricter_macro['model_a']:.4f} | {stricter_macro['model_b']:.4f} | {stricter_macro['delta_model_b_minus_model_a']:+.4f} | [{stricter_ci['ci_low']:.4f}, {stricter_ci['ci_high']:.4f}] | {stricter['seed_wins_macro_f1']['wins']}/5 |
| Exposed-only diagnostic subset | {exposed['n_rows']} | {exposed_macro['model_a']:.4f} | {exposed_macro['model_b']:.4f} | {exposed_macro['delta_model_b_minus_model_a']:+.4f} | [{exposed['bootstrap']['macro_f1']['ci_low']:.4f}, {exposed['bootstrap']['macro_f1']['ci_high']:.4f}] | {exposed['seed_wins_macro_f1']['wins']}/5 |

Both unmatched-row results are post-hoc sensitivity checks, not new benchmarks. The first uses the original validation-only thresholds. The second reselects thresholds without the 56 matched validation rows and still never uses test labels for tuning. The saved checkpoints and early-stopping decisions remain those selected on the full original validation split. A fully exposure-free causal replication would require rebuilding the continued-pretraining corpus after all evaluation sets are frozen and then repeating continued pretraining and five-seed fine-tuning.

The archived main-result interval [0.0074, 0.0322] used the original 1,000-resample protocol with bootstrap seed 20260509. The full-test diagnostic row above uses this sensitivity audit's 10,000-resample protocol with bootstrap seed 20260808, which gives [0.0078, 0.0322]. The small Monte Carlo difference does not change the inference.
"""
    (OUTPUT / "TAPT_EXPOSURE_SENSITIVITY_AUDIT.md").write_text(
        report, encoding="utf-8"
    )
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
