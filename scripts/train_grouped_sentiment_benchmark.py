from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipelines.transformer_training import train_transformer_model


LABELS = ["neg", "neu", "pos"]
MODEL_NAMES = {
    "mbert": "google-bert/bert-base-multilingual-cased",
    "xlmr": "FacebookAI/xlm-roberta-base",
}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_split(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    required = {"text", "label", "final_lang", "normalized_text_hash"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame = frame.dropna(subset=["text", "label", "normalized_text_hash"]).copy()
    frame["text"] = frame["text"].astype(str)
    frame["label"] = frame["label"].astype(str).str.lower()
    if not frame["label"].isin(LABELS).all():
        raise ValueError(f"{path} contains unsupported labels.")
    if frame["normalized_text_hash"].duplicated().any():
        raise ValueError(f"{path} contains duplicate normalized text hashes.")
    return frame.reset_index(drop=True)


def validate_splits(splits: dict[str, pd.DataFrame]) -> None:
    hashes = {name: set(frame["normalized_text_hash"]) for name, frame in splits.items()}
    overlaps = {
        "train_validation": len(hashes["train"] & hashes["validation"]),
        "train_test": len(hashes["train"] & hashes["test"]),
        "validation_test": len(hashes["validation"] & hashes["test"]),
    }
    if any(overlaps.values()):
        raise ValueError(f"Cross-split normalized text leakage detected: {overlaps}")


def metrics_payload(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, object]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(
            y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def prediction_frame(frame: pd.DataFrame, predictions: np.ndarray) -> pd.DataFrame:
    output = frame.copy()
    output["true_label"] = output["label"]
    output["pred_label"] = predictions
    return output


def by_language_rows(predictions: pd.DataFrame, model: str, seed: int, split: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for language, subset in predictions.groupby("final_lang"):
        rows.append(
            {
                "model": model,
                "seed": seed,
                "split": split,
                "language": str(language),
                "support": int(len(subset)),
                "accuracy": float(accuracy_score(subset["true_label"], subset["pred_label"])),
                "macro_f1": float(
                    f1_score(subset["true_label"], subset["pred_label"], average="macro", zero_division=0)
                ),
            }
        )
    return rows


def tfidf_pipeline(model: str, seed: int) -> Pipeline:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=100_000,
        sublinear_tf=True,
    )
    classifier = (
        LinearSVC(class_weight="balanced", random_state=seed)
        if model == "tfidf_svm"
        else MultinomialNB()
    )
    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])


def run_tfidf(
    model: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
    seed: int,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    model_dir = output_dir / model
    model_dir.mkdir(parents=True, exist_ok=True)
    pipeline = tfidf_pipeline(model, seed)
    pipeline.fit(train["text"], train["label"])
    val_predictions = prediction_frame(validation, pipeline.predict(validation["text"]))
    test_predictions = prediction_frame(test, pipeline.predict(test["text"]))
    payload = {
        "model": model,
        "seed": seed,
        "validation": metrics_payload(val_predictions["true_label"], val_predictions["pred_label"].to_numpy()),
        "test": metrics_payload(test_predictions["true_label"], test_predictions["pred_label"].to_numpy()),
    }
    joblib.dump(pipeline, model_dir / "model.joblib")
    write_json(model_dir / "metrics.json", payload)
    val_predictions.to_csv(model_dir / "val_predictions.csv", index=False)
    test_predictions.to_csv(model_dir / "test_predictions.csv", index=False)
    return payload, val_predictions, test_predictions


def run_transformer(
    model: str,
    seed: int,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    model_dir = output_dir / model / f"seed_{seed}"
    artifacts = train_transformer_model(
        model_name=MODEL_NAMES[model],
        output_dir=model_dir,
        train_df=train,
        val_df=validation,
        test_df=test,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        max_length=args.max_length,
        seed=seed,
        early_stopping_patience=args.patience,
    )
    payload = {"model": model, "seed": seed, **artifacts.metrics}
    write_json(model_dir / "metrics.json", payload)
    artifacts.val_predictions.to_csv(model_dir / "val_predictions.csv", index=False)
    artifacts.test_predictions.to_csv(model_dir / "test_predictions.csv", index=False)
    for checkpoint in model_dir.glob("checkpoint-*"):
        shutil.rmtree(checkpoint)
    if seed not in args.keep_model_seeds:
        for weight_name in ("model.safetensors", "pytorch_model.bin"):
            weight_path = model_dir / weight_name
            if weight_path.exists():
                weight_path.unlink()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload, artifacts.val_predictions, artifacts.test_predictions


def summary_row(payload: dict[str, object]) -> dict[str, object]:
    if "validation" in payload:
        validation = payload["validation"]
        test = payload["test"]
    else:
        validation = {
            "accuracy": payload["validation_accuracy"],
            "macro_f1": payload["validation_macro_f1"],
            "weighted_f1": payload["validation_weighted_f1"],
            "classification_report": payload["validation_report"],
        }
        test = {
            "accuracy": payload["test_accuracy"],
            "macro_f1": payload["test_macro_f1"],
            "weighted_f1": payload["test_weighted_f1"],
            "classification_report": payload["test_report"],
        }
    return {
        "model": payload["model"],
        "seed": int(payload["seed"]),
        "validation_accuracy": float(validation["accuracy"]),
        "validation_macro_f1": float(validation["macro_f1"]),
        "test_accuracy": float(test["accuracy"]),
        "test_macro_f1": float(test["macro_f1"]),
        "test_weighted_f1": float(test["weighted_f1"]),
        "test_negative_f1": float(test["classification_report"]["neg"]["f1-score"]),
        "test_neutral_f1": float(test["classification_report"]["neu"]["f1-score"]),
        "test_positive_f1": float(test["classification_report"]["pos"]["f1-score"]),
    }


def ensemble_predictions(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(path, low_memory=False).sort_values("normalized_text_hash") for path in paths]
    reference = frames[0][["normalized_text_hash", "true_label"]].reset_index(drop=True)
    probability_columns = ["prob_neg", "prob_neu", "prob_pos"]
    for frame in frames:
        current = frame[["normalized_text_hash", "true_label"]].reset_index(drop=True)
        if not current.equals(reference):
            raise ValueError("Seed prediction files do not contain the same ordered test rows.")
        if not set(probability_columns).issubset(frame.columns):
            raise ValueError("Transformer prediction files are missing probability columns.")
    probabilities = np.mean(
        np.stack([frame[probability_columns].to_numpy() for frame in frames], axis=0), axis=0
    )
    output = reference.copy()
    output["pred_label"] = np.array(LABELS)[probabilities.argmax(axis=1)]
    return output


def paired_bootstrap(
    model_a: pd.DataFrame,
    model_b: pd.DataFrame,
    n_resamples: int,
    seed: int,
) -> dict[str, object]:
    if not model_a[["normalized_text_hash", "true_label"]].equals(
        model_b[["normalized_text_hash", "true_label"]]
    ):
        raise ValueError("Paired bootstrap inputs are not aligned.")
    true = model_a["true_label"].to_numpy()
    pred_a = model_a["pred_label"].to_numpy()
    pred_b = model_b["pred_label"].to_numpy()
    point_a = f1_score(true, pred_a, average="macro", zero_division=0)
    point_b = f1_score(true, pred_b, average="macro", zero_division=0)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        sample = rng.integers(0, len(true), size=len(true))
        deltas[index] = f1_score(true[sample], pred_b[sample], average="macro", zero_division=0) - f1_score(
            true[sample], pred_a[sample], average="macro", zero_division=0
        )
    return {
        "comparison": "model_b minus model_a",
        "model_a_macro_f1": float(point_a),
        "model_b_macro_f1": float(point_b),
        "point_delta": float(point_b - point_a),
        "bootstrap_mean_delta": float(deltas.mean()),
        "ci_low": float(np.quantile(deltas, 0.025)),
        "ci_high": float(np.quantile(deltas, 0.975)),
        "fraction_positive": float((deltas > 0).mean()),
        "n_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrain the leakage-safe grouped sentiment benchmark.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["tfidf_svm", "tfidf_nb", "mbert", "xlmr"],
        default=["tfidf_svm", "tfidf_nb", "mbert", "xlmr"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 77, 123, 3407])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation", type=int, default=2)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument(
        "--keep-model-seeds",
        nargs="+",
        type=int,
        default=[42],
        help="Keep final transformer weights only for these seeds; metrics and predictions are kept for every seed.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": load_split(args.data_dir / "train.csv"),
        "validation": load_split(args.data_dir / "val.csv"),
        "test": load_split(args.data_dir / "test.csv"),
    }
    validate_splits(splits)

    summary: list[dict[str, object]] = []
    language_rows: list[dict[str, object]] = []
    for model in args.models:
        seeds = [42] if model.startswith("tfidf") else args.seeds
        for seed in seeds:
            print(f"\n=== {model} seed {seed} ===", flush=True)
            if model.startswith("tfidf"):
                payload, val_predictions, test_predictions = run_tfidf(
                    model, splits["train"], splits["validation"], splits["test"], args.output_dir, seed
                )
            else:
                payload, val_predictions, test_predictions = run_transformer(
                    model,
                    seed,
                    splits["train"],
                    splits["validation"],
                    splits["test"],
                    args.output_dir,
                    args,
                )
            summary.append(summary_row(payload))
            language_rows.extend(by_language_rows(val_predictions, model, seed, "validation"))
            language_rows.extend(by_language_rows(test_predictions, model, seed, "test"))

    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(args.output_dir / "per_run_summary.csv", index=False)
    aggregate = (
        summary_frame.groupby("model")
        .agg(
            runs=("seed", "size"),
            test_macro_f1_mean=("test_macro_f1", "mean"),
            test_macro_f1_std=("test_macro_f1", "std"),
            test_accuracy_mean=("test_accuracy", "mean"),
            test_neutral_f1_mean=("test_neutral_f1", "mean"),
        )
        .reset_index()
    )
    aggregate.to_csv(args.output_dir / "aggregate_summary.csv", index=False)
    pd.DataFrame(language_rows).to_csv(args.output_dir / "by_language_metrics.csv", index=False)

    if {"mbert", "xlmr"}.issubset(args.models):
        mbert = ensemble_predictions(
            [args.output_dir / "mbert" / f"seed_{seed}" / "test_predictions.csv" for seed in args.seeds]
        )
        xlmr = ensemble_predictions(
            [args.output_dir / "xlmr" / f"seed_{seed}" / "test_predictions.csv" for seed in args.seeds]
        )
        bootstrap = paired_bootstrap(
            model_a=xlmr,
            model_b=mbert,
            n_resamples=args.bootstrap_resamples,
            seed=20260624,
        )
        write_json(args.output_dir / "paired_bootstrap_mbert_minus_xlmr.json", bootstrap)
        mbert.to_csv(args.output_dir / "mbert_5seed_ensemble_test_predictions.csv", index=False)
        xlmr.to_csv(args.output_dir / "xlmr_5seed_ensemble_test_predictions.csv", index=False)

    run_config = {
        "data_dir": str(args.data_dir.resolve()),
        "models": args.models,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "patience": args.patience,
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "bootstrap_resamples": args.bootstrap_resamples,
        "kept_model_seeds": args.keep_model_seeds,
        "split_rows": {name: len(frame) for name, frame in splits.items()},
    }
    write_json(args.output_dir / "run_config.json", run_config)
    print("\nAggregate summary")
    print(aggregate.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
