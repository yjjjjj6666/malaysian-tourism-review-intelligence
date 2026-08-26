from __future__ import annotations

from dataclasses import dataclass
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)


LABEL_ORDER = ["neg", "neu", "pos"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_ORDER)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}


class TextClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, encodings: dict[str, list[int]], labels: list[int]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class WeightedTrainer(Trainer):
    def __init__(
        self,
        *args,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.label_smoothing = max(0.0, float(label_smoothing))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fct = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=self.label_smoothing)
        loss = loss_fct(logits, labels.to(logits.device).long())
        return (loss, outputs) if return_outputs else loss


@dataclass
class TransformerTrainArtifacts:
    model_dir: Path
    metrics: dict[str, object]
    val_predictions: pd.DataFrame
    test_predictions: pd.DataFrame


def _sanitize_split(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    output = output.dropna(subset=["text", "label"]).reset_index(drop=True)
    output["text"] = output["text"].astype(str).str.strip()
    output = output[output["text"].str.len() > 0].reset_index(drop=True)
    output["label"] = output["label"].astype(str).map(lambda value: value.strip().lower())
    output = output[output["label"].isin(LABEL_ORDER)].reset_index(drop=True)
    output["label_id"] = output["label"].map(LABEL_TO_ID).astype(int)
    return output


def _oversample_column_floor(
    df: pd.DataFrame,
    *,
    column: str,
    floor_ratio: float,
    seed: int,
) -> pd.DataFrame:
    if floor_ratio <= 0 or column not in df.columns:
        return df
    counts = df[column].astype(str).value_counts()
    if counts.empty:
        return df
    target_floor = int(np.ceil(counts.max() * floor_ratio))
    if target_floor <= 0:
        return df

    rng = np.random.default_rng(seed)
    pieces = [df]
    for value, count in counts.items():
        if count >= target_floor:
            continue
        subset = df[df[column].astype(str) == str(value)]
        needed = target_floor - count
        sampled_idx = rng.choice(subset.index.to_numpy(), size=needed, replace=True)
        pieces.append(subset.loc[sampled_idx].copy())
    return pd.concat(pieces, ignore_index=True)


def _oversample_neutral(df: pd.DataFrame, *, factor: float, seed: int) -> pd.DataFrame:
    if factor <= 1.0:
        return df
    subset = df[df["label"] == "neu"].copy()
    if subset.empty:
        return df
    target_total = int(np.ceil(len(subset) * factor))
    needed = target_total - len(subset)
    if needed <= 0:
        return df
    rng = np.random.default_rng(seed)
    sampled_idx = rng.choice(subset.index.to_numpy(), size=needed, replace=True)
    extra = subset.loc[sampled_idx].copy()
    return pd.concat([df, extra], ignore_index=True)


def _prepare_training_frame(
    train_df: pd.DataFrame,
    *,
    seed: int,
    neutral_oversample_factor: float,
    label_floor_ratio: float,
    language_floor_ratio: float,
) -> pd.DataFrame:
    output = _sanitize_split(train_df)
    output = _oversample_neutral(output, factor=neutral_oversample_factor, seed=seed)
    output = _oversample_column_floor(output, column="label", floor_ratio=label_floor_ratio, seed=seed + 11)
    output = _oversample_column_floor(output, column="final_lang", floor_ratio=language_floor_ratio, seed=seed + 29)
    return output.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _encode_dataset(df: pd.DataFrame, tokenizer, max_length: int) -> TextClassificationDataset:
    encodings = tokenizer(
        df["text"].tolist(),
        truncation=True,
        padding=False,
        max_length=max_length,
    )
    return TextClassificationDataset(encodings=encodings, labels=df["label_id"].tolist())


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, preds, average="weighted", zero_division=0),
    }


def _training_args(
    output_dir: Path,
    num_train_epochs: int,
    learning_rate: float,
    train_batch_size: int,
    eval_batch_size: int,
    gradient_accumulation_steps: int,
    logging_steps: int,
    seed: int,
) -> TrainingArguments:
    kwargs = {
        "output_dir": str(output_dir),
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": logging_steps,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": train_batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_train_epochs": num_train_epochs,
        "weight_decay": 0.01,
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "save_total_limit": 2,
        "fp16": torch.cuda.is_available(),
        "report_to": "none",
        "seed": seed,
        "eval_accumulation_steps": 4,
    }
    signature = inspect.signature(TrainingArguments)
    if "use_cpu" in signature.parameters:
        kwargs["use_cpu"] = not torch.cuda.is_available()
    elif "no_cuda" in signature.parameters:
        kwargs["no_cuda"] = not torch.cuda.is_available()
    return TrainingArguments(**kwargs)


def _prediction_frame(source_df: pd.DataFrame, prediction_output) -> pd.DataFrame:
    probs = torch.softmax(torch.tensor(prediction_output.predictions), dim=1).numpy()
    pred_ids = probs.argmax(axis=1)
    output = source_df.copy().reset_index(drop=True)
    output["true_label"] = output["label"].astype(str)
    output["pred_label"] = [ID_TO_LABEL[int(pred_id)] for pred_id in pred_ids]
    output["pred_id"] = pred_ids
    output["prob_neg"] = probs[:, 0]
    output["prob_neu"] = probs[:, 1]
    output["prob_pos"] = probs[:, 2]
    output["confidence"] = probs.max(axis=1)
    return output


def _metrics_payload(model_name: str, val_predictions: pd.DataFrame, test_predictions: pd.DataFrame) -> dict[str, object]:
    return {
        "model_name": model_name,
        "validation_accuracy": float(accuracy_score(val_predictions["true_label"], val_predictions["pred_label"])),
        "validation_macro_f1": float(f1_score(val_predictions["true_label"], val_predictions["pred_label"], average="macro", zero_division=0)),
        "validation_weighted_f1": float(f1_score(val_predictions["true_label"], val_predictions["pred_label"], average="weighted", zero_division=0)),
        "test_accuracy": float(accuracy_score(test_predictions["true_label"], test_predictions["pred_label"])),
        "test_macro_f1": float(f1_score(test_predictions["true_label"], test_predictions["pred_label"], average="macro", zero_division=0)),
        "test_weighted_f1": float(f1_score(test_predictions["true_label"], test_predictions["pred_label"], average="weighted", zero_division=0)),
        "validation_report": classification_report(val_predictions["true_label"], val_predictions["pred_label"], labels=LABEL_ORDER, output_dict=True, zero_division=0),
        "test_report": classification_report(test_predictions["true_label"], test_predictions["pred_label"], labels=LABEL_ORDER, output_dict=True, zero_division=0),
        "validation_confusion_matrix": confusion_matrix(val_predictions["true_label"], val_predictions["pred_label"], labels=LABEL_ORDER).tolist(),
        "test_confusion_matrix": confusion_matrix(test_predictions["true_label"], test_predictions["pred_label"], labels=LABEL_ORDER).tolist(),
    }


def train_transformer_model(
    model_name: str,
    output_dir: Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    num_train_epochs: int = 3,
    learning_rate: float = 2e-5,
    train_batch_size: int = 4,
    eval_batch_size: int = 8,
    gradient_accumulation_steps: int = 4,
    max_length: int = 128,
    logging_steps: int = 50,
    seed: int = 42,
    early_stopping_patience: int = 2,
    label_smoothing: float = 0.0,
    neutral_oversample_factor: float = 1.0,
    label_floor_ratio: float = 0.0,
    language_floor_ratio: float = 0.0,
) -> TransformerTrainArtifacts:
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_frame = _prepare_training_frame(
        train_df,
        seed=seed,
        neutral_oversample_factor=neutral_oversample_factor,
        label_floor_ratio=label_floor_ratio,
        language_floor_ratio=language_floor_ratio,
    )
    val_frame = _sanitize_split(val_df)
    test_frame = _sanitize_split(test_df)

    print("Prepared train rows:", len(train_frame))
    print("Prepared train label counts:")
    print(train_frame["label"].value_counts().to_string())
    if "final_lang" in train_frame.columns:
        print("Prepared train language counts:")
        print(train_frame["final_lang"].astype(str).value_counts().to_string())

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    train_dataset = _encode_dataset(train_frame, tokenizer, max_length=max_length)
    val_dataset = _encode_dataset(val_frame, tokenizer, max_length=max_length)
    test_dataset = _encode_dataset(test_frame, tokenizer, max_length=max_length)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1, 2]),
        y=train_frame["label_id"].to_numpy(),
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

    trainer = WeightedTrainer(
        model=model,
        args=_training_args(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            learning_rate=learning_rate,
            train_batch_size=train_batch_size,
            eval_batch_size=eval_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            logging_steps=logging_steps,
            seed=seed,
        ),
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=early_stopping_patience)],
        class_weights=class_weights_tensor,
        label_smoothing=label_smoothing,
    )

    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    val_output = trainer.predict(val_dataset)
    test_output = trainer.predict(test_dataset)
    val_predictions = _prediction_frame(val_frame, val_output)
    test_predictions = _prediction_frame(test_frame, test_output)
    metrics = _metrics_payload(model_name, val_predictions, test_predictions)

    return TransformerTrainArtifacts(
        model_dir=output_dir,
        metrics=metrics,
        val_predictions=val_predictions,
        test_predictions=test_predictions,
    )
