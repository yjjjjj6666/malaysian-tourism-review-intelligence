"""Train formal multi-label complaint-topic Transformer models.

This is the P2 extension of the frozen single-label complaint task.

Models:
- xlmr_ml: vanilla xlm-roberta-base + sigmoid multi-label head
- my_tourxlm_r_ml: MY-TourXLM-R encoder + sigmoid multi-label head
- my_tourxlm_r_ml_labelcorr: MY-TourXLM-R encoder + label-correlation multi-label head

The script reads data created by:
    python scripts/build_complaint_multilabel_round4.py

It does not overwrite any frozen single-label thesis results.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "complaint_multilabel_round4"
RESULTS_ROOT = ROOT / "results" / "complaint_multilabel_transformer"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
ML_COLUMNS = [f"ml_{label}" for label in LABELS]

MODEL_SPECS = {
    "xlmr_ml": {
        "name": "xlmr_ml",
        "backbone": "xlm-roberta-base",
        "head_type": "plain",
    },
    "my_tourxlm_r_ml": {
        "name": "my_tourxlm_r_ml",
        "backbone": str(ROOT / "models" / "my_tourxlm_r"),
        "head_type": "plain",
    },
    "my_tourxlm_r_ml_labelcorr": {
        "name": "my_tourxlm_r_ml_labelcorr",
        "backbone": str(ROOT / "models" / "my_tourxlm_r"),
        "head_type": "labelcorr",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["my_tourxlm_r_ml"],
        choices=sorted(MODEL_SPECS.keys()),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--label-dim", type=int, default=128)
    parser.add_argument("--label-corr-scale", type=float, default=0.20)
    parser.add_argument(
        "--threshold-mode",
        choices=["global", "per_label", "fixed"],
        default="global",
        help="Tune one global threshold, tune per-label thresholds, or use --fixed-threshold.",
    )
    parser.add_argument("--fixed-threshold", type=float, default=0.50)
    parser.add_argument(
        "--selection-metric",
        choices=["macro_f1", "micro_f1", "samples_f1"],
        default="macro_f1",
        help="Validation metric used for early stopping.",
    )
    parser.add_argument(
        "--no-pos-weight",
        action="store_true",
        help="Disable BCEWithLogits pos_weight. Default uses pos_weight from train labels.",
    )
    parser.add_argument(
        "--allow-cpu-train",
        action="store_true",
        help="Allow full training on CPU. By default, non-dry CPU training exits to avoid accidental slow runs.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_split(data_dir: Path, split: str) -> pd.DataFrame:
    path = data_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/build_complaint_multilabel_round4.py first.")
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str)
    for col in ML_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing expected multi-label column: {col}")
    return df.reset_index(drop=True)


def load_data(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "train": load_split(data_dir, "train"),
        "val": load_split(data_dir, "val"),
        "test": load_split(data_dir, "test"),
        "natural_audit": load_split(data_dir, "natural_audit"),
    }


class MultiLabelComplaintDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, max_len: int):
        self.df = df.reset_index(drop=True)
        self.encodings = tokenizer(
            self.df["text"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(self.df[ML_COLUMNS].astype(float).to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class MultiLabelTransformerClassifier(nn.Module):
    def __init__(self, backbone_name: str, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, len(LABELS))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled))


class LabelCorrelationTransformerClassifier(nn.Module):
    """Small multi-label head that lets labels share information.

    The encoder is unchanged. The head learns label embeddings and a lightweight
    label-to-label interaction matrix, which is useful for complaints such as
    food + service or cleanliness + facility_condition.
    """

    def __init__(self, backbone_name: str, dropout: float, label_dim: int, corr_scale: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.base_classifier = nn.Linear(hidden, len(LABELS))
        self.label_projection = nn.Linear(hidden, label_dim)
        self.label_embeddings = nn.Parameter(torch.empty(len(LABELS), label_dim))
        self.label_classifier = nn.Linear(label_dim, 1)
        self.label_correlation = nn.Parameter(torch.zeros(len(LABELS), len(LABELS)))
        self.corr_scale = float(corr_scale)
        nn.init.xavier_uniform_(self.label_embeddings)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)

        base_logits = self.base_classifier(pooled)
        shared_state = self.label_projection(pooled).unsqueeze(1)
        label_state = torch.tanh(shared_state + self.label_embeddings.unsqueeze(0))
        label_logits = self.label_classifier(label_state).squeeze(-1)

        eye = torch.eye(len(LABELS), device=base_logits.device, dtype=base_logits.dtype)
        off_diagonal_correlation = self.label_correlation * (1.0 - eye)
        correlation_logits = torch.sigmoid(base_logits).matmul(off_diagonal_correlation)
        return label_logits + (0.5 * base_logits) + (self.corr_scale * correlation_logits)


def build_model(spec: dict[str, str], args: argparse.Namespace) -> nn.Module:
    if spec.get("head_type") == "labelcorr":
        return LabelCorrelationTransformerClassifier(
            spec["backbone"],
            args.dropout,
            label_dim=args.label_dim,
            corr_scale=args.label_corr_scale,
        )
    return MultiLabelTransformerClassifier(spec["backbone"], args.dropout)


def compute_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    positives = y_train.sum(axis=0)
    negatives = y_train.shape[0] - positives
    weights = []
    for pos, neg in zip(positives, negatives):
        if pos <= 0:
            weights.append(1.0)
        else:
            weights.append(float(neg / pos))
    return torch.tensor(weights, dtype=torch.float32)


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-logits))


def ensure_at_least_one_label(scores: np.ndarray, preds: np.ndarray) -> np.ndarray:
    fixed = preds.copy()
    empty = fixed.sum(axis=1) == 0
    if empty.any():
        best = np.argmax(scores[empty], axis=1)
        fixed[np.where(empty)[0], best] = 1
    return fixed


def apply_threshold(scores: np.ndarray, threshold: float | np.ndarray) -> np.ndarray:
    preds = (scores >= threshold).astype(int)
    return ensure_at_least_one_label(scores, preds)


def tune_global_threshold(y_true: np.ndarray, scores: np.ndarray, metric: str) -> tuple[float, list[dict[str, float]]]:
    best_threshold = 0.50
    best_score = -1.0
    records = []
    for threshold in np.arange(0.15, 0.86, 0.05):
        preds = apply_threshold(scores, float(threshold))
        metrics = compute_metrics(y_true, preds)
        score = float(metrics[metric])
        records.append(
            {
                "threshold": float(round(threshold, 2)),
                "macro_f1": float(metrics["macro_f1"]),
                "micro_f1": float(metrics["micro_f1"]),
                "samples_f1": float(metrics["samples_f1"]),
                "label_cardinality": float(preds.sum(axis=1).mean()),
            }
        )
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold, records


def tune_per_label_thresholds(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, list[dict[str, float]]]:
    thresholds = np.full(len(LABELS), 0.50, dtype=float)
    records = []
    for idx, label in enumerate(LABELS):
        best_threshold = 0.50
        best_f1 = -1.0
        for threshold in np.arange(0.15, 0.86, 0.05):
            pred_col = (scores[:, idx] >= threshold).astype(int)
            f1 = f1_score(y_true[:, idx], pred_col, zero_division=0)
            if f1 > best_f1:
                best_f1 = float(f1)
                best_threshold = float(threshold)
        thresholds[idx] = best_threshold
        records.append({"label": label, "threshold": best_threshold, "val_f1": best_f1})
    return thresholds, records


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    metrics: dict[str, object] = {
        "n": int(len(y_true)),
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "true_label_cardinality": float(y_true.sum(axis=1).mean()),
        "pred_label_cardinality": float(y_pred.sum(axis=1).mean()),
        "label_cardinality_mae": float(np.abs(y_true.sum(axis=1) - y_pred.sum(axis=1)).mean()),
    }
    per_label = {}
    for idx, label in enumerate(LABELS):
        per_label[label] = {
            "support": int(y_true[:, idx].sum()),
            "predicted": int(y_pred[:, idx].sum()),
            "precision": float(precision_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
            "recall": float(recall_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
            "f1": float(f1_score(y_true[:, idx], y_pred[:, idx], zero_division=0)),
        }
    metrics["per_label"] = per_label
    return metrics


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits = []
    all_labels = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].cpu().numpy()
        logits = model(input_ids=input_ids, attention_mask=attention_mask).detach().cpu().numpy()
        all_logits.append(logits)
        all_labels.append(labels)
    return np.vstack(all_logits), np.vstack(all_labels)


def label_list(row: np.ndarray) -> str:
    return ";".join(label for label, value in zip(LABELS, row) if int(value) == 1)


def write_predictions(path: Path, df: pd.DataFrame, scores: np.ndarray, preds: np.ndarray) -> None:
    out = df.copy()
    y_true = df[ML_COLUMNS].astype(int).to_numpy()
    out["true_label_set"] = [label_list(row) for row in y_true]
    out["pred_label_set"] = [label_list(row) for row in preds]
    out["exact_match"] = (y_true == preds).all(axis=1)
    for idx, label in enumerate(LABELS):
        out[f"score_{label}"] = scores[:, idx]
        out[f"pred_{label}"] = preds[:, idx]
    keep = [
        col
        for col in [
            "row_num",
            "public_id",
            "source_record_id",
            "source_origin",
            "text",
            "is_complaint",
            "primary_label",
            "secondary_topic_optional",
            "multi_label_set",
            "true_label_set",
            "pred_label_set",
            "exact_match",
            "lang_group_final",
            "domain",
            "split_role",
        ]
        if col in out.columns
    ]
    keep += [col for col in ML_COLUMNS if col in out.columns]
    keep += [f"score_{label}" for label in LABELS] + [f"pred_{label}" for label in LABELS]
    out[keep].to_csv(path, index=False, encoding="utf-8-sig")


def get_threshold(
    mode: str,
    fixed_threshold: float,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    selection_metric: str,
) -> tuple[float | np.ndarray, object]:
    if mode == "fixed":
        return fixed_threshold, {"mode": "fixed", "threshold": fixed_threshold}
    if mode == "per_label":
        thresholds, records = tune_per_label_thresholds(y_val, val_scores)
        return thresholds, {"mode": "per_label", "records": records}
    threshold, records = tune_global_threshold(y_val, val_scores, selection_metric)
    return threshold, {"mode": "global", "threshold": threshold, "records": records}


def train_one(
    model_key: str,
    seed: int,
    data: dict[str, pd.DataFrame],
    args: argparse.Namespace,
    run_dir: Path,
    device: torch.device,
) -> dict[str, object]:
    set_seed(seed)
    spec = MODEL_SPECS[model_key]
    out_dir = run_dir / spec["name"] / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(spec["backbone"])
    train_ds = MultiLabelComplaintDataset(data["train"], tokenizer, args.max_len)
    val_ds = MultiLabelComplaintDataset(data["val"], tokenizer, args.max_len)
    test_ds = MultiLabelComplaintDataset(data["test"], tokenizer, args.max_len)
    audit_ds = MultiLabelComplaintDataset(data["natural_audit"], tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    audit_loader = DataLoader(audit_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(spec, args).to(device)
    y_train = data["train"][ML_COLUMNS].astype(int).to_numpy()
    pos_weight = None if args.no_pos_weight else compute_pos_weight(y_train).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, (len(train_loader) * args.epochs) // args.grad_accum)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_score = -1.0
    best_state = None
    best_epoch = 0
    patience_left = args.patience
    history = []

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        step_count = 0

        for step, batch in enumerate(tqdm(train_loader, desc=f"{spec['name']} seed={seed} epoch={epoch}", leave=False), 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits, labels) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * args.grad_accum
            step_count += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_logits, y_val = predict_logits(model, val_loader, device)
        val_scores = sigmoid_np(val_logits)
        threshold, threshold_info = get_threshold(
            args.threshold_mode,
            args.fixed_threshold,
            y_val,
            val_scores,
            args.selection_metric,
        )
        val_preds = apply_threshold(val_scores, threshold)
        val_metrics = compute_metrics(y_val, val_preds)
        score = float(val_metrics[args.selection_metric])

        epoch_record = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, step_count),
            "val_selection_metric": args.selection_metric,
            "val_selection_score": score,
            "val_macro_f1": val_metrics["macro_f1"],
            "val_micro_f1": val_metrics["micro_f1"],
            "val_samples_f1": val_metrics["samples_f1"],
            "seconds": time.time() - start,
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record, ensure_ascii=False))

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    final_metrics: dict[str, object] = {
        "model": spec["name"],
        "seed": seed,
        "backbone": spec["backbone"],
        "task": "multi-label complaint topic identification",
        "labels": LABELS,
        "config": {
            "max_len": args.max_len,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "epochs": args.epochs,
            "patience": args.patience,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "dropout": args.dropout,
            "head_type": spec.get("head_type", "plain"),
            "label_dim": args.label_dim,
            "label_corr_scale": args.label_corr_scale,
            "threshold_mode": args.threshold_mode,
            "selection_metric": args.selection_metric,
            "pos_weight": None if pos_weight is None else [float(x) for x in pos_weight.detach().cpu().numpy()],
        },
        "best_epoch": best_epoch,
        "history": history,
    }

    # Tune final threshold on validation using the selected checkpoint, then apply to all splits.
    val_logits, y_val = predict_logits(model, val_loader, device)
    val_scores = sigmoid_np(val_logits)
    threshold, threshold_info = get_threshold(
        args.threshold_mode,
        args.fixed_threshold,
        y_val,
        val_scores,
        args.selection_metric,
    )
    final_metrics["threshold"] = threshold.tolist() if isinstance(threshold, np.ndarray) else float(threshold)
    final_metrics["threshold_info"] = threshold_info

    for split, df, loader in [
        ("val", data["val"], val_loader),
        ("test", data["test"], test_loader),
        ("natural_audit", data["natural_audit"], audit_loader),
    ]:
        logits, y_true = predict_logits(model, loader, device)
        scores = sigmoid_np(logits)
        preds = apply_threshold(scores, threshold)
        final_metrics[split] = compute_metrics(y_true, preds)
        write_predictions(out_dir / f"{split}_predictions.csv", df, scores, preds)

    torch.save(model.state_dict(), out_dir / "model_state.pt")
    tokenizer.save_pretrained(out_dir / "tokenizer")
    (out_dir / "metrics.json").write_text(json.dumps(final_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return final_metrics


def aggregate(run_dir: Path, records: list[dict[str, object]]) -> None:
    rows = []
    for rec in records:
        rows.append(
            {
                "model": rec["model"],
                "seed": rec["seed"],
                "best_epoch": rec["best_epoch"],
                "val_macro_f1": rec["val"]["macro_f1"],
                "test_macro_f1": rec["test"]["macro_f1"],
                "test_micro_f1": rec["test"]["micro_f1"],
                "test_samples_f1": rec["test"]["samples_f1"],
                "test_subset_accuracy": rec["test"]["subset_accuracy"],
                "test_hamming_loss": rec["test"]["hamming_loss"],
                "audit_macro_f1": rec["natural_audit"]["macro_f1"],
                "audit_micro_f1": rec["natural_audit"]["micro_f1"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "per_seed_summary.csv", index=False)
    agg = {}
    for model_name, group in df.groupby("model"):
        agg[model_name] = {}
        for col in df.columns:
            if col in {"model", "seed"}:
                continue
            if pd.api.types.is_numeric_dtype(group[col]):
                agg[model_name][f"{col}_mean"] = float(group[col].mean())
                agg[model_name][f"{col}_std"] = float(group[col].std(ddof=0))
    (run_dir / "aggregate_summary.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    data = load_data(args.data_dir)
    device = resolve_device(args.device)

    print("Data sizes:", {k: len(v) for k, v in data.items()})
    print("Label columns:", ML_COLUMNS)
    print("Device:", device)

    for split, df in data.items():
        print(
            split,
            "secondary_rate=",
            round(float((df["label_count"] > 1).mean()), 4) if "label_count" in df.columns else "n/a",
            "mean_cardinality=",
            round(float(df[ML_COLUMNS].sum(axis=1).mean()), 4),
        )

    for model_key in args.models:
        backbone = MODEL_SPECS[model_key]["backbone"]
        if Path(backbone).is_absolute() or "\\" in backbone or "/" in backbone:
            if not Path(backbone).exists():
                raise FileNotFoundError(f"Backbone path not found for {model_key}: {backbone}")
        print(f"Model {model_key}: {backbone}")

    if args.dry_run:
        return 0

    if device.type == "cpu" and not args.allow_cpu_train:
        raise RuntimeError(
            "CPU training is disabled by default because Transformer training will be slow. "
            "Use --device cuda on Colab/GPU, or pass --allow-cpu-train if you really want CPU training."
        )

    if args.out_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = RESULTS_ROOT / f"multilabel_transformer_{timestamp}"
    else:
        run_dir = args.out_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for model_key in args.models:
        for seed in args.seeds:
            print(f"\n=== Training {model_key} seed={seed} ===")
            metrics = train_one(model_key, seed, data, args, run_dir, device)
            records.append(metrics)

    aggregate(run_dir, records)
    print(f"Wrote run directory: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
