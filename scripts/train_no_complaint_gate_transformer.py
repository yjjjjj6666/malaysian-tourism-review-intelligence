"""Train a binary no-complaint gate for the Round 11 P2 pipeline.

The gate predicts whether a review should be routed into the complaint topic
model. Label convention: is_complaint=1 means complaint, 0 means no complaint.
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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "no_complaint_gate_round11"
RESULTS_ROOT = ROOT / "results" / "round11_no_complaint_gate"

MODEL_SPECS = {
    "xlmr_gate": {"name": "xlmr_gate", "backbone": "xlm-roberta-base"},
    "my_tourxlm_r_gate": {"name": "my_tourxlm_r_gate", "backbone": str(ROOT / "models" / "my_tourxlm_r")},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["my_tourxlm_r_gate"], choices=sorted(MODEL_SPECS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--fixed-threshold", type=float, default=None)
    parser.add_argument("--allow-cpu-train", action="store_true")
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
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str)
    df["is_complaint"] = pd.to_numeric(df["is_complaint"], errors="coerce").fillna(0).astype(int)
    return df.reset_index(drop=True)


def load_data(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {split: load_split(data_dir, split) for split in ["train", "val", "test", "natural_audit"]}


class GateDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, max_len: int):
        self.df = df.reset_index(drop=True)
        self.encodings = tokenizer(
            self.df["text"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(self.df["is_complaint"].astype(float).to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class GateClassifier(nn.Module):
    def __init__(self, backbone: str, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            pooled = outputs.pooler_output
        else:
            pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled)).squeeze(-1)


def predict_scores(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all = []
    labels_all = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            logits_all.append(logits.detach().cpu().numpy())
            labels_all.append(batch["labels"].detach().cpu().numpy())
    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all).astype(int)
    scores = 1.0 / (1.0 + np.exp(-logits))
    return scores, labels


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int]:
    preds = (scores >= threshold).astype(int)
    out: dict[str, float | int] = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "support_positive": int(y_true.sum()),
        "support_negative": int((1 - y_true).sum()),
        "false_positive": int(((preds == 1) & (y_true == 0)).sum()),
        "false_negative": int(((preds == 0) & (y_true == 1)).sum()),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
    except ValueError:
        out["roc_auc"] = float("nan")
    return out


def tune_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, list[dict[str, float]]]:
    records = []
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.round(np.arange(0.10, 0.91, 0.025), 3):
        metrics = compute_metrics(y_true, scores, float(threshold))
        records.append({"threshold": float(threshold), "f1": float(metrics["f1"])})
        if float(metrics["f1"]) > best_f1:
            best_f1 = float(metrics["f1"])
            best_threshold = float(threshold)
    return best_threshold, records


def write_predictions(path: Path, df: pd.DataFrame, scores: np.ndarray, threshold: float) -> None:
    out = df.copy()
    out["complaint_probability"] = scores
    out["pred_is_complaint"] = (scores >= threshold).astype(int)
    out.to_csv(path, index=False, encoding="utf-8-sig")


def train_one(model_key: str, seed: int, data: dict[str, pd.DataFrame], args: argparse.Namespace, run_dir: Path, device: torch.device) -> dict[str, object]:
    set_seed(seed)
    spec = MODEL_SPECS[model_key]
    out_dir = run_dir / spec["name"] / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(spec["backbone"])
    datasets = {split: GateDataset(df, tokenizer, args.max_len) for split, df in data.items()}
    loaders = {
        split: DataLoader(ds, batch_size=args.batch_size, shuffle=(split == "train"))
        for split, ds in datasets.items()
    }

    model = GateClassifier(spec["backbone"], args.dropout).to(device)
    y_train = data["train"]["is_complaint"].to_numpy()
    positives = max(1, int(y_train.sum()))
    negatives = max(1, int((1 - y_train).sum()))
    pos_weight = torch.tensor([negatives / positives], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, (len(loaders["train"]) * args.epochs) // args.grad_accum)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * args.warmup_ratio), total_steps)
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
        steps = 0
        for step, batch in enumerate(tqdm(loaders["train"], desc=f"{spec['name']} seed={seed} epoch={epoch}", leave=False), 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(logits, labels) / args.grad_accum
            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * args.grad_accum
            steps += 1
            if step % args.grad_accum == 0 or step == len(loaders["train"]):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_scores, y_val = predict_scores(model, loaders["val"], device)
        threshold, _ = tune_threshold(y_val, val_scores) if args.fixed_threshold is None else (args.fixed_threshold, [])
        val_metrics = compute_metrics(y_val, val_scores, threshold)
        score = float(val_metrics["f1"])
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, steps),
            "val_f1": val_metrics["f1"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "threshold": threshold,
            "seconds": time.time() - start,
        }
        print(json.dumps(record, ensure_ascii=False))
        history.append(record)
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_scores, y_val = predict_scores(model, loaders["val"], device)
    threshold, threshold_records = tune_threshold(y_val, val_scores) if args.fixed_threshold is None else (args.fixed_threshold, [])

    serializable_config = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            serializable_config[key] = str(value)
        else:
            serializable_config[key] = value

    metrics: dict[str, object] = {
        "model": spec["name"],
        "seed": seed,
        "task": "binary no_complaint gate",
        "positive_label": "is_complaint",
        "backbone": spec["backbone"],
        "best_epoch": best_epoch,
        "threshold": threshold,
        "threshold_records": threshold_records,
        "history": history,
        "config": serializable_config,
    }
    for split in ["val", "test", "natural_audit"]:
        scores, y_true = predict_scores(model, loaders[split], device)
        metrics[split] = compute_metrics(y_true, scores, threshold)
        write_predictions(out_dir / f"{split}_predictions.csv", data[split], scores, threshold)

    torch.save(model.state_dict(), out_dir / "model_state.pt")
    tokenizer.save_pretrained(out_dir / "tokenizer")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def aggregate(run_dir: Path, records: list[dict[str, object]]) -> None:
    rows = []
    for rec in records:
        rows.append(
            {
                "model": rec["model"],
                "seed": rec["seed"],
                "best_epoch": rec["best_epoch"],
                "threshold": rec["threshold"],
                "val_f1": rec["val"]["f1"],
                "test_f1": rec["test"]["f1"],
                "test_precision": rec["test"]["precision"],
                "test_recall": rec["test"]["recall"],
                "test_accuracy": rec["test"]["accuracy"],
                "test_false_positive": rec["test"]["false_positive"],
                "test_false_negative": rec["test"]["false_negative"],
                "audit_f1": rec["natural_audit"]["f1"],
                "audit_recall": rec["natural_audit"]["recall"],
                "audit_false_negative": rec["natural_audit"]["false_negative"],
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
    print("Data sizes:", {split: len(df) for split, df in data.items()})
    print("Class counts:", {split: df["is_complaint"].value_counts().sort_index().to_dict() for split, df in data.items()})
    print("Device:", device)

    for model_key in args.models:
        backbone = MODEL_SPECS[model_key]["backbone"]
        if Path(backbone).is_absolute() or "\\" in backbone or "/" in backbone:
            if not Path(backbone).exists():
                raise FileNotFoundError(f"Backbone path not found for {model_key}: {backbone}")
        print(f"Model {model_key}: {backbone}")

    if args.dry_run:
        return 0
    if device.type == "cpu" and not args.allow_cpu_train:
        raise RuntimeError("CPU training is disabled by default. Use --device cuda or --allow-cpu-train.")

    run_dir = args.out_dir or RESULTS_ROOT / f"gate_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for model_key in args.models:
        for seed in args.seeds:
            print(f"\n=== Training {model_key} seed={seed} ===")
            records.append(train_one(model_key, seed, data, args, run_dir, device))
    aggregate(run_dir, records)
    print(f"Wrote run directory: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
