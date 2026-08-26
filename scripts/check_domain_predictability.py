"""P0.5 sanity check: can XLM-R predict review domain from text alone?

This diagnostic decides whether DAG-XLM-R v2 should include an auxiliary
domain-prediction loss. It is not a main thesis experiment, so it runs a
single seed for one epoch.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = ROOT / "data" / "complaint_gold_round4" / "complaint_gold_neg_only_train.csv"
DEFAULT_TEST = ROOT / "data" / "complaint_gold_round4" / "complaint_gold_neg_only_test.csv"
DEFAULT_OUT = ROOT / "results" / "sanity" / "domain_predictability.json"

DOMAIN_LABELS = ["restaurant", "hotel", "attraction"]
DOMAIN2ID = {label: idx for idx, label in enumerate(DOMAIN_LABELS)}
ID2DOMAIN = {idx: label for label, idx in DOMAIN2ID.items()}


def normalize_domain(value: str) -> str:
    """Mirror train_complaint_topic_round4_domain_gated.normalize_domain."""
    v = (value or "").strip().lower()
    if v in {*DOMAIN_LABELS, "other_domain"}:
        return v
    if v.startswith("rest"):
        return "restaurant"
    if v.startswith("hot"):
        return "hotel"
    if v.startswith("attr") or v.startswith("sight") or v.startswith("poi"):
        return "attraction"
    return "other_domain"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a 1-epoch XLM-R domain classifier for P0.5 sanity checking."
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--backbone", default="xlm-roberta-base")
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only load and summarize splits; do not download/train XLM-R.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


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


def load_domain_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "text" not in df.columns or "domain" not in df.columns:
        raise ValueError(f"{path} must contain 'text' and 'domain' columns.")

    out = pd.DataFrame(
        {
            "text": df["text"].fillna("").astype(str),
            "domain_norm": df["domain"].fillna("").astype(str).map(normalize_domain),
        }
    )
    out = out[out["text"].str.strip().ne("")]
    out = out[out["domain_norm"].isin(DOMAIN_LABELS)].copy()
    out["label_id"] = out["domain_norm"].map(DOMAIN2ID)
    return out.reset_index(drop=True)


class DomainDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int):
        self.encodings = tokenizer(
            df["text"].tolist(),
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(df["label_id"].to_numpy(), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


class XLMRDomainClassifier(nn.Module):
    def __init__(self, backbone: str, num_labels: int):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(backbone)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden, num_labels)

    def forward(self, **batch: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for batch in loader:
        labels = batch.pop("labels")
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(**batch)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(logits.argmax(dim=-1).detach().cpu().numpy().tolist())
    return np.asarray(y_true), np.asarray(y_pred)


def split_counts(df: pd.DataFrame) -> dict[str, int]:
    return {label: int(df["domain_norm"].eq(label).sum()) for label in DOMAIN_LABELS}


def write_dry_run(args: argparse.Namespace, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    out_path = resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dry_run": True,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "labels": DOMAIN_LABELS,
        "train_domain_counts": split_counts(train_df),
        "test_domain_counts": split_counts(test_df),
        "decision": "not_run",
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main() -> int:
    args = parse_args()
    train_path = resolve_path(args.train)
    test_path = resolve_path(args.test)
    out_path = resolve_path(args.out)

    train_df = load_domain_split(train_path)
    test_df = load_domain_split(test_path)
    if train_df.empty or test_df.empty:
        raise RuntimeError("Train/test split is empty after domain filtering.")

    if args.dry_run:
        write_dry_run(args, train_df, test_df)
        return 0

    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    device = resolve_device(args.device)
    print("device:", device)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    tokenizer = AutoTokenizer.from_pretrained(args.backbone)
    train_ds = DomainDataset(train_df, tokenizer, args.max_len)
    test_ds = DomainDataset(test_df, tokenizer, args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = XLMRDomainClassifier(args.backbone, len(DOMAIN_LABELS)).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    loss_fn = nn.CrossEntropyLoss()

    history: list[dict[str, float]] = []
    model.train()
    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        seen = 0
        for batch in tqdm(train_loader, desc=f"domain sanity epoch {epoch}"):
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = model(**batch)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            batch_size = labels.size(0)
            running_loss += float(loss.detach().cpu()) * batch_size
            seen += batch_size
        history.append({"epoch": epoch, "train_loss": running_loss / max(seen, 1)})

    y_true, y_pred = predict(model, test_loader, device)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(len(DOMAIN_LABELS))), average="macro"))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(DOMAIN_LABELS)))).astype(int).tolist()
    decision = "skip_l_domain" if acc >= 0.95 else "keep_l_domain_lambda_0.3"

    payload = {
        "dry_run": False,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "train_path": str(train_path.relative_to(ROOT) if train_path.is_relative_to(ROOT) else train_path),
        "test_path": str(test_path.relative_to(ROOT) if test_path.is_relative_to(ROOT) else test_path),
        "backbone": args.backbone,
        "seed": args.seed,
        "epochs": args.epochs,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "labels": DOMAIN_LABELS,
        "train_domain_counts": split_counts(train_df),
        "test_domain_counts": split_counts(test_df),
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
        "confusion_matrix": cm,
        "confusion_matrix_format": "rows=true labels, columns=predicted labels",
        "decision_rule": "accuracy >= 0.95 -> skip L_domain; otherwise keep L_domain with lambda=0.3",
        "decision": decision,
        "history": history,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
