"""Train MY-TourXLM-R-ML with symbolic context-cue features.

This script is a P2 extension of the multi-label complaint-topic model.

Model chain:
    XLM-R
      -> MY-TourXLM-R
      -> MY-TourXLM-R-ML
      -> MY-TourXLM-R-ML-Cue

The Cue model keeps the multi-label sigmoid output head. It adds a small
symbolic cue vector to the transformer [CLS] representation before
classification. The cue vector is not a replacement for contextual embeddings;
it is an explicit, interpretable feature layer for ambiguity-sensitive terms.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from train_complaint_multilabel_transformer import (
    DATA_DIR,
    LABELS,
    ML_COLUMNS,
    RESULTS_ROOT,
    ROOT,
    aggregate,
    apply_threshold,
    compute_metrics,
    compute_pos_weight,
    get_threshold,
    load_data,
    resolve_device,
    set_seed,
    sigmoid_np,
    write_predictions,
)


MODEL_SPECS = {
    "xlmr_ml": {
        "name": "xlmr_ml",
        "backbone": "xlm-roberta-base",
        "use_cues": False,
    },
    "my_tourxlm_r_ml": {
        "name": "my_tourxlm_r_ml",
        "backbone": str(ROOT / "models" / "my_tourxlm_r"),
        "use_cues": False,
    },
    "my_tourxlm_r_ml_cue": {
        "name": "my_tourxlm_r_ml_cue",
        "backbone": str(ROOT / "models" / "my_tourxlm_r"),
        "use_cues": True,
    },
}


CUE_LEXICON: dict[str, list[str]] = {
    "food": [
        "food",
        "dish",
        "meal",
        "taste",
        "tasteless",
        "bland",
        "cold food",
        "menu",
        "drink",
        "portion",
        "makanan",
        "tak sedap",
        "tidak sedap",
        "rasa",
        "菜",
        "食物",
        "味道",
        "难吃",
        "不好吃",
        "冷掉",
    ],
    "service": [
        "staff",
        "waiter",
        "waitress",
        "service",
        "rude",
        "ignored",
        "slow service",
        "queue",
        "waiting",
        "communication",
        "attitude",
        "staf",
        "pelayan",
        "layanan",
        "kurang sopan",
        "服务",
        "服务员",
        "态度",
        "排队",
        "等很久",
        "没人理",
    ],
    "facility_condition": [
        "room",
        "air conditioner",
        "air conditioning",
        "ac",
        "lift",
        "elevator",
        "toilet",
        "broken",
        "old",
        "smell",
        "renovation",
        "facility",
        "kemudahan",
        "bilik",
        "rosak",
        "lif",
        "房间",
        "设施",
        "空调",
        "电梯",
        "坏了",
        "陈旧",
        "异味",
    ],
    "cleanliness": [
        "dirty",
        "clean",
        "unclean",
        "stain",
        "dust",
        "pest",
        "cockroach",
        "mold",
        "hygiene",
        "sticky",
        "kotor",
        "bersih",
        "lipas",
        "habuk",
        "脏",
        "不干净",
        "卫生",
        "灰尘",
        "蟑螂",
        "发霉",
    ],
    "value": [
        "price",
        "expensive",
        "overpriced",
        "worth",
        "value",
        "money",
        "bill",
        "fee",
        "charge",
        "hidden fee",
        "mahal",
        "harga",
        "berbaloi",
        "bayaran",
        "贵",
        "价格",
        "不值",
        "收费",
        "性价比",
        "账单",
    ],
    "location_access": [
        "location",
        "parking",
        "transport",
        "traffic",
        "hard to find",
        "far",
        "entrance",
        "access",
        "noisy outside",
        "parkir",
        "parking",
        "jauh",
        "sukar dicari",
        "lokasi",
        "位置",
        "停车",
        "交通",
        "太远",
        "难找",
        "入口",
    ],
    "other": [
        "booking",
        "reservation",
        "ticket",
        "refund",
        "photo",
        "dress code",
        "covid",
        "policy",
        "app",
        "system",
        "tempahan",
        "tiket",
        "bayaran balik",
        "订票",
        "订房",
        "退款",
        "照片",
        "规定",
        "系统",
    ],
}

CUE_NAMES = [f"cue_count_{label}" for label in LABELS] + [f"cue_has_{label}" for label in LABELS]
CUE_DIM = len(CUE_NAMES)


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def extract_cue_features(text: str) -> np.ndarray:
    text_norm = normalise_text(text)
    counts = []
    flags = []
    for label in LABELS:
        count = 0
        for phrase in CUE_LEXICON[label]:
            phrase_norm = normalise_text(phrase)
            if not phrase_norm:
                continue
            count += text_norm.count(phrase_norm)
        counts.append(min(count, 5) / 5.0)
        flags.append(1.0 if count > 0 else 0.0)
    return np.asarray(counts + flags, dtype=np.float32)


class MultiLabelCueDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, max_len: int):
        self.df = df.reset_index(drop=True)
        self.encodings = tokenizer(
            self.df["text"].fillna("").astype(str).tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(self.df[ML_COLUMNS].astype(float).to_numpy(), dtype=torch.float32)
        cue_matrix = np.vstack([extract_cue_features(text) for text in self.df["text"].tolist()])
        self.cue_features = torch.tensor(cue_matrix, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        item["cue_features"] = self.cue_features[idx]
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
        pooled = outputs.pooler_output if getattr(outputs, "pooler_output", None) is not None else outputs.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled))


class CueEnhancedMultiLabelTransformerClassifier(nn.Module):
    def __init__(self, backbone_name: str, dropout: float, cue_hidden: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.cue_net = nn.Sequential(
            nn.Linear(CUE_DIM, cue_hidden),
            nn.LayerNorm(cue_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden + cue_hidden, len(LABELS))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cue_features: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output if getattr(outputs, "pooler_output", None) is not None else outputs.last_hidden_state[:, 0]
        cue_repr = self.cue_net(cue_features)
        fused = torch.cat([self.dropout(pooled), cue_repr], dim=1)
        return self.classifier(fused)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["my_tourxlm_r_ml_cue"], choices=sorted(MODEL_SPECS.keys()))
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
    parser.add_argument("--cue-hidden", type=int, default=64)
    parser.add_argument("--threshold-mode", choices=["global", "per_label", "fixed"], default="per_label")
    parser.add_argument("--fixed-threshold", type=float, default=0.50)
    parser.add_argument("--selection-metric", choices=["macro_f1", "micro_f1", "samples_f1"], default="macro_f1")
    parser.add_argument("--no-pos-weight", action="store_true")
    parser.add_argument("--allow-cpu-train", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_cues: bool,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits = []
    all_labels = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].cpu().numpy()
        if use_cues:
            cue_features = batch["cue_features"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask, cue_features=cue_features)
        else:
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(labels)
    return np.vstack(all_logits), np.vstack(all_labels)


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
    use_cues = bool(spec["use_cues"])
    out_dir = run_dir / spec["name"] / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(spec["backbone"])
    train_ds = MultiLabelCueDataset(data["train"], tokenizer, args.max_len)
    val_ds = MultiLabelCueDataset(data["val"], tokenizer, args.max_len)
    test_ds = MultiLabelCueDataset(data["test"], tokenizer, args.max_len)
    audit_ds = MultiLabelCueDataset(data["natural_audit"], tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    audit_loader = DataLoader(audit_ds, batch_size=args.batch_size, shuffle=False)

    if use_cues:
        model = CueEnhancedMultiLabelTransformerClassifier(spec["backbone"], args.dropout, args.cue_hidden).to(device)
    else:
        model = MultiLabelTransformerClassifier(spec["backbone"], args.dropout).to(device)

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
            cue_features = batch["cue_features"].to(device)

            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                if use_cues:
                    logits = model(input_ids=input_ids, attention_mask=attention_mask, cue_features=cue_features)
                else:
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

        val_logits, y_val = predict_logits(model, val_loader, device, use_cues)
        val_scores = sigmoid_np(val_logits)
        threshold, _threshold_info = get_threshold(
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
        "model_variant": "cue_enhanced" if use_cues else "plain_multilabel",
        "cue_features": CUE_NAMES if use_cues else [],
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
            "cue_hidden": args.cue_hidden if use_cues else None,
            "threshold_mode": args.threshold_mode,
            "selection_metric": args.selection_metric,
            "pos_weight": None if pos_weight is None else [float(x) for x in pos_weight.detach().cpu().numpy()],
        },
        "best_epoch": best_epoch,
        "history": history,
    }

    val_logits, y_val = predict_logits(model, val_loader, device, use_cues)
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
        logits, y_true = predict_logits(model, loader, device, use_cues)
        scores = sigmoid_np(logits)
        preds = apply_threshold(scores, threshold)
        final_metrics[split] = compute_metrics(y_true, preds)
        write_predictions(out_dir / f"{split}_predictions.csv", df, scores, preds)

    torch.save(model.state_dict(), out_dir / "model_state.pt")
    tokenizer.save_pretrained(out_dir / "tokenizer")
    (out_dir / "metrics.json").write_text(json.dumps(final_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return final_metrics


def main() -> int:
    args = parse_args()
    data = load_data(args.data_dir)
    device = resolve_device(args.device)

    print("Data sizes:", {k: len(v) for k, v in data.items()})
    print("Labels:", LABELS)
    print("Cue feature dim:", CUE_DIM)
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
        print(f"Model {model_key}: {backbone} | use_cues={MODEL_SPECS[model_key]['use_cues']}")

    if args.dry_run:
        sample_text = "The food was cold, the staff were cold to us, and the room was cold because the air conditioner was broken."
        print("Sample cue vector:")
        print(dict(zip(CUE_NAMES, extract_cue_features(sample_text).tolist())))
        return 0

    if device.type == "cpu" and not args.allow_cpu_train:
        raise RuntimeError("CPU training disabled. Use --device cuda on Colab/A100.")

    if args.out_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = RESULTS_ROOT / f"multilabel_cue_transformer_{timestamp}"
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
    (run_dir / "cue_lexicon.json").write_text(
        json.dumps({"labels": LABELS, "cue_names": CUE_NAMES, "cue_lexicon": CUE_LEXICON}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote run directory: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
