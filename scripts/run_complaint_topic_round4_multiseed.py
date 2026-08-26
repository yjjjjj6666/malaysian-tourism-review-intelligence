"""
Run Round-4 multi-seed neural experiments for complaint-topic classification.

This script is designed to answer the thesis question:
"Does the XLM-R + focal-loss variant beat the strong XLM-R baseline
consistently across random seeds?"

Default comparison:
1. xlmr_baseline
2. xlmr_focal

Optional:
- mbert_baseline can also be included with --models

Outputs:
- per-seed model folders with weights, metrics, and predictions
- per_seed_summary.csv
- aggregate_summary.csv
- aggregate_detailed.json
- paired_seed_comparison.json
- final_report.md
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "complaint_gold_round4"
RESULTS_ROOT = ROOT / "results" / "complaint_topic_training_round4"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}

LANG_BUCKETS = ["en", "zh", "ms_related"]
LANG2ID = {lang: idx for idx, lang in enumerate(LANG_BUCKETS)}

MODEL_SPECS = {
    "mbert_baseline": {
        "name": "mbert_baseline",
        "backbone": "bert-base-multilingual-cased",
        "loss_type": "weighted_ce",
    },
    "xlmr_baseline": {
        "name": "xlmr_baseline",
        "backbone": "xlm-roberta-base",
        "loss_type": "weighted_ce",
    },
    "xlmr_focal": {
        "name": "xlmr_focal",
        "backbone": "xlm-roberta-base",
        "loss_type": "focal",
    },
    "tapt_xlmr": {
        "name": "tapt_xlmr",
        "backbone": str(ROOT / "models" / "my_tourxlm_r"),
        "loss_type": "weighted_ce",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["xlmr_baseline", "xlmr_focal"],
        choices=sorted(MODEL_SPECS.keys()),
        help="Models to run. Default compares XLM-R baseline vs focal variant.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[13, 42, 77, 123, 3407],
        help="Random seeds for repeated runs.",
    )
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional explicit output directory. Default creates a timestamped run dir.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Preferred device. 'auto' uses CUDA when available.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate data/config and exit without training.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip a model/seed when all expected outputs already exist.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Force retraining even when expected outputs already exist.",
    )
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


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["verified_complaint_topic"].astype(str)
    df["lang_bucket"] = df["lang_group_final"].astype(str)
    df = df[df["label"].isin(LABELS)].copy()
    # Thesis evaluation is explicitly restricted to the three declared buckets.
    df = df[df["lang_bucket"].isin(LANG_BUCKETS)].reset_index(drop=True)
    df["label_id"] = df["label"].map(LABEL2ID)
    df["lang_id"] = df["lang_bucket"].map(LANG2ID)
    return df


def load_data() -> dict[str, pd.DataFrame]:
    data = {
        "train": load_split(DATA_DIR / "complaint_gold_neg_only_train.csv"),
        "val": load_split(DATA_DIR / "complaint_gold_neg_only_val.csv"),
        "test": load_split(DATA_DIR / "complaint_gold_neg_only_test.csv"),
        "natural_audit": load_split(DATA_DIR / "complaint_gold_natural_audit_neg_only.csv"),
    }
    return data


class ComplaintDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, max_len: int):
        self.df = df.reset_index(drop=True)
        self.encodings = tokenizer(
            self.df["text"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(self.df["label_id"].to_numpy(), dtype=torch.long)
        self.lang_ids = torch.tensor(self.df["lang_id"].to_numpy(), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        item["lang_ids"] = self.lang_ids[idx]
        return item


class FocalLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp_min(1e-8)
        ce = F.nll_loss(
            log_probs,
            targets,
            weight=self.class_weights,
            reduction="none",
        )
        return (((1.0 - pt) ** self.gamma) * ce).mean()


class ComplaintClassifier(nn.Module):
    def __init__(self, backbone_name: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.20)
        self.classifier = nn.Linear(hidden, len(LABELS))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        lang_ids: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        pooled = outputs.last_hidden_state[:, 0, :]
        pooled = self.dropout(pooled)
        return self.classifier(pooled)


def make_loader(
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    batch_size: int,
    max_len: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = ComplaintDataset(df, tokenizer, max_len=max_len)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator if shuffle else None,
    )


@torch.no_grad()
def predict(model: ComplaintClassifier, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds: list[int] = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        batch.pop("labels")
        lang_ids = batch.pop("lang_ids")
        logits = model(**batch, lang_ids=lang_ids)
        preds.extend(logits.argmax(dim=-1).detach().cpu().numpy().tolist())
    return np.asarray(preds)


def compute_eval_metrics(df: pd.DataFrame, pred_ids: np.ndarray, split_name: str) -> dict:
    y_true = df["label_id"].to_numpy()
    out = {
        "split": split_name,
        "n": int(len(df)),
        "accuracy": float(accuracy_score(y_true, pred_ids)),
        "macro_f1": float(
            f1_score(
                y_true,
                pred_ids,
                labels=list(range(len(LABELS))),
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                pred_ids,
                labels=list(range(len(LABELS))),
                average="weighted",
                zero_division=0,
            )
        ),
        "per_language": {},
        "per_class": {},
        "per_language_per_class_f1": {},
    }

    for lang in LANG_BUCKETS:
        mask = df["lang_bucket"].eq(lang).to_numpy()
        if mask.sum() == 0:
            out["per_language"][lang] = {"n": 0, "macro_f1": None}
            out["per_language_per_class_f1"][lang] = {label: None for label in LABELS}
            continue
        out["per_language"][lang] = {
            "n": int(mask.sum()),
            "macro_f1": float(
                f1_score(
                    y_true[mask],
                    pred_ids[mask],
                    labels=list(range(len(LABELS))),
                    average="macro",
                    zero_division=0,
                )
            ),
        }
        out["per_language_per_class_f1"][lang] = {}
        for label, class_id in LABEL2ID.items():
            out["per_language_per_class_f1"][lang][label] = float(
                f1_score(
                    y_true[mask],
                    pred_ids[mask],
                    labels=[class_id],
                    average="macro",
                    zero_division=0,
                )
            )

    for label, class_id in LABEL2ID.items():
        out["per_class"][label] = float(
            f1_score(
                y_true,
                pred_ids,
                labels=[class_id],
                average="macro",
                zero_division=0,
            )
        )
    return out


def write_predictions(
    out_path: Path,
    df: pd.DataFrame,
    pred_ids: np.ndarray,
) -> None:
    out = df.copy()
    out["pred_complaint_topic"] = [ID2LABEL[int(x)] for x in pred_ids]
    out["correct"] = out["pred_complaint_topic"].eq(out["label"])
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


def train_one_model(
    spec: dict,
    seed: int,
    data: dict[str, pd.DataFrame],
    cfg: dict,
    out_dir: Path,
    device: torch.device,
) -> dict:
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(spec["backbone"])
    train_loader = make_loader(
        data["train"],
        tokenizer,
        batch_size=cfg["batch_size"],
        max_len=cfg["max_len"],
        shuffle=True,
        seed=seed,
    )
    val_loader = make_loader(
        data["val"],
        tokenizer,
        batch_size=cfg["batch_size"],
        max_len=cfg["max_len"],
        shuffle=False,
        seed=seed,
    )
    test_loader = make_loader(
        data["test"],
        tokenizer,
        batch_size=cfg["batch_size"],
        max_len=cfg["max_len"],
        shuffle=False,
        seed=seed,
    )
    audit_loader = make_loader(
        data["natural_audit"],
        tokenizer,
        batch_size=cfg["batch_size"],
        max_len=cfg["max_len"],
        shuffle=False,
        seed=seed,
    )

    model = ComplaintClassifier(spec["backbone"]).to(device)
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(LABELS)),
        y=data["train"]["label_id"].to_numpy(),
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float, device=device)
    if spec["loss_type"] == "focal":
        loss_fn = FocalLoss(class_weights=class_weights_tensor, gamma=cfg["focal_gamma"])
    else:
        loss_fn = nn.CrossEntropyLoss(weight=class_weights_tensor)

    optimizer = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total_update_steps = math.ceil(len(train_loader) / cfg["grad_accum"]) * cfg["epochs"]
    warmup_steps = int(total_update_steps * cfg["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_update_steps,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val = -1.0
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history: list[dict] = []

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        epoch_start = time.time()

        for step, batch in enumerate(tqdm(train_loader, desc=f"{spec['name']} seed={seed} ep={epoch}"), 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            lang_ids = batch.pop("lang_ids")

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(**batch, lang_ids=lang_ids)
                loss = loss_fn(logits, labels) / cfg["grad_accum"]

            scaler.scale(loss).backward()
            total_loss += float(loss.detach().cpu()) * cfg["grad_accum"]

            if step % cfg["grad_accum"] == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_pred = predict(model, val_loader, device)
        test_pred = predict(model, test_loader, device)
        val_metrics = compute_eval_metrics(data["val"], val_pred, "val")
        test_metrics = compute_eval_metrics(data["test"], test_pred, "test")

        epoch_row = {
            "epoch": epoch,
            "train_loss": total_loss / max(len(train_loader), 1),
            "val_macro_f1": val_metrics["macro_f1"],
            "test_macro_f1": test_metrics["macro_f1"],
            "seconds": time.time() - epoch_start,
        }
        history.append(epoch_row)
        print(epoch_row)

        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"early stop after epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError(f"No best state captured for {spec['name']} seed {seed}.")

    model.load_state_dict(best_state)
    val_pred = predict(model, val_loader, device)
    test_pred = predict(model, test_loader, device)
    audit_pred = predict(model, audit_loader, device)

    val_metrics = compute_eval_metrics(data["val"], val_pred, "val")
    test_metrics = compute_eval_metrics(data["test"], test_pred, "test")
    audit_metrics = compute_eval_metrics(data["natural_audit"], audit_pred, "natural_audit")

    write_predictions(out_dir / "val_predictions.csv", data["val"], val_pred)
    write_predictions(out_dir / "test_predictions.csv", data["test"], test_pred)
    write_predictions(out_dir / "natural_audit_predictions.csv", data["natural_audit"], audit_pred)

    report = classification_report(
        data["test"]["label_id"].to_numpy(),
        test_pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        zero_division=0,
    )
    (out_dir / "classification_report_test.txt").write_text(report, encoding="utf-8")

    torch.save(best_state, out_dir / "best_model_state.pt")

    metrics = {
        "model": spec["name"],
        "seed": seed,
        "backbone": spec["backbone"],
        "loss_type": spec["loss_type"],
        "labels": LABELS,
        "language_buckets": LANG_BUCKETS,
        "config": cfg,
        "best_epoch": best_epoch,
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
        "natural_audit": audit_metrics,
        "class_weights": {label: float(class_weights_tensor[idx].detach().cpu()) for label, idx in LABEL2ID.items()},
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metrics


def load_completed_metrics(seed_dir: Path) -> dict | None:
    required = [
        seed_dir / "metrics.json",
        seed_dir / "val_predictions.csv",
        seed_dir / "test_predictions.csv",
        seed_dir / "natural_audit_predictions.csv",
        seed_dir / "classification_report_test.txt",
        seed_dir / "best_model_state.pt",
    ]
    if not all(path.exists() for path in required):
        return None
    try:
        return json.loads((seed_dir / "metrics.json").read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[resume] Existing outputs found but metrics.json is unreadable: {seed_dir} ({exc})")
        return None


def safe_mean(values: list[float | None]) -> float | None:
    usable = [value for value in values if value is not None]
    return float(statistics.fmean(usable)) if usable else None


def safe_std(values: list[float | None]) -> float | None:
    usable = [value for value in values if value is not None]
    if len(usable) <= 1:
        return 0.0 if usable else None
    return float(statistics.stdev(usable))


def aggregate_results(all_results: list[dict], run_dir: Path) -> None:
    per_seed_rows = []
    for metrics in all_results:
        per_seed_rows.append(
            {
                "model": metrics["model"],
                "seed": metrics["seed"],
                "backbone": metrics["backbone"],
                "loss_type": metrics["loss_type"],
                "best_epoch": metrics["best_epoch"],
                "val_macro_f1": metrics["val"]["macro_f1"],
                "val_accuracy": metrics["val"]["accuracy"],
                "test_macro_f1": metrics["test"]["macro_f1"],
                "test_accuracy": metrics["test"]["accuracy"],
                "test_weighted_f1": metrics["test"]["weighted_f1"],
                "audit_macro_f1": metrics["natural_audit"]["macro_f1"],
                "audit_accuracy": metrics["natural_audit"]["accuracy"],
            }
        )

    per_seed_df = pd.DataFrame(per_seed_rows).sort_values(["model", "seed"]).reset_index(drop=True)
    per_seed_df.to_csv(run_dir / "per_seed_summary.csv", index=False, encoding="utf-8-sig")

    aggregate_rows = []
    detailed: dict[str, dict] = {}
    for model_name, group in per_seed_df.groupby("model", sort=True):
        aggregate_rows.append(
            {
                "model": model_name,
                "n_seeds": int(len(group)),
                "val_macro_f1_mean": group["val_macro_f1"].mean(),
                "val_macro_f1_std": group["val_macro_f1"].std(ddof=1) if len(group) > 1 else 0.0,
                "test_macro_f1_mean": group["test_macro_f1"].mean(),
                "test_macro_f1_std": group["test_macro_f1"].std(ddof=1) if len(group) > 1 else 0.0,
                "test_accuracy_mean": group["test_accuracy"].mean(),
                "test_accuracy_std": group["test_accuracy"].std(ddof=1) if len(group) > 1 else 0.0,
                "audit_macro_f1_mean": group["audit_macro_f1"].mean(),
                "audit_macro_f1_std": group["audit_macro_f1"].std(ddof=1) if len(group) > 1 else 0.0,
                "audit_accuracy_mean": group["audit_accuracy"].mean(),
                "audit_accuracy_std": group["audit_accuracy"].std(ddof=1) if len(group) > 1 else 0.0,
            }
        )

        model_runs = [result for result in all_results if result["model"] == model_name]
        detailed[model_name] = {
            "overall": {
                "val_macro_f1": {
                    "mean": safe_mean([run["val"]["macro_f1"] for run in model_runs]),
                    "std": safe_std([run["val"]["macro_f1"] for run in model_runs]),
                },
                "test_macro_f1": {
                    "mean": safe_mean([run["test"]["macro_f1"] for run in model_runs]),
                    "std": safe_std([run["test"]["macro_f1"] for run in model_runs]),
                },
                "test_accuracy": {
                    "mean": safe_mean([run["test"]["accuracy"] for run in model_runs]),
                    "std": safe_std([run["test"]["accuracy"] for run in model_runs]),
                },
                "audit_macro_f1": {
                    "mean": safe_mean([run["natural_audit"]["macro_f1"] for run in model_runs]),
                    "std": safe_std([run["natural_audit"]["macro_f1"] for run in model_runs]),
                },
            },
            "test_per_language": {},
            "test_per_class": {},
            "audit_per_language": {},
            "audit_per_class": {},
        }

        for lang in LANG_BUCKETS:
            test_values = [run["test"]["per_language"][lang]["macro_f1"] for run in model_runs]
            audit_values = [run["natural_audit"]["per_language"][lang]["macro_f1"] for run in model_runs]
            detailed[model_name]["test_per_language"][lang] = {
                "mean": safe_mean(test_values),
                "std": safe_std(test_values),
            }
            detailed[model_name]["audit_per_language"][lang] = {
                "mean": safe_mean(audit_values),
                "std": safe_std(audit_values),
            }

        for label in LABELS:
            test_values = [run["test"]["per_class"][label] for run in model_runs]
            audit_values = [run["natural_audit"]["per_class"][label] for run in model_runs]
            detailed[model_name]["test_per_class"][label] = {
                "mean": safe_mean(test_values),
                "std": safe_std(test_values),
            }
            detailed[model_name]["audit_per_class"][label] = {
                "mean": safe_mean(audit_values),
                "std": safe_std(audit_values),
            }

    aggregate_df = pd.DataFrame(aggregate_rows).sort_values("test_macro_f1_mean", ascending=False)
    aggregate_df.to_csv(run_dir / "aggregate_summary.csv", index=False, encoding="utf-8-sig")
    (run_dir / "aggregate_detailed.json").write_text(
        json.dumps(detailed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    paired = {}
    model_set = set(per_seed_df["model"].tolist())
    if {"xlmr_baseline", "xlmr_focal"}.issubset(model_set):
        pivot = per_seed_df.pivot(index="seed", columns="model", values=["test_macro_f1", "audit_macro_f1"])
        test_delta_series = (
            pivot["test_macro_f1"]["xlmr_focal"] - pivot["test_macro_f1"]["xlmr_baseline"]
        ).dropna()
        audit_delta_series = (
            pivot["audit_macro_f1"]["xlmr_focal"] - pivot["audit_macro_f1"]["xlmr_baseline"]
        ).dropna()
        test_deltas = test_delta_series.tolist()
        audit_deltas = audit_delta_series.tolist()
        paired = {
            "seeds_compared": [int(seed) for seed in test_delta_series.index.tolist()],
            "test_macro_f1": {
                "mean_delta": safe_mean(test_deltas),
                "std_delta": safe_std(test_deltas),
                "wins": int(sum(delta > 0 for delta in test_deltas)),
                "losses": int(sum(delta < 0 for delta in test_deltas)),
                "ties": int(sum(delta == 0 for delta in test_deltas)),
                "deltas": test_deltas,
            },
            "audit_macro_f1": {
                "mean_delta": safe_mean(audit_deltas),
                "std_delta": safe_std(audit_deltas),
                "wins": int(sum(delta > 0 for delta in audit_deltas)),
                "losses": int(sum(delta < 0 for delta in audit_deltas)),
                "ties": int(sum(delta == 0 for delta in audit_deltas)),
                "deltas": audit_deltas,
            },
        }
    (run_dir / "paired_seed_comparison.json").write_text(
        json.dumps(paired, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    best_row = aggregate_df.iloc[0]
    lines = [
        "# Round-4 Multi-Seed Complaint-Topic Report",
        "",
        f"Run directory: `{run_dir}`",
        "",
        "## Overall",
        "",
        f"- Models compared: {', '.join(sorted(per_seed_df['model'].unique()))}",
        f"- Seeds: {', '.join(str(x) for x in sorted(per_seed_df['seed'].unique()))}",
        f"- Best mean test macro-F1: **{best_row['model']}** = `{best_row['test_macro_f1_mean']:.4f}` "
        f"(std `{best_row['test_macro_f1_std']:.4f}`)",
        "",
        "## Per-Model Summary",
        "",
    ]

    for _, row in aggregate_df.iterrows():
        lines.extend(
            [
                f"### {row['model']}",
                f"- test macro-F1: `{row['test_macro_f1_mean']:.4f}` ± `{row['test_macro_f1_std']:.4f}`",
                f"- test accuracy: `{row['test_accuracy_mean']:.4f}` ± `{row['test_accuracy_std']:.4f}`",
                f"- natural audit macro-F1: `{row['audit_macro_f1_mean']:.4f}` ± `{row['audit_macro_f1_std']:.4f}`",
                "",
            ]
        )

    if paired:
        lines.extend(
            [
                "## Paired Focal vs Baseline",
                "",
                f"- test macro-F1 mean delta (`xlmr_focal - xlmr_baseline`): "
                f"`{paired['test_macro_f1']['mean_delta']:.4f}`",
                f"- test wins / losses / ties: "
                f"`{paired['test_macro_f1']['wins']} / {paired['test_macro_f1']['losses']} / {paired['test_macro_f1']['ties']}`",
                f"- audit macro-F1 mean delta (`xlmr_focal - xlmr_baseline`): "
                f"`{paired['audit_macro_f1']['mean_delta']:.4f}`",
                f"- audit wins / losses / ties: "
                f"`{paired['audit_macro_f1']['wins']} / {paired['audit_macro_f1']['losses']} / {paired['audit_macro_f1']['ties']}`",
                "",
                "Interpretation: use this multi-seed view to decide whether focal loss is a stable "
                "improvement or only the best single-run variant.",
            ]
        )

    (run_dir / "final_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = {
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "focal_gamma": args.focal_gamma,
    }
    data = load_data()
    device = resolve_device(args.device)

    print("Round-4 data sizes:")
    for split_name, df in data.items():
        print(f"  {split_name}: {len(df)}")
    print("device:", device)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))
    print("models:", args.models)
    print("seeds:", args.seeds)
    print("config:", cfg)

    if args.dry_run:
        return

    run_dir = args.out_dir
    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = RESULTS_ROOT / f"multiseed_run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    for model_name in args.models:
        spec = MODEL_SPECS[model_name]
        for seed in args.seeds:
            seed_dir = run_dir / model_name / f"seed_{seed}"
            if args.resume:
                completed = load_completed_metrics(seed_dir)
                if completed is not None:
                    print(f"[resume] Skipping completed run: {model_name} seed={seed} -> {seed_dir}")
                    all_results.append(completed)
                    continue
            print(f"\n===== Running {model_name} | seed={seed} =====")
            metrics = train_one_model(
                spec=spec,
                seed=seed,
                data=data,
                cfg=cfg,
                out_dir=seed_dir,
                device=device,
            )
            all_results.append(metrics)

    aggregate_results(all_results, run_dir)
    print(f"\nMulti-seed run completed: {run_dir}")


if __name__ == "__main__":
    main()
