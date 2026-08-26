"""
P2.5 sentiment transfer experiment for MY-TourXLM-R.

Fine-tunes the TAPT backbone on the existing sentiment train/val/test split
for multiple seeds and writes seed-level predictions plus aggregate summaries.
This is intentionally independent from the older LAMS wrapper because that
wrapper treats the "plain reference" checkpoint as already fine-tuned.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed


ROOT = Path(__file__).resolve().parent.parent
LABELS = ["neg", "neu", "pos"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}
LANGS = ["en", "zh", "ms", "mixed", "unknown"]


def normalize_lang(value: object) -> str:
    text = str(value or "").strip().lower()
    if text in {"en", "english"}:
        return "en"
    if text in {"zh", "zhs", "zht", "chinese"}:
        return "zh"
    if text in {"ms", "malay", "bm"}:
        return "ms"
    if text in {"mixed", "code-mixed", "code_mixed"}:
        return "mixed"
    return "unknown"


def sanitize_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0].copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(LABEL_TO_ID)].copy()
    df["label_id"] = df["label"].map(LABEL_TO_ID).astype(int)
    if "final_lang" in df.columns:
        df["final_lang"] = df["final_lang"].map(normalize_lang)
    elif "lang_hint" in df.columns:
        df["final_lang"] = df["lang_hint"].map(normalize_lang)
    else:
        df["final_lang"] = "unknown"
    if "review_id" not in df.columns:
        df["review_id"] = np.arange(len(df), dtype=int)
    return df.reset_index(drop=True)


class SentimentDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.texts = df["text"].astype(str).tolist()
        self.labels = df["label_id"].astype(int).tolist()
        self.review_ids = df["review_id"].tolist()
        self.langs = df["final_lang"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, object]:
        return {
            "text": self.texts[idx],
            "label": self.labels[idx],
            "review_id": self.review_ids[idx],
            "final_lang": self.langs[idx],
        }


class Collator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[dict[str, object]]) -> dict[str, object]:
        texts = [str(item["text"]) for item in batch]
        encoded = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([int(item["label"]) for item in batch], dtype=torch.long)
        encoded["texts"] = texts
        encoded["review_ids"] = [item["review_id"] for item in batch]
        encoded["final_langs"] = [str(item["final_lang"]) for item in batch]
        return encoded


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="weighted", zero_division=0)),
        "neutral_f1": float(f1_score((y_true == 1).astype(int), (y_pred == 1).astype(int), zero_division=0)),
    }


def evaluate(model, loader: DataLoader, device: torch.device) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    all_labels: list[int] = []
    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []
    review_ids: list[object] = []
    texts: list[str] = []
    langs: list[str] = []
    with torch.no_grad():
        for batch in loader:
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key in {"input_ids", "attention_mask", "token_type_ids"}
            }
            labels = batch["labels"].to(device)
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(preds.tolist())
            all_probs.append(probs)
            review_ids.extend(batch["review_ids"])
            texts.extend(batch["texts"])
            langs.extend(batch["final_langs"])
    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)
    metrics = compute_metrics(y_true, y_pred)
    probs_arr = np.vstack(all_probs) if all_probs else np.zeros((0, 3))
    pred_df = pd.DataFrame(
        {
            "review_id": review_ids,
            "text": texts,
            "final_lang": langs,
            "true_label": [ID_TO_LABEL[int(x)] for x in y_true],
            "pred_label": [ID_TO_LABEL[int(x)] for x in y_pred],
            "true_id": y_true,
            "pred_id": y_pred,
            "prob_neg": probs_arr[:, 0],
            "prob_neu": probs_arr[:, 1],
            "prob_pos": probs_arr[:, 2],
        }
    )
    return metrics, pred_df


def per_language_rows(model_key: str, seed: int, split: str, pred_df: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for lang in LANGS:
        sub = pred_df[pred_df["final_lang"] == lang]
        if sub.empty:
            rows.append({"model_key": model_key, "seed": seed, "split": split, "language": lang, "support": 0})
            continue
        y_true = sub["true_id"].to_numpy(dtype=int)
        y_pred = sub["pred_id"].to_numpy(dtype=int)
        metrics = compute_metrics(y_true, y_pred)
        rows.append(
            {
                "model_key": model_key,
                "seed": seed,
                "split": split,
                "language": lang,
                "support": int(len(sub)),
                **metrics,
            }
        )
    return rows


@dataclass(frozen=True)
class TrainConfig:
    model_dir: str
    train_path: str
    val_path: str
    test_path: str
    out_dir: str
    seed: int
    max_length: int
    batch_size: int
    eval_batch_size: int
    grad_accum_steps: int
    num_epochs: int
    learning_rate: float
    weight_decay: float
    patience: int
    save_best_model: bool


def train_one_seed(config: TrainConfig, device: torch.device) -> dict[str, object]:
    seed_dir = Path(config.out_dir) / "tapt_xlmr" / f"seed_{config.seed}"
    metrics_path = seed_dir / "metrics.json"
    test_pred_path = seed_dir / "test_predictions.csv"
    if metrics_path.exists() and test_pred_path.exists():
        print(f"[resume] Skipping completed seed={config.seed}: {seed_dir}")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    set_seed(config.seed)
    seed_dir.mkdir(parents=True, exist_ok=True)

    train_df = sanitize_split(Path(config.train_path))
    val_df = sanitize_split(Path(config.val_path))
    test_df = sanitize_split(Path(config.test_path))

    tokenizer = AutoTokenizer.from_pretrained(config.model_dir)
    collator = Collator(tokenizer, config.max_length)
    train_loader = DataLoader(SentimentDataset(train_df), batch_size=config.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(SentimentDataset(val_df), batch_size=config.eval_batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(SentimentDataset(test_df), batch_size=config.eval_batch_size, shuffle=False, collate_fn=collator)

    id2label = {idx: label for idx, label in ID_TO_LABEL.items()}
    label2id = {label: idx for label, idx in LABEL_TO_ID.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_dir,
        num_labels=3,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = math.ceil(len(train_loader) / config.grad_accum_steps) * config.num_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(total_steps * 0.1)), total_steps)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_state = None
    best_val_macro = -1.0
    patience_left = config.patience
    history: list[dict[str, object]] = []

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        steps = 0
        for step, batch in enumerate(train_loader, start=1):
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key in {"input_ids", "attention_mask", "token_type_ids"}
            }
            labels = batch["labels"].to(device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(**inputs).logits
                loss = criterion(logits, labels) / config.grad_accum_steps
            scaler.scale(loss).backward()
            running_loss += float(loss.detach().cpu()) * config.grad_accum_steps
            steps += 1
            if step % config.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        val_metrics, val_pred_df = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, steps),
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        print(f"seed={config.seed} epoch={epoch} val_macro_f1={val_metrics['macro_f1']:.6f}")
        if val_metrics["macro_f1"] > best_val_macro:
            best_val_macro = val_metrics["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_left = config.patience
            val_pred_df.to_csv(seed_dir / "best_val_predictions.csv", index=False, encoding="utf-8-sig")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"seed={config.seed} early stop after epoch={epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_metrics, val_pred_df = evaluate(model, val_loader, device)
    test_metrics, test_pred_df = evaluate(model, test_loader, device)
    val_pred_df.to_csv(seed_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
    test_pred_df.to_csv(test_pred_path, index=False, encoding="utf-8-sig")
    if config.save_best_model:
        model.save_pretrained(seed_dir / "model")
        tokenizer.save_pretrained(seed_dir / "model")

    result = {
        "model_key": "tapt_xlmr",
        "display_name": "MY-TourXLM-R TAPT fine-tuned",
        "seed": config.seed,
        "config": asdict(config),
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
    }
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def mean_std(values: list[float]) -> tuple[float, float]:
    if len(values) == 1:
        return values[0], 0.0
    return float(statistics.mean(values)), float(statistics.stdev(values))


def build_aggregate(out_dir: Path, seed_results: list[dict[str, object]]) -> None:
    rows = []
    by_lang_rows = []
    for result in seed_results:
        seed = int(result["seed"])
        rows.append(
            {
                "model_key": "tapt_xlmr",
                "display_name": result["display_name"],
                "seed": seed,
                "val_macro_f1": result["val"]["macro_f1"],
                "val_neutral_f1": result["val"]["neutral_f1"],
                "test_macro_f1": result["test"]["macro_f1"],
                "test_neutral_f1": result["test"]["neutral_f1"],
                "test_accuracy": result["test"]["accuracy"],
            }
        )
        seed_dir = out_dir / "tapt_xlmr" / f"seed_{seed}"
        by_lang_rows.extend(per_language_rows("tapt_xlmr", seed, "val", pd.read_csv(seed_dir / "val_predictions.csv")))
        by_lang_rows.extend(per_language_rows("tapt_xlmr", seed, "test", pd.read_csv(seed_dir / "test_predictions.csv")))

    seed_df = pd.DataFrame(rows)
    seed_df.to_csv(out_dir / "seed_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_lang_rows).to_csv(out_dir / "by_language.csv", index=False, encoding="utf-8-sig")

    summary = {"model_key": "tapt_xlmr", "display_name": "MY-TourXLM-R TAPT fine-tuned", "n_seeds": len(seed_df)}
    for metric in ["val_macro_f1", "val_neutral_f1", "test_macro_f1", "test_neutral_f1", "test_accuracy"]:
        mean, std = mean_std(seed_df[metric].astype(float).tolist())
        summary[f"{metric}_mean"] = mean
        summary[f"{metric}_std"] = std
    pd.DataFrame([summary]).to_csv(out_dir / "aggregate_summary.csv", index=False, encoding="utf-8-sig")
    (out_dir / "final_report.md").write_text(
        "\n".join(
            [
                "# P2.5 Sentiment Transfer Report",
                "",
                "Model: MY-TourXLM-R TAPT fine-tuned on the existing sentiment split.",
                "",
                pd.DataFrame([summary]).to_markdown(index=False),
            ]
        ),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "my_tourxlm_r")
    parser.add_argument("--train-path", type=Path, default=ROOT / "data" / "processed" / "train.csv")
    parser.add_argument("--val-path", type=Path, default=ROOT / "data" / "processed" / "val.csv")
    parser.add_argument("--test-path", type=Path, default=ROOT / "data" / "processed" / "test.csv")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "p25_tapt_sentiment_multiseed")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024, 7, 2026])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--save-best-model", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("device =", device)
    print("model_dir =", args.model_dir)
    print("out_dir =", args.out_dir)

    seed_results = []
    for seed in args.seeds:
        config = TrainConfig(
            model_dir=str(args.model_dir),
            train_path=str(args.train_path),
            val_path=str(args.val_path),
            test_path=str(args.test_path),
            out_dir=str(args.out_dir),
            seed=int(seed),
            max_length=args.max_length,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            num_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            patience=args.patience,
            save_best_model=bool(args.save_best_model),
        )
        seed_results.append(train_one_seed(config, device))

    build_aggregate(args.out_dir, seed_results)
    print("Wrote P2.5 outputs to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
