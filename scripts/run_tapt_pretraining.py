"""P1: task-adaptive pretraining (TAPT) for MY-TourXLM-R.

This script continues masked-language-model pretraining of xlm-roberta-base
on the leakage-filtered, language-balanced TAPT corpus built in P0.
It is intended for Colab/T4 or another CUDA runtime.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = ROOT / "data" / "tapt_corpus.txt"
DEFAULT_VAL = ROOT / "data" / "tapt_corpus_val.txt"
DEFAULT_OUT = ROOT / "models" / "my_tourxlm_r"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run XLM-R TAPT MLM pretraining on the balanced tourism corpus."
    )
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--validation-file", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--backbone", default="xlm-roberta-base")
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--mlm-probability", type=float, default=0.15)
    parser.add_argument("--per-device-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-steps", type=int, default=30_000)
    parser.add_argument("--eval-steps", type=int, default=5_000)
    parser.add_argument("--save-steps", type=int, default=5_000)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--no-fp16", action="store_false", dest="fp16")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def tokenize_batch(batch: dict[str, list[str]], tokenizer, max_seq_length: int) -> dict:
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=max_seq_length,
        return_special_tokens_mask=True,
    )


def build_training_args(args: argparse.Namespace, fp16_enabled: bool, training_args_cls):
    common = dict(
        output_dir=str(args.out_dir / "checkpoints"),
        overwrite_output_dir=True,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        per_device_eval_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=100,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=8,
        fp16=fp16_enabled,
        report_to=[],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    try:
        return training_args_cls(eval_strategy="steps", save_strategy="steps", **common)
    except TypeError:
        return training_args_cls(evaluation_strategy="steps", save_strategy="steps", **common)


def extract_loss_history(trainer) -> list[dict[str, float | int]]:
    records: list[dict[str, float | int]] = []
    for item in trainer.state.log_history:
        record: dict[str, float | int] = {"step": int(item.get("step", 0))}
        if "loss" in item:
            record["train_loss"] = float(item["loss"])
        if "eval_loss" in item:
            record["eval_loss"] = float(item["eval_loss"])
        if len(record) > 1:
            records.append(record)
    return records


def best_eval_record(history: list[dict[str, float | int]]) -> dict[str, float | int] | None:
    eval_records = [record for record in history if "eval_loss" in record]
    if not eval_records:
        return None
    return min(eval_records, key=lambda record: float(record["eval_loss"]))


def write_training_curve(history: list[dict[str, float | int]], out_path: Path) -> None:
    train_x = [int(record["step"]) for record in history if "train_loss" in record]
    train_y = [float(record["train_loss"]) for record in history if "train_loss" in record]
    eval_x = [int(record["step"]) for record in history if "eval_loss" in record]
    eval_y = [float(record["eval_loss"]) for record in history if "eval_loss" in record]

    plt.figure(figsize=(8, 5))
    if train_x:
        plt.plot(train_x, train_y, label="train loss", alpha=0.7)
    if eval_x:
        plt.plot(eval_x, eval_y, marker="o", label="validation loss")
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("MY-TourXLM-R TAPT MLM Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main() -> int:
    args = parse_args()
    args.train_file = resolve_path(args.train_file)
    args.validation_file = resolve_path(args.validation_file)
    args.out_dir = resolve_path(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if not args.train_file.exists():
        raise FileNotFoundError(args.train_file)
    if not args.validation_file.exists():
        raise FileNotFoundError(args.validation_file)

    fp16_enabled = bool(args.fp16 and torch.cuda.is_available())
    print("cuda_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))

    raw = load_dataset(
        "text",
        data_files={
            "train": str(args.train_file),
            "validation": str(args.validation_file),
        },
    )
    print(raw)

    if args.dry_run:
        payload = {
            "dry_run": True,
            "train_rows": int(raw["train"].num_rows),
            "validation_rows": int(raw["validation"].num_rows),
            "train_file": str(args.train_file),
            "validation_file": str(args.validation_file),
        }
        (args.out_dir / "training_summary.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    from transformers import (
        AutoModelForMaskedLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(args.backbone)

    tokenized = raw.map(
        lambda batch: tokenize_batch(batch, tokenizer, args.max_seq_length),
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing TAPT corpus",
    )
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=args.mlm_probability,
    )

    training_args = build_training_args(args, fp16_enabled=fp16_enabled, training_args_cls=TrainingArguments)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)],
    )

    trainer.train(resume_from_checkpoint=True if args.resume else None)
    metrics = trainer.evaluate()

    trainer.save_model(str(args.out_dir))
    tokenizer.save_pretrained(str(args.out_dir))

    history = extract_loss_history(trainer)
    best_record = best_eval_record(history)
    curve_path = args.out_dir / "training_curve.png"
    write_training_curve(history, curve_path)

    payload = {
        "backbone": args.backbone,
        "train_file": str(args.train_file.relative_to(ROOT) if args.train_file.is_relative_to(ROOT) else args.train_file),
        "validation_file": str(
            args.validation_file.relative_to(ROOT)
            if args.validation_file.is_relative_to(ROOT)
            else args.validation_file
        ),
        "output_dir": str(args.out_dir.relative_to(ROOT) if args.out_dir.is_relative_to(ROOT) else args.out_dir),
        "seed": args.seed,
        "max_steps": args.max_steps,
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "max_seq_length": args.max_seq_length,
        "mlm_probability": args.mlm_probability,
        "per_device_batch_size": args.per_device_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.per_device_batch_size * args.gradient_accumulation_steps,
        "fp16": fp16_enabled,
        "final_eval_metrics": {key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))},
        "best_eval_record": best_record,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "loss_history": history,
        "training_curve": str(curve_path.relative_to(ROOT) if curve_path.is_relative_to(ROOT) else curve_path),
    }
    (args.out_dir / "training_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
