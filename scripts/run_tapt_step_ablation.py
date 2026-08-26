from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torch
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_complaint_topic_round4_multiseed import (
    load_completed_metrics,
    load_data,
    resolve_device,
    train_one_model,
)


DEFAULT_CHECKPOINT_ROOT = ROOT / "p05_p1_tapt_outputs" / "models" / "my_tourxlm_r" / "checkpoints"
DEFAULT_OUT_DIR = ROOT / "results" / "tapt_step_ablation"
ABLATION_STEPS = [5000, 10000, 15000, 20000, 25000]
REFERENCE_STEPS = [0, 30000]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", nargs="+", type=int, default=ABLATION_STEPS)
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def checkpoint_path(root: Path, step: int) -> Path:
    return root / f"checkpoint-{step}"


def validate_checkpoint(path: Path, load_tokenizer: bool = True) -> None:
    required = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
    missing = [name for name in required if not (path / name).exists()]
    if missing:
        raise FileNotFoundError(f"{path} missing required checkpoint files: {missing}")
    AutoConfig.from_pretrained(str(path))
    if load_tokenizer:
        AutoTokenizer.from_pretrained(str(path))


def load_reference_row(step: int) -> dict[str, float | None]:
    if step == 0:
        candidates = [
            ROOT / "results" / "complaint_topic_training_round4" / "complaint_topic_round4_multiseed_results_20260424_060226" / "aggregate_summary.csv",
            ROOT / "colab_bundles" / "journal_gpu_master" / "journal_complaint_gpu_bundle" / "results" / "complaint_topic_training_round4" / "multiseed_run_xlmr_baseline_reference" / "aggregate_summary.csv",
        ]
        model = "xlmr_baseline"
    elif step == 30000:
        candidates = [
            ROOT / "p2_tapt_xlmr_outputs_REPORTS" / "p2_tapt_xlmr_results" / "aggregate_summary.csv",
        ]
        model = "tapt_xlmr"
    else:
        raise ValueError(f"Unsupported reference step: {step}")

    for path in candidates:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        row = df[df["model"] == model]
        if row.empty:
            continue
        row0 = row.iloc[0]
        return {
            "test_macro_f1": float(row0["test_macro_f1_mean"]),
            "test_accuracy": float(row0["test_accuracy_mean"]),
            "audit_macro_f1": float(row0["audit_macro_f1_mean"]),
            "audit_accuracy": float(row0["audit_accuracy_mean"]) if "audit_accuracy_mean" in row0 else None,
        }
    raise FileNotFoundError(f"Could not find aggregate_summary.csv reference for step {step} / model {model}.")


def build_cfg(args: argparse.Namespace) -> dict[str, Any]:
    return {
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


def run_checkpoint(
    step: int,
    ckpt: Path,
    args: argparse.Namespace,
    data: dict[str, pd.DataFrame],
    device: torch.device,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any] | None, float, str | None]:
    model_name = f"tapt_xlmr_step{step}"
    seed_dir = args.out_dir / model_name / f"seed_{args.seed}"
    if not args.no_resume:
        completed = load_completed_metrics(seed_dir)
        if completed is not None:
            return completed, 0.0, None

    spec = {
        "name": model_name,
        "backbone": str(ckpt),
        "loss_type": "weighted_ce",
    }
    started = time.perf_counter()
    try:
        metrics = train_one_model(
            spec=spec,
            seed=args.seed,
            data=data,
            cfg=cfg,
            out_dir=seed_dir,
            device=device,
        )
        return metrics, time.perf_counter() - started, None
    except Exception as exc:
        return None, time.perf_counter() - started, repr(exc)


def summarize(
    args: argparse.Namespace,
    metrics_by_step: dict[int, dict[str, Any]],
    runtime_by_step: dict[int, float],
    errors: dict[int, str],
) -> dict[str, Any]:
    step0 = load_reference_row(0)
    step30000 = load_reference_row(30000)

    all_steps = [0, *sorted(args.steps), 30000]
    test_macro = {"0": step0["test_macro_f1"], "30000": step30000["test_macro_f1"]}
    test_acc = {"0": step0["test_accuracy"], "30000": step30000["test_accuracy"]}
    audit_macro = {"0": step0["audit_macro_f1"], "30000": step30000["audit_macro_f1"]}
    audit_acc = {"0": step0["audit_accuracy"], "30000": step30000["audit_accuracy"]}
    runtime = {"0": 0.0, "30000": 0.0}

    for step in sorted(args.steps):
        metrics = metrics_by_step.get(step)
        key = str(step)
        if metrics is None:
            test_macro[key] = None
            test_acc[key] = None
            audit_macro[key] = None
            audit_acc[key] = None
        else:
            test_macro[key] = float(metrics["test"]["macro_f1"])
            test_acc[key] = float(metrics["test"]["accuracy"])
            audit_macro[key] = float(metrics["natural_audit"]["macro_f1"])
            audit_acc[key] = float(metrics["natural_audit"]["accuracy"])
        runtime[key] = float(runtime_by_step.get(step, 0.0))

    summary = {
        "model": "TAPT-XLM-R fine-tuned on Round 4 complaint",
        "seed": int(args.seed),
        "checkpoint_root": str(args.checkpoint_root),
        "out_dir": str(args.out_dir),
        "test_macro_f1_by_step": {str(step): test_macro.get(str(step)) for step in all_steps},
        "test_accuracy_by_step": {str(step): test_acc.get(str(step)) for step in all_steps},
        "audit_macro_f1_by_step": {str(step): audit_macro.get(str(step)) for step in all_steps},
        "audit_accuracy_by_step": {str(step): audit_acc.get(str(step)) for step in all_steps},
        "runtime_seconds_by_step": {str(step): runtime.get(str(step)) for step in all_steps},
        "errors": {str(step): error for step, error in sorted(errors.items())},
        "notes": [
            "Step 0 = vanilla XLM-R baseline (5-seed mean from G3/reference run, included for reference)",
            "Step 30000 = official MY-TourXLM-R (5-seed mean from P2 run, included for reference)",
            f"Steps {min(args.steps)}-{max(args.steps)} are single-seed (seed={args.seed}) results",
        ],
    }
    return summary


def plot_curve(summary: dict[str, Any], out_path: Path) -> None:
    values = summary["test_macro_f1_by_step"]
    steps = [int(step) for step in values.keys() if values[step] is not None]
    steps = sorted(steps)
    y = [values[str(step)] for step in steps]
    plt.figure(figsize=(8, 5))
    plt.plot(steps, y, marker="o", linewidth=2)
    plt.xlabel("TAPT MLM steps")
    plt.ylabel("Test macro-F1")
    plt.title("TAPT Step Ablation: Complaint Topic Classification")
    plt.grid(True, alpha=0.3)
    plt.xticks(steps, ["0", "5k", "10k", "15k", "20k", "25k", "30k"])
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Checking checkpoints:")
    for step in args.steps:
        ckpt = checkpoint_path(args.checkpoint_root, step)
        print(f"  step {step}: {ckpt}")
        validate_checkpoint(ckpt, load_tokenizer=True)
    print("Reference step 0:", load_reference_row(0))
    print("Reference step 30000:", load_reference_row(30000))

    data = load_data()
    print("Round-4 data sizes:")
    for split_name, df in data.items():
        print(f"  {split_name}: {len(df)}")

    if args.dry_run:
        print("dry-run passed; no training launched.")
        return 0

    device = resolve_device(args.device)
    print("device:", device)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    cfg = build_cfg(args)
    print("config:", cfg)

    metrics_by_step: dict[int, dict[str, Any]] = {}
    runtime_by_step: dict[int, float] = {}
    errors: dict[int, str] = {}
    error_log_path = args.out_dir / "error_log.txt"
    error_log_path.write_text("", encoding="utf-8")

    for step in args.steps:
        ckpt = checkpoint_path(args.checkpoint_root, step)
        print(f"\n===== TAPT step {step} | seed={args.seed} =====")
        metrics, elapsed, error = run_checkpoint(step, ckpt, args, data, device, cfg)
        runtime_by_step[step] = elapsed
        if error is not None:
            errors[step] = error
            with error_log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"step={step}\telapsed_seconds={elapsed:.1f}\terror={error}\n")
            print(f"[error] step {step} failed after {elapsed:.1f}s: {error}")
            continue
        if metrics is None:
            errors[step] = "unknown_error"
            continue
        metrics_by_step[step] = metrics
        print(
            f"step {step} done in {elapsed:.1f}s | "
            f"test macro-F1={metrics['test']['macro_f1']:.4f} | "
            f"audit macro-F1={metrics['natural_audit']['macro_f1']:.4f}"
        )

        summary = summarize(args, metrics_by_step, runtime_by_step, errors)
        (args.out_dir / "ablation_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    summary = summarize(args, metrics_by_step, runtime_by_step, errors)
    summary_path = args.out_dir / "ablation_summary.json"
    curve_path = args.out_dir / "tapt_step_ablation_curve.png"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_curve(summary, curve_path)

    print("\nAblation summary:")
    for step, value in summary["test_macro_f1_by_step"].items():
        print(f"  step {step}: test_macro_f1={value}")
    print(f"Wrote: {summary_path}")
    print(f"Wrote: {curve_path}")
    if errors:
        print(f"Failures recorded in: {error_log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
