#!/usr/bin/env python3
"""Run a saved binary complaint-gate checkpoint on a labelled CSV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_no_complaint_gate_transformer as training  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-key", choices=sorted(training.MODEL_SPECS), required=True)
    parser.add_argument("--data-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--output-prefix", default="")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output_prefix and not args.output_prefix.replace("_", "").isalnum():
        raise ValueError("--output-prefix must contain only letters, numbers, and underscores")
    metrics_path = args.model_dir / "metrics.json"
    state_path = args.model_dir / "model_state.pt"
    tokenizer_dir = args.model_dir / "tokenizer"
    for path in [metrics_path, state_path, tokenizer_dir, args.data_csv]:
        if not path.exists():
            raise FileNotFoundError(path)

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    config = saved.get("config", {})
    device = training.resolve_device(args.device)
    frame = pd.read_csv(args.data_csv, keep_default_na=False, encoding="utf-8-sig")
    frame["text"] = frame["text"].fillna("").astype(str)
    frame["is_complaint"] = pd.to_numeric(
        frame["is_complaint"], errors="coerce"
    ).fillna(0).astype(int)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    dataset = training.GateDataset(frame, tokenizer, int(config.get("max_len", 256)))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    backbone = training.MODEL_SPECS[args.model_key]["backbone"]
    model = training.GateClassifier(backbone, float(config.get("dropout", 0.20))).to(device)
    model.load_state_dict(torch.load(state_path, map_location=device))
    scores, y_true = training.predict_scores(model, loader, device)
    threshold = float(saved["threshold"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prediction_name = (
        f"{args.output_prefix}_predictions.csv" if args.output_prefix else "predictions.csv"
    )
    metrics_name = (
        f"{args.output_prefix}_metrics.json" if args.output_prefix else "inference_metrics.json"
    )
    prediction_path = args.out_dir / prediction_name
    training.write_predictions(prediction_path, frame, scores, threshold)
    metrics = training.compute_metrics(y_true, scores, threshold)
    metrics.update(
        {
            "model_key": args.model_key,
            "model_dir": str(args.model_dir),
            "data_csv": str(args.data_csv),
            "threshold_source": "saved validation threshold",
        }
    )
    (args.out_dir / metrics_name).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"predictions": str(prediction_path), "rows": len(frame)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
