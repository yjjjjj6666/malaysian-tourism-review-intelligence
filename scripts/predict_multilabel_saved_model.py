#!/usr/bin/env python3
"""Run a saved multi-label checkpoint on an arbitrary labelled CSV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_complaint_multilabel_transformer as training  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-key", choices=sorted(training.MODEL_SPECS), required=True)
    parser.add_argument("--data-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--output-prefix",
        default="",
        help="Optional safe prefix, e.g. native_malay_heldout. Default keeps predictions.csv.",
    )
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
    model_args = SimpleNamespace(
        dropout=float(config.get("dropout", 0.20)),
        label_dim=int(config.get("label_dim", 128)),
        label_corr_scale=float(config.get("label_corr_scale", 0.20)),
    )
    device = training.resolve_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    frame = pd.read_csv(args.data_csv, keep_default_na=False, encoding="utf-8-sig")
    frame["text"] = frame["text"].fillna("").astype(str)
    for column in training.ML_COLUMNS:
        if column not in frame.columns:
            raise ValueError(f"Missing label column: {column}")
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0).astype(int)

    dataset = training.MultiLabelComplaintDataset(
        frame,
        tokenizer,
        int(config.get("max_len", 256)),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = training.build_model(training.MODEL_SPECS[args.model_key], model_args).to(device)
    state = torch.load(state_path, map_location=device)
    model.load_state_dict(state)
    logits, y_true = training.predict_logits(model, loader, device)
    scores = training.sigmoid_np(logits)
    threshold_value = saved["threshold"]
    threshold = np.asarray(threshold_value, dtype=float) if isinstance(threshold_value, list) else float(threshold_value)
    predictions = training.apply_threshold(scores, threshold)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prediction_name = (
        f"{args.output_prefix}_predictions.csv" if args.output_prefix else "predictions.csv"
    )
    metrics_name = (
        f"{args.output_prefix}_metrics.json" if args.output_prefix else "inference_metrics.json"
    )
    prediction_path = args.out_dir / prediction_name
    training.write_predictions(prediction_path, frame, scores, predictions)
    metrics = training.compute_metrics(y_true, predictions)
    metrics.update(
        {
            "model_key": args.model_key,
            "model_dir": str(args.model_dir),
            "data_csv": str(args.data_csv),
            "threshold": threshold_value,
            "note": "Metrics cover the supplied file. For Path B all-input inference, use the two-stage evaluator for the primary system result.",
        }
    )
    (args.out_dir / metrics_name).write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"predictions": str(prediction_path), "rows": len(frame)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
