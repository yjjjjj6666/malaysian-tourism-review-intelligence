from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_complaint_multilabel_transformer import (
    LABELS,
    ML_COLUMNS,
    MODEL_SPECS,
    MultiLabelComplaintDataset,
    apply_threshold,
    build_model,
    compute_metrics,
    sigmoid_np,
    write_predictions,
)


GOLD_PATH = ROOT / "data" / "new_audit_like_2026" / "annotation" / "round10_new_audit_like_eval_ready.csv"
MODEL_DIR = ROOT / "models" / "my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42" / "seed_42"
OUT_DIR = ROOT / "results" / "round10_new_audit_like_eval"


class Args:
    dropout = 0.20
    label_dim = 128
    label_corr_scale = 0.20


def _group_metrics(df: pd.DataFrame, group_col: str, min_rows: int = 5) -> pd.DataFrame:
    rows = []
    for key, group in df.groupby(group_col, dropna=False):
        if len(group) < min_rows:
            continue
        y_true = group[ML_COLUMNS].astype(int).to_numpy()
        y_pred = group[[f"pred_{label}" for label in LABELS]].astype(int).to_numpy()
        metrics = compute_metrics(y_true, y_pred)
        rows.append(
            {
                group_col: key if str(key).strip() else "unknown",
                "n": len(group),
                "macro_f1": metrics["macro_f1"],
                "micro_f1": metrics["micro_f1"],
                "samples_f1": metrics["samples_f1"],
                "subset_accuracy": metrics["subset_accuracy"],
                "hamming_loss": metrics["hamming_loss"],
                "true_label_cardinality": metrics["true_label_cardinality"],
                "pred_label_cardinality": metrics["pred_label_cardinality"],
            }
        )
    return pd.DataFrame(rows).sort_values(["n", group_col], ascending=[False, True]) if rows else pd.DataFrame()


def _supported_macro_f1(per_label: pd.DataFrame) -> float:
    supported = per_label[pd.to_numeric(per_label["support"], errors="coerce").fillna(0) > 0]
    if supported.empty:
        return 0.0
    return float(supported["f1"].mean())


def main() -> int:
    if not GOLD_PATH.exists():
        raise FileNotFoundError(GOLD_PATH)
    if not MODEL_DIR.exists():
        raise FileNotFoundError(MODEL_DIR)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(GOLD_PATH).fillna("")
    for col in ML_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")
    df["text"] = df["text"].astype(str)

    metrics_payload = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    threshold = np.array(metrics_payload["threshold"], dtype=float)
    max_len = int(metrics_payload.get("config", {}).get("max_len", 256))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR / "tokenizer", local_files_only=True)
    dataset = MultiLabelComplaintDataset(df, tokenizer, max_len=max_len)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = MODEL_SPECS["my_tourxlm_r_ml"]
    model = build_model(spec, Args()).to(device)
    state = torch.load(MODEL_DIR / "model_state.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()

    logits = []
    labels = []
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits.append(model(input_ids=input_ids, attention_mask=attention_mask).detach().cpu().numpy())
            labels.append(batch["labels"].cpu().numpy())
    logits_np = np.vstack(logits)
    y_true = np.vstack(labels)
    scores = sigmoid_np(logits_np)
    preds = apply_threshold(scores, threshold)
    metrics = compute_metrics(y_true, preds)

    pred_path = OUT_DIR / "round10_new_audit_like_predictions_seed42.csv"
    write_predictions(pred_path, df, scores, preds)
    pred_df = pd.read_csv(pred_path)
    joined = df.merge(
        pred_df[["row_num", "true_label_set", "pred_label_set", "exact_match"] + [f"pred_{label}" for label in LABELS]],
        on="row_num",
        how="left",
    )
    by_platform = _group_metrics(joined, "platform")
    by_language = _group_metrics(joined, "lang_group_final")
    by_source = _group_metrics(joined, "source_item", min_rows=8)

    by_platform.to_csv(OUT_DIR / "round10_new_audit_like_by_platform.csv", index=False, encoding="utf-8-sig")
    by_language.to_csv(OUT_DIR / "round10_new_audit_like_by_language.csv", index=False, encoding="utf-8-sig")
    by_source.to_csv(OUT_DIR / "round10_new_audit_like_by_source_item.csv", index=False, encoding="utf-8-sig")

    label_rows = []
    for label, values in metrics["per_label"].items():
        label_rows.append({"label": label, **values})
    per_label = pd.DataFrame(label_rows)
    per_label.to_csv(OUT_DIR / "round10_new_audit_like_per_label.csv", index=False, encoding="utf-8-sig")
    supported_macro_f1 = _supported_macro_f1(per_label)

    report = {
        "model": "my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42",
        "checkpoint": str(MODEL_DIR.relative_to(ROOT)),
        "gold": str(GOLD_PATH.relative_to(ROOT)),
        "n": int(len(df)),
        "threshold": threshold.tolist(),
        "metrics": metrics,
        "supported_label_macro_f1": supported_macro_f1,
        "zero_support_labels": per_label.loc[per_label["support"].eq(0), "label"].tolist(),
        "outputs": {
            "predictions": str(pred_path.relative_to(ROOT)),
            "per_label": "results/round10_new_audit_like_eval/round10_new_audit_like_per_label.csv",
            "by_platform": "results/round10_new_audit_like_eval/round10_new_audit_like_by_platform.csv",
            "by_language": "results/round10_new_audit_like_eval/round10_new_audit_like_by_language.csv",
        },
    }
    (OUT_DIR / "round10_new_audit_like_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Round 10 New Audit Like Evaluation",
        "",
        f"- Model: `{report['model']}`",
        f"- Rows: {report['n']}",
        f"- Macro-F1: {metrics['macro_f1']:.4f}",
        f"- Supported-label macro-F1: {supported_macro_f1:.4f}",
        f"- Micro-F1: {metrics['micro_f1']:.4f}",
        f"- Samples-F1: {metrics['samples_f1']:.4f}",
        f"- Subset accuracy: {metrics['subset_accuracy']:.4f}",
        f"- Hamming loss: {metrics['hamming_loss']:.4f}",
        f"- True label cardinality: {metrics['true_label_cardinality']:.4f}",
        f"- Predicted label cardinality: {metrics['pred_label_cardinality']:.4f}",
        f"- Zero-support labels in this external set: {', '.join(report['zero_support_labels']) if report['zero_support_labels'] else 'none'}",
        "",
        "## Per-label F1",
        "",
    ]
    for _, row in per_label.iterrows():
        lines.append(
            f"- {row['label']}: F1={row['f1']:.4f}, precision={row['precision']:.4f}, recall={row['recall']:.4f}, support={int(row['support'])}, predicted={int(row['predicted'])}"
        )
    (OUT_DIR / "round10_new_audit_like_eval_report.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({k: metrics[k] for k in ["macro_f1", "micro_f1", "samples_f1", "subset_accuracy", "hamming_loss"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
