from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    APP_REVIEWS_MASTER_CSV,
    APP_REVIEWS_MASTER_PARQUET,
    MBERT_TRAINED_MODEL_DIR,
    PROCESSED_DASHBOARD_DATASET_CSV,
    PROCESSED_DASHBOARD_DATASET_PARQUET,
    XLMR_TRAINED_MODEL_DIR,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table, save_table


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

LABEL_ORDER = ["neg", "neu", "pos"]

SPEC = PipelineSpec(
    name="25_publish_sentiment_operational",
    description="Publish a selected transformer checkpoint into the dashboard dataset and app review master without rebuilding the rest of the comparison package.",
    notebook_sections=(
        "Operational publish helper for switching the active dashboard sentiment model on local CPU",
    ),
    inputs=(
        PROCESSED_DASHBOARD_DATASET_CSV,
        MBERT_TRAINED_MODEL_DIR,
        XLMR_TRAINED_MODEL_DIR,
    ),
    outputs=(
        PROCESSED_DASHBOARD_DATASET_CSV,
        APP_REVIEWS_MASTER_CSV,
    ),
)


def _dataset_path(csv_path: Path, parquet_path: Path) -> Path:
    return parquet_path if parquet_path.exists() else csv_path


def _normalize_label(value: object) -> str:
    label = str(value or "").strip().lower()
    if label in LABEL_ORDER:
        return label
    if label.startswith("label_"):
        try:
            return LABEL_ORDER[int(label.split("_")[-1])]
        except Exception:
            return label
    return label


def _load_transformer(model_dir: Path) -> tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return tokenizer, model


def _predict_batches(
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
    *,
    batch_size: int,
    max_length: int,
    max_chars: int,
    report_every: int,
) -> pd.DataFrame:
    texts = df["text"].fillna("").astype(str).tolist()
    if max_chars > 0:
        texts = [text[:max_chars] for text in texts]
    probabilities: list[list[float]] = []
    pred_ids: list[int] = []
    label_map = {int(key): _normalize_label(value) for key, value in model.config.id2label.items()}
    total_batches = max(1, (len(texts) + batch_size - 1) // batch_size)
    started = time.perf_counter()

    with torch.inference_mode():
        for batch_index, start in enumerate(range(0, len(texts), batch_size), start=1):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(**encoded).logits.detach().cpu()
            probs = torch.softmax(logits, dim=1).numpy()
            batch_pred_ids = probs.argmax(axis=1)
            probabilities.extend(probs.tolist())
            pred_ids.extend(batch_pred_ids.tolist())

            if batch_index % report_every == 0 or batch_index == total_batches:
                elapsed = time.perf_counter() - started
                rows_done = min(start + len(batch_texts), len(texts))
                rows_per_sec = rows_done / elapsed if elapsed > 0 else 0.0
                print(
                    f"[publish] batches {batch_index}/{total_batches} | "
                    f"rows {rows_done}/{len(texts)} | {rows_per_sec:.2f} rows/s",
                    flush=True,
                )

    output = df.copy().reset_index(drop=True)
    output["pred_id"] = pred_ids
    output["pred_label"] = [_normalize_label(label_map.get(pred_id, pred_id)) for pred_id in pred_ids]
    prob_df = pd.DataFrame(probabilities, columns=[f"prob_{label}" for label in LABEL_ORDER])
    output = pd.concat([output.reset_index(drop=True), prob_df.reset_index(drop=True)], axis=1)
    output["confidence"] = prob_df.max(axis=1)
    return output


def _publish_dashboard_predictions(
    dashboard_df: pd.DataFrame,
    prediction_df: pd.DataFrame,
    *,
    model_label: str,
    model_dir: Path,
    text_char_cap: int,
) -> pd.DataFrame:
    published = dashboard_df.copy()
    merge_cols = ["review_id", "pred_label", "pred_id", "prob_neg", "prob_neu", "prob_pos", "confidence"]
    extra = prediction_df[merge_cols].drop_duplicates(subset=["review_id"]).rename(
        columns={
            "pred_label": "published_sentiment_label",
            "pred_id": "published_pred_id",
            "prob_neg": "published_neg_prob",
            "prob_neu": "published_neu_prob",
            "prob_pos": "published_pos_prob",
            "confidence": "published_confidence",
        }
    )
    published = published.merge(extra, on="review_id", how="left")
    if "label" not in published.columns:
        published["label"] = None
    if "label_previous" not in published.columns:
        published["label_previous"] = published["label"]
    published["label_previous"] = published["label_previous"].where(
        published["label_previous"].notna(),
        published["label"],
    )
    published["label"] = published["published_sentiment_label"].combine_first(published["label"])
    published["published_sentiment_model"] = model_label
    published["published_sentiment_model_dir"] = str(model_dir)
    published["published_text_char_cap"] = text_char_cap if text_char_cap > 0 else None
    return published


def _build_app_reviews_master(dashboard_df: pd.DataFrame) -> pd.DataFrame:
    keep_cols = [
        "review_id",
        "source_review_id",
        "text",
        "rating",
        "label",
        "date",
        "platform",
        "source_file",
        "location",
        "item_name",
        "country",
        "lang_raw",
        "lang_prob",
        "lang_group",
        "is_mixed",
        "lang_group_simple",
        "final_lang",
        "label_previous",
        "published_sentiment_model",
        "published_sentiment_model_dir",
        "published_text_char_cap",
        "published_sentiment_label",
        "published_pred_id",
        "published_neg_prob",
        "published_neu_prob",
        "published_pos_prob",
        "published_confidence",
    ]
    output = dashboard_df.copy()
    for column in keep_cols:
        if column not in output.columns:
            output[column] = None
    return output[keep_cols]


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument("--model", choices=["mbert", "xlmr"], default="mbert")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-chars", type=int, default=0, help="Optional raw-text character cap before tokenization. Use 0 to disable.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--report-every", type=int, default=25)
    args = parser.parse_args(argv)

    print_spec(SPEC)

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    dashboard_path = _dataset_path(PROCESSED_DASHBOARD_DATASET_CSV, PROCESSED_DASHBOARD_DATASET_PARQUET)
    dashboard_df = read_table(dashboard_path).copy()
    if "text" in dashboard_df.columns:
        dashboard_df["text"] = dashboard_df["text"].fillna("").astype(str)

    if args.model == "mbert":
        model_label = "mBERT"
        model_dir = MBERT_TRAINED_MODEL_DIR
    else:
        model_label = "XLM-R"
        model_dir = XLMR_TRAINED_MODEL_DIR

    tokenizer, model = _load_transformer(model_dir)
    pred_df = _predict_batches(
        dashboard_df,
        tokenizer,
        model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        max_chars=args.max_chars,
        report_every=args.report_every,
    )

    published_dashboard_df = _publish_dashboard_predictions(
        dashboard_df,
        pred_df,
        model_label=model_label,
        model_dir=model_dir,
        text_char_cap=args.max_chars,
    )
    save_table(published_dashboard_df, PROCESSED_DASHBOARD_DATASET_CSV, PROCESSED_DASHBOARD_DATASET_PARQUET)

    app_reviews_master = _build_app_reviews_master(published_dashboard_df)
    save_table(app_reviews_master, APP_REVIEWS_MASTER_CSV, APP_REVIEWS_MASTER_PARQUET)

    print(f"Published model: {model_label}", flush=True)
    print(f"Dashboard rows: {len(published_dashboard_df)}", flush=True)
    print(f"Raw text character cap: {args.max_chars if args.max_chars > 0 else 'disabled'}", flush=True)
    print(f"Dashboard dataset: {PROCESSED_DASHBOARD_DATASET_CSV}", flush=True)
    print(f"App review master: {APP_REVIEWS_MASTER_CSV}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
