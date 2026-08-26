from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MBERT_TRAINED_MODEL_DIR, PROCESSED_TEST_CSV, PROCESSED_TRAIN_CSV, PROCESSED_VAL_CSV, RESULTS_DIR
from pipelines.common import PipelineSpec, build_parser, print_spec


LABEL_ORDER = ["neg", "neu", "pos"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_ORDER)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}

STUDY_DIR = RESULTS_DIR / "selected_backbone_exact_study"
SUMMARY_CSV = STUDY_DIR / "selected_backbone_exact_summary.csv"
BY_LANGUAGE_CSV = STUDY_DIR / "selected_backbone_exact_by_language.csv"
SUMMARY_MD = STUDY_DIR / "selected_backbone_exact_summary.md"
FIGURE_PNG = STUDY_DIR / "selected_backbone_exact.png"
MANIFEST_JSON = STUDY_DIR / "selected_backbone_exact_manifest.json"

SPEC = PipelineSpec(
    name="46_run_selected_backbone_exact_study",
    description="Run the exact focal-loss and exact contrast-blend study on top of the current mBERT backbone checkpoint.",
    notebook_sections=(
        "Selected backbone exact enhancement study",
        "Exact focal-loss continuation and exact ContrastBlend evaluation on the current mBERT checkpoint",
    ),
    inputs=(
        PROCESSED_TRAIN_CSV,
        PROCESSED_VAL_CSV,
        PROCESSED_TEST_CSV,
        MBERT_TRAINED_MODEL_DIR / "config.json",
    ),
    outputs=(
        SUMMARY_CSV,
        BY_LANGUAGE_CSV,
        SUMMARY_MD,
        FIGURE_PNG,
        MANIFEST_JSON,
    ),
)


EN_CONTRAST = ["but", "however", "although", "yet", "except", "while", "though", "despite", "unfortunately", "on the other hand"]
MS_CONTRAST = ["tapi", "tetapi", "namun", "walau", "walaupun", "meski"]
ZH_CONTRAST = ["但是", "但", "虽然", "不过", "可惜", "然而", "却", "只是"]
CLAUSE_SPLIT_RE = re.compile(
    r"(?i)\b(?:but|however|although|yet|except|while|though|despite|unfortunately|on the other hand|tapi|tetapi|namun|walau|walaupun|meski)\b|但是|但|虽然|不过|可惜|然而|却|只是|[.,，。!?；;]"
)


@dataclass(frozen=True)
class ExactStudyConfig:
    seed: int = 42
    max_length: int = 128
    review_blend_weight: float = 0.4
    clause_blend_weight: float = 0.6
    num_train_epochs: int = 2
    learning_rate: float = 1e-5
    train_batch_size: int = 4
    eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    logging_steps: int = 50
    weight_decay: float = 0.01
    focal_gamma: float = 2.0
    focal_alpha_neg: float = 0.707
    focal_alpha_neu: float = 0.965
    focal_alpha_pos: float = 0.328


class TextClassificationDataset(torch.utils.data.Dataset):
    def __init__(self, encodings: dict[str, list[int]], labels: list[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class FocalTrainer(Trainer):
    def __init__(self, *args, alpha: torch.Tensor, gamma: float = 2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.gamma = float(gamma)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        labels = labels.to(logits.device).long()
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        target_log_probs = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        alpha = self.alpha.to(logits.device)[labels]
        loss = (-alpha * ((1 - target_probs) ** self.gamma) * target_log_probs).mean()
        return (loss, outputs) if return_outputs else loss


def sanitize_split(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.dropna(subset=["text", "label"]).reset_index(drop=True)
    out["text"] = out["text"].astype(str).str.strip()
    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    out["label"] = out["label"].astype(str).str.strip().str.lower()
    out = out[out["label"].isin(LABEL_ORDER)].reset_index(drop=True)
    out["label_id"] = out["label"].map(LABEL_TO_ID).astype(int)
    out["final_lang"] = out.get("final_lang", pd.Series(["unknown"] * len(out))).fillna("unknown").astype(str)
    return out


def has_contrastive_cue(text: str) -> bool:
    text = str(text or "")
    lowered = text.lower()
    return any(term in lowered for term in EN_CONTRAST + MS_CONTRAST) or any(term in text for term in ZH_CONTRAST)


def split_into_clauses(text: str) -> list[str]:
    text = str(text or "").strip()
    if not text:
        return [""]
    parts = [part.strip() for part in CLAUSE_SPLIT_RE.split(text) if str(part).strip()]
    return parts or [text]


def encode_texts(texts: list[str], labels: list[int], tokenizer: AutoTokenizer, max_length: int) -> TextClassificationDataset:
    encodings = tokenizer(texts, truncation=True, padding=False, max_length=max_length)
    return TextClassificationDataset(encodings=encodings, labels=labels)


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
    }


def predict_logits(texts: list[str], tokenizer: AutoTokenizer, model: AutoModelForSequenceClassification, *, max_length: int, batch_size: int) -> np.ndarray:
    outputs: list[np.ndarray] = []
    device = model.device
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(batch, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits.detach().cpu().numpy()
        outputs.append(logits)
    return np.vstack(outputs)


def review_prediction_frame(source_df: pd.DataFrame, tokenizer: AutoTokenizer, model: AutoModelForSequenceClassification, *, max_length: int, batch_size: int) -> pd.DataFrame:
    logits = predict_logits(source_df["text"].tolist(), tokenizer, model, max_length=max_length, batch_size=batch_size)
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    pred_ids = probs.argmax(axis=1)
    output = source_df.copy().reset_index(drop=True)
    output["true_label"] = output["label"].astype(str)
    output["pred_label"] = [ID_TO_LABEL[int(pred_id)] for pred_id in pred_ids]
    output["pred_id"] = pred_ids
    output["prob_neg"] = probs[:, 0]
    output["prob_neu"] = probs[:, 1]
    output["prob_pos"] = probs[:, 2]
    output["confidence"] = probs.max(axis=1)
    return output


def clause_prediction_frame(source_df: pd.DataFrame, tokenizer: AutoTokenizer, model: AutoModelForSequenceClassification, *, max_length: int, batch_size: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, row in source_df.iterrows():
        clauses = split_into_clauses(str(row["text"]))
        clause_logits = predict_logits(clauses, tokenizer, model, max_length=max_length, batch_size=batch_size)
        mean_logits = clause_logits.mean(axis=0)
        probs = torch.softmax(torch.tensor(mean_logits), dim=-1).numpy()
        pred_id = int(np.argmax(probs))
        rows.append(
            {
                "review_id": row.get("review_id"),
                "text": row["text"],
                "label": row["label"],
                "final_lang": row["final_lang"],
                "true_label": row["label"],
                "pred_label": ID_TO_LABEL[pred_id],
                "pred_id": pred_id,
                "prob_neg": float(probs[0]),
                "prob_neu": float(probs[1]),
                "prob_pos": float(probs[2]),
                "confidence": float(np.max(probs)),
            }
        )
    return pd.DataFrame(rows)


def contrast_blend_frame(review_df: pd.DataFrame, clause_df: pd.DataFrame, *, review_weight: float, clause_weight: float) -> pd.DataFrame:
    merged = review_df[["review_id", "text", "label", "final_lang", "true_label", "prob_neg", "prob_neu", "prob_pos"]].copy()
    merged = merged.rename(columns={"prob_neg": "review_prob_neg", "prob_neu": "review_prob_neu", "prob_pos": "review_prob_pos"})
    merged["clause_prob_neg"] = clause_df["prob_neg"].to_numpy()
    merged["clause_prob_neu"] = clause_df["prob_neu"].to_numpy()
    merged["clause_prob_pos"] = clause_df["prob_pos"].to_numpy()
    merged["contrastive_blend_applied"] = merged["text"].map(has_contrastive_cue)

    final_probs: list[np.ndarray] = []
    for _, row in merged.iterrows():
        review_probs = np.array([row["review_prob_neg"], row["review_prob_neu"], row["review_prob_pos"]], dtype=float)
        clause_probs = np.array([row["clause_prob_neg"], row["clause_prob_neu"], row["clause_prob_pos"]], dtype=float)
        probs = review_weight * review_probs + clause_weight * clause_probs if row["contrastive_blend_applied"] else review_probs
        final_probs.append(probs)

    final = np.vstack(final_probs)
    pred_ids = final.argmax(axis=1)
    merged["pred_id"] = pred_ids
    merged["pred_label"] = [ID_TO_LABEL[int(pred_id)] for pred_id in pred_ids]
    merged["prob_neg"] = final[:, 0]
    merged["prob_neu"] = final[:, 1]
    merged["prob_pos"] = final[:, 2]
    merged["confidence"] = final.max(axis=1)
    return merged[
        [
            "review_id",
            "text",
            "label",
            "final_lang",
            "true_label",
            "pred_label",
            "pred_id",
            "prob_neg",
            "prob_neu",
            "prob_pos",
            "confidence",
            "contrastive_blend_applied",
        ]
    ]


def metrics_payload(pred_df: pd.DataFrame) -> dict[str, object]:
    return {
        "accuracy": float(accuracy_score(pred_df["true_label"], pred_df["pred_label"])),
        "macro_f1": float(f1_score(pred_df["true_label"], pred_df["pred_label"], average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(pred_df["true_label"], pred_df["pred_label"], average="weighted", zero_division=0)),
        "report": classification_report(
            pred_df["true_label"],
            pred_df["pred_label"],
            labels=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        ),
    }


def by_language_metrics(pred_df: pd.DataFrame, model_name: str, split_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for lang, lang_df in pred_df.groupby("final_lang", dropna=False):
        report = classification_report(
            lang_df["true_label"],
            lang_df["pred_label"],
            labels=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        )
        rows.append(
            {
                "Model_Variant": model_name,
                "Split": split_name,
                "Language": str(lang),
                "Support": int(len(lang_df)),
                "Accuracy": float(accuracy_score(lang_df["true_label"], lang_df["pred_label"])),
                "Macro_F1": float(f1_score(lang_df["true_label"], lang_df["pred_label"], average="macro", zero_division=0)),
                "Weighted_F1": float(f1_score(lang_df["true_label"], lang_df["pred_label"], average="weighted", zero_division=0)),
                "Neutral_F1": float(report.get("neu", {}).get("f1-score", 0.0)),
            }
        )
    return rows


def build_figure(summary_df: pd.DataFrame, output_path: Path) -> None:
    test_df = summary_df.copy()
    metrics = ["Test_Accuracy", "Test_Macro_F1", "Test_Neutral_F1"]
    labels = ["Accuracy", "Macro-F1", "Neutral F1"]
    x = np.arange(len(metrics))
    width = 0.18

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#1d4ed8", "#0f766e", "#dc2626", "#7c3aed"]
    for idx, (_, row) in enumerate(test_df.iterrows()):
        offsets = x + (idx - 1.5) * width
        values = [float(row[col]) for col in metrics]
        ax.bar(offsets, values, width=width, label=row["Model_Variant"], color=colors[idx % len(colors)])
        for item, value in zip(offsets, values):
            ax.text(item, value + 0.006, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Score")
    ax.set_title("Selected mBERT Backbone: Exact Enhancement Study on Held-out Test Set")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary_md(summary_df: pd.DataFrame, by_language_df: pd.DataFrame, manifest: dict[str, object], output_path: Path) -> None:
    def as_pipe_table(df: pd.DataFrame) -> str:
        columns = [str(col) for col in df.columns.tolist()]
        header = "| " + " | ".join(columns) + " |"
        separator = "| " + " | ".join(["---"] * len(columns)) + " |"
        rows = []
        for _, row in df.iterrows():
            rows.append("| " + " | ".join(str(row[col]) for col in df.columns) + " |")
        return "\n".join([header, separator, *rows])

    lines = [
        "# Selected Backbone Exact Study",
        "",
        "This study is rerun directly from the current repository checkpoint and data split.",
        "",
        "## Summary Table",
        "",
        as_pipe_table(summary_df),
        "",
        "## Test by Language",
        "",
        as_pipe_table(by_language_df[by_language_df["Split"].eq("Test")]),
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(manifest, ensure_ascii=False, indent=2),
        "```",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_loaded_model(
    model_dir: Path,
    run_name: str,
    display_name: str,
    *,
    config: ExactStudyConfig,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, object]:
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    if torch.cuda.is_available():
        model.to("cuda")

    val_review = review_prediction_frame(val_df, tokenizer, model, max_length=config.max_length, batch_size=config.eval_batch_size)
    test_review = review_prediction_frame(test_df, tokenizer, model, max_length=config.max_length, batch_size=config.eval_batch_size)
    val_clause = clause_prediction_frame(val_df, tokenizer, model, max_length=config.max_length, batch_size=config.eval_batch_size)
    test_clause = clause_prediction_frame(test_df, tokenizer, model, max_length=config.max_length, batch_size=config.eval_batch_size)
    val_contrast = contrast_blend_frame(
        val_review,
        val_clause,
        review_weight=config.review_blend_weight,
        clause_weight=config.clause_blend_weight,
    )
    test_contrast = contrast_blend_frame(
        test_review,
        test_clause,
        review_weight=config.review_blend_weight,
        clause_weight=config.clause_blend_weight,
    )

    run_dir = STUDY_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    val_review.to_csv(run_dir / "val_review_predictions.csv", index=False, encoding="utf-8-sig")
    test_review.to_csv(run_dir / "test_review_predictions.csv", index=False, encoding="utf-8-sig")
    val_contrast.to_csv(run_dir / "val_contrast_predictions.csv", index=False, encoding="utf-8-sig")
    test_contrast.to_csv(run_dir / "test_contrast_predictions.csv", index=False, encoding="utf-8-sig")

    review_metrics = {"validation": metrics_payload(val_review), "test": metrics_payload(test_review)}
    contrast_metrics = {"validation": metrics_payload(val_contrast), "test": metrics_payload(test_contrast)}
    (run_dir / "review_metrics.json").write_text(json.dumps(review_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "contrast_metrics.json").write_text(json.dumps(contrast_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "display_name": display_name,
        "run_name": run_name,
        "val_review": val_review,
        "test_review": test_review,
        "val_contrast": val_contrast,
        "test_contrast": test_contrast,
        "review_metrics": review_metrics,
        "contrast_metrics": contrast_metrics,
    }


def train_focal_continuation(
    *,
    config: ExactStudyConfig,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, object]:
    run_dir = STUDY_DIR / "selected_backbone_focal"
    checkpoints_dir = run_dir / "checkpoints"
    model_out_dir = run_dir / "model"
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(MBERT_TRAINED_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MBERT_TRAINED_MODEL_DIR)

    train_dataset = encode_texts(train_df["text"].tolist(), train_df["label_id"].tolist(), tokenizer, config.max_length)
    val_dataset = encode_texts(val_df["text"].tolist(), val_df["label_id"].tolist(), tokenizer, config.max_length)

    args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=config.logging_steps,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.num_train_epochs,
        weight_decay=config.weight_decay,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=config.seed,
        eval_accumulation_steps=4,
        overwrite_output_dir=True,
    )

    alpha = torch.tensor(
        [config.focal_alpha_neg, config.focal_alpha_neu, config.focal_alpha_pos],
        dtype=torch.float32,
    )
    trainer = FocalTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        alpha=alpha,
        gamma=config.focal_gamma,
    )
    trainer.train()
    trainer.save_model(str(model_out_dir))
    tokenizer.save_pretrained(str(model_out_dir))

    return evaluate_loaded_model(
        model_out_dir,
        "selected_backbone_focal",
        "Selected backbone mBERT + exact FocalLoss",
        config=config,
        val_df=val_df,
        test_df=test_df,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(SPEC)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--num-train-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--review-blend-weight", type=float, default=0.4)
    parser.add_argument("--clause-blend-weight", type=float, default=0.6)
    args = parser.parse_args(argv)

    print_spec(SPEC)
    if args.describe:
        return 0

    if abs((args.review_blend_weight + args.clause_blend_weight) - 1.0) > 1e-6:
        raise ValueError("review_blend_weight + clause_blend_weight must equal 1.0")

    config = ExactStudyConfig(
        seed=args.seed,
        max_length=args.max_length,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        train_batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        review_blend_weight=args.review_blend_weight,
        clause_blend_weight=args.clause_blend_weight,
    )
    set_seed(config.seed)
    STUDY_DIR.mkdir(parents=True, exist_ok=True)

    train_df = sanitize_split(pd.read_csv(PROCESSED_TRAIN_CSV))
    val_df = sanitize_split(pd.read_csv(PROCESSED_VAL_CSV))
    test_df = sanitize_split(pd.read_csv(PROCESSED_TEST_CSV))

    plain_result = evaluate_loaded_model(
        MBERT_TRAINED_MODEL_DIR,
        "selected_backbone_plain",
        "Selected backbone plain mBERT",
        config=config,
        val_df=val_df,
        test_df=test_df,
    )
    focal_result = train_focal_continuation(config=config, train_df=train_df, val_df=val_df, test_df=test_df)

    summary_rows: list[dict[str, object]] = []
    by_language_rows: list[dict[str, object]] = []
    for result in [plain_result, focal_result]:
        name = result["display_name"]
        review_val = result["review_metrics"]["validation"]
        review_test = result["review_metrics"]["test"]
        contrast_val = result["contrast_metrics"]["validation"]
        contrast_test = result["contrast_metrics"]["test"]
        summary_rows.append(
            {
                "Model_Variant": f"{name} (review-level)",
                "Val_Accuracy": review_val["accuracy"],
                "Val_Macro_F1": review_val["macro_f1"],
                "Val_Weighted_F1": review_val["weighted_f1"],
                "Val_Neutral_F1": review_val["report"]["neu"]["f1-score"],
                "Test_Accuracy": review_test["accuracy"],
                "Test_Macro_F1": review_test["macro_f1"],
                "Test_Weighted_F1": review_test["weighted_f1"],
                "Test_Neutral_F1": review_test["report"]["neu"]["f1-score"],
            }
        )
        summary_rows.append(
            {
                "Model_Variant": f"{name} + exact ContrastBlend",
                "Val_Accuracy": contrast_val["accuracy"],
                "Val_Macro_F1": contrast_val["macro_f1"],
                "Val_Weighted_F1": contrast_val["weighted_f1"],
                "Val_Neutral_F1": contrast_val["report"]["neu"]["f1-score"],
                "Test_Accuracy": contrast_test["accuracy"],
                "Test_Macro_F1": contrast_test["macro_f1"],
                "Test_Weighted_F1": contrast_test["weighted_f1"],
                "Test_Neutral_F1": contrast_test["report"]["neu"]["f1-score"],
            }
        )
        by_language_rows.extend(by_language_metrics(result["test_review"], f"{name} (review-level)", "Test"))
        by_language_rows.extend(by_language_metrics(result["test_contrast"], f"{name} + exact ContrastBlend", "Test"))

    summary_df = pd.DataFrame(summary_rows)
    by_language_df = pd.DataFrame(by_language_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    by_language_df.to_csv(BY_LANGUAGE_CSV, index=False, encoding="utf-8-sig")
    build_figure(summary_df, FIGURE_PNG)

    manifest = {
        "config": asdict(config),
        "model_dir": str(MBERT_TRAINED_MODEL_DIR),
        "splits": {
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
        },
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary_md(summary_df, by_language_df, manifest, SUMMARY_MD)

    print(f"Saved exact summary CSV: {SUMMARY_CSV}")
    print(f"Saved exact by-language CSV: {BY_LANGUAGE_CSV}")
    print(f"Saved exact summary markdown: {SUMMARY_MD}")
    print(f"Saved exact figure: {FIGURE_PNG}")
    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
