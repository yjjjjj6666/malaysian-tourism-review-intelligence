from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MBERT_TRAINED_MODEL_DIR, RESULTS_DIR, XLMR_TRAINED_MODEL_DIR
from pipelines.common import PipelineSpec, build_parser, print_spec


SENTIMENT_ORDER = ["neg", "neu", "pos"]
SENTIMENT_TO_ID = {label: idx for idx, label in enumerate(SENTIMENT_ORDER)}
SENTIMENT_ID_TO_LABEL = {idx: label for label, idx in SENTIMENT_TO_ID.items()}
COMPLAINT_ORDER = ["general_opinion", "complaint", "unresolved_or_escalated"]
COMPLAINT_TO_ID = {label: idx for idx, label in enumerate(COMPLAINT_ORDER)}
COMPLAINT_ID_TO_LABEL = {idx: label for label, idx in COMPLAINT_TO_ID.items()}
THEME_ORDER = [
    "Booking / Refund / Reservation problems",
    "Customer support / Complaint handling problems",
    "Service quality / Staff attitude problems",
    "Technical / App / Payment problems",
    "Scam / Fake listing / Trust problems",
    "Pricing / Hidden charge / Overpricing problems",
    "Food quality / Dining problems",
    "Cleanliness / Environment / Facility problems",
    "Outlier / Mixed",
]
THEME_TO_ID = {label: idx for idx, label in enumerate(THEME_ORDER)}
THEME_ID_TO_LABEL = {idx: label for label, idx in THEME_TO_ID.items()}
LANG_ORDER = ["en", "zh", "ms", "mixed", "unknown"]
LANG_TO_ID = {label: idx for idx, label in enumerate(LANG_ORDER)}
PROBABILITY_COLUMNS = ["prob_neg", "prob_neu", "prob_pos"]
COMPLAINT_METADATA_COLUMNS = [
    "review_id",
    "complaint_state",
    "complaint_score",
    "unresolved_score",
    "escalation_score",
    "broad_theme",
    "topic_confidence",
]
NEUTRAL_BIAS_GRID = np.arange(-0.30, 0.61, 0.02)
_COMPLAINT_METADATA_CACHE: pd.DataFrame | None = None


SPEC = PipelineSpec(
    name="47_run_lams_backbone_study",
    description="Run a backbone-agnostic LAMS ablation study that supports mBERT and XLM-R checkpoints.",
    notebook_sections=(
        "Backbone-agnostic LAMS study",
        "Plain backbone reference, LA-Focal, complaint-state multi-task, and full LAMS comparison",
    ),
    inputs=(),
    outputs=(),
)

ANNOTATION_DIR = RESULTS_DIR / "annotation_packs"
DEFAULT_THEME_GOLD_PACK = ANNOTATION_DIR / "theme_routing_supervised_annotation_pack.csv"
DEFAULT_COMPLAINT_GOLD_PACK = ANNOTATION_DIR / "complaint_state_supervised_annotation_pack.csv"


def candidate_split_paths(split_name: str) -> list[Path]:
    return [
        RESULTS_DIR / "colab_lams_selected_backbone_pack_2026-04-19_v2" / f"{split_name}.csv",
        RESULTS_DIR / "colab_lams_selected_backbone_pack_2026-04-19" / f"{split_name}.csv",
        PROJECT_ROOT / "data" / "processed" / f"{split_name}.csv",
    ]


def resolve_default_split(split_name: str) -> Path:
    for path in candidate_split_paths(split_name):
        if path.exists():
            return path
    raise FileNotFoundError(f"No default {split_name}.csv path found.")


def normalize_review_id(value: object) -> str:
    text = str(value or "").strip()
    if text.endswith(".0"):
        numeric = text[:-2]
        if numeric.isdigit():
            return numeric
    return text


def complaint_metadata_paths() -> list[Path]:
    return [
        RESULTS_DIR / "upgrade_app_reviews_enriched.csv",
        PROJECT_ROOT / "data" / "processed" / "complaint_state_predictions.csv",
    ]


def load_complaint_metadata() -> pd.DataFrame:
    global _COMPLAINT_METADATA_CACHE
    if _COMPLAINT_METADATA_CACHE is not None:
        return _COMPLAINT_METADATA_CACHE

    for path in complaint_metadata_paths():
        if not path.exists():
            continue
        metadata = pd.read_csv(path, usecols=lambda name: name in COMPLAINT_METADATA_COLUMNS)
        if not {"review_id", "complaint_state"}.issubset(metadata.columns):
            continue
        metadata = metadata[[column for column in COMPLAINT_METADATA_COLUMNS if column in metadata.columns]].copy()
        metadata = metadata.dropna(subset=["review_id"]).drop_duplicates(subset=["review_id"])
        for score_col in ["complaint_score", "unresolved_score", "escalation_score"]:
            if score_col not in metadata.columns:
                metadata[score_col] = np.nan
            metadata[score_col] = pd.to_numeric(metadata[score_col], errors="coerce")
        _COMPLAINT_METADATA_CACHE = metadata.reset_index(drop=True)
        return _COMPLAINT_METADATA_CACHE

    _COMPLAINT_METADATA_CACHE = pd.DataFrame(columns=COMPLAINT_METADATA_COLUMNS)
    return _COMPLAINT_METADATA_CACHE


def merge_complaint_metadata(df: pd.DataFrame) -> pd.DataFrame:
    if "review_id" not in df.columns:
        return df
    needs_merge = any(column not in df.columns for column in ["complaint_state", "complaint_score", "unresolved_score", "escalation_score"])
    if not needs_merge:
        return df

    metadata = load_complaint_metadata()
    if metadata.empty:
        return df

    out = df.merge(metadata, on="review_id", how="left", suffixes=("", "_meta"))
    for column in ["complaint_state", "complaint_score", "unresolved_score", "escalation_score"]:
        meta_column = f"{column}_meta"
        if meta_column not in out.columns:
            continue
        if column in out.columns:
            out[column] = out[column].combine_first(out[meta_column])
        else:
            out[column] = out[meta_column]
        out = out.drop(columns=[meta_column])
    return out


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


def normalize_theme(value: object) -> str:
    text = str(value or "").strip()
    if not text or text.lower() == "nan":
        return ""
    canonical_map = {item.lower(): item for item in THEME_ORDER}
    return canonical_map.get(text.lower(), text)


def complaint_aux_confidence(
    state: str,
    complaint_score: float | None,
    unresolved_score: float | None,
    escalation_score: float | None,
) -> float:
    complaint_value = float(complaint_score) if complaint_score is not None and not math.isnan(float(complaint_score)) else 0.0
    unresolved_value = float(unresolved_score) if unresolved_score is not None and not math.isnan(float(unresolved_score)) else 0.0
    escalation_value = float(escalation_score) if escalation_score is not None and not math.isnan(float(escalation_score)) else 0.0

    if state == "complaint":
        raw_confidence = complaint_value
    elif state == "unresolved_or_escalated":
        raw_confidence = max(unresolved_value, escalation_value)
    elif state == "general_opinion":
        raw_confidence = 1.0 - min(max(complaint_value, 0.0), 1.0)
    else:
        raw_confidence = 0.0
    return float(np.clip(raw_confidence, 0.05, 1.0))


def theme_aux_confidence(theme: str, topic_confidence: float | None) -> float:
    if not theme:
        return 0.0
    if topic_confidence is None:
        return 0.35
    try:
        value = float(topic_confidence)
    except (TypeError, ValueError):
        return 0.35
    if math.isnan(value):
        return 0.35
    return float(np.clip(value, 0.05, 1.0))


def sanitize_split(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = merge_complaint_metadata(out)
    out = out.dropna(subset=["text", "label"]).reset_index(drop=True)
    out["text"] = out["text"].astype(str).str.strip()
    out = out[out["text"].str.len() > 0].reset_index(drop=True)
    out["label"] = out["label"].astype(str).str.strip().str.lower()
    out = out[out["label"].isin(SENTIMENT_ORDER)].reset_index(drop=True)
    out["label_id"] = out["label"].map(SENTIMENT_TO_ID).astype(int)
    out["final_lang"] = out.get("final_lang", pd.Series(["unknown"] * len(out))).map(normalize_lang)
    out["lang_id"] = out["final_lang"].map(LANG_TO_ID).fillna(LANG_TO_ID["unknown"]).astype(int)
    out["complaint_state"] = out.get("complaint_state", pd.Series([""] * len(out))).fillna("").astype(str)
    for score_col in ["complaint_score", "unresolved_score", "escalation_score"]:
        out[score_col] = pd.to_numeric(out.get(score_col, pd.Series([np.nan] * len(out))), errors="coerce")
    out["complaint_label"] = out["complaint_state"].map(COMPLAINT_TO_ID).fillna(-100).astype(int)
    out["complaint_confidence"] = out.apply(
        lambda row: complaint_aux_confidence(
            str(row["complaint_state"]),
            row["complaint_score"],
            row["unresolved_score"],
            row["escalation_score"],
        )
        if int(row["complaint_label"]) != -100
        else 0.0,
        axis=1,
    )
    out["broad_theme"] = out.get("broad_theme", pd.Series([""] * len(out))).map(normalize_theme)
    out["topic_confidence"] = pd.to_numeric(out.get("topic_confidence", pd.Series([np.nan] * len(out))), errors="coerce")
    out["theme_label"] = out["broad_theme"].map(THEME_TO_ID).fillna(-100).astype(int)
    out["theme_confidence"] = out.apply(
        lambda row: theme_aux_confidence(str(row["broad_theme"]), row["topic_confidence"]) if int(row["theme_label"]) != -100 else 0.0,
        axis=1,
    )
    out["review_id_key"] = out.get("review_id", pd.Series([""] * len(out))).map(normalize_review_id)
    return out.reset_index(drop=True)


def load_gold_theme_annotations(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["review_id_key", "gold_broad_theme", "annotation_status", "annotator_id"])
    gold = pd.read_csv(path, encoding="utf-8-sig")
    gold["review_id_key"] = gold.get("review_id", pd.Series([""] * len(gold))).map(normalize_review_id)
    gold["gold_broad_theme"] = gold.get("gold_broad_theme", "").fillna("").astype(str).str.strip().map(normalize_theme)
    gold["annotation_status"] = gold.get("annotation_status", "").fillna("").astype(str).str.strip().str.lower()
    gold["annotator_id"] = gold.get("annotator_id", "").fillna("").astype(str).str.strip()
    gold = gold[(gold["review_id_key"] != "") & (gold["gold_broad_theme"].isin(THEME_ORDER))].copy()
    gold = gold.drop_duplicates(subset=["review_id_key"])
    return gold.reset_index(drop=True)


def load_gold_complaint_annotations(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["review_id_key", "gold_complaint_state", "annotation_status", "annotator_id"])
    gold = pd.read_csv(path, encoding="utf-8-sig")
    gold["review_id_key"] = gold.get("review_id", pd.Series([""] * len(gold))).map(normalize_review_id)
    gold["gold_complaint_state"] = gold.get("gold_complaint_state", "").fillna("").astype(str).str.strip()
    gold["annotation_status"] = gold.get("annotation_status", "").fillna("").astype(str).str.strip().str.lower()
    gold["annotator_id"] = gold.get("annotator_id", "").fillna("").astype(str).str.strip()
    gold = gold[(gold["review_id_key"] != "") & (gold["gold_complaint_state"].isin(COMPLAINT_ORDER))].copy()
    gold = gold.drop_duplicates(subset=["review_id_key"])
    return gold.reset_index(drop=True)


def slice_gold_by_split(split_df: pd.DataFrame, gold_df: pd.DataFrame) -> pd.DataFrame:
    if gold_df.empty:
        return gold_df.copy()
    review_ids = set(split_df.get("review_id_key", pd.Series([""] * len(split_df))).astype(str))
    return gold_df[gold_df["review_id_key"].astype(str).isin(review_ids)].reset_index(drop=True)


def apply_gold_supervision(
    split_df: pd.DataFrame,
    *,
    complaint_gold_df: pd.DataFrame,
    theme_gold_df: pd.DataFrame,
    weak_weight: float,
) -> pd.DataFrame:
    out = split_df.copy()
    out["review_id_key"] = out.get("review_id_key", out.get("review_id", pd.Series([""] * len(out)))).map(normalize_review_id)
    if not complaint_gold_df.empty:
        out = out.merge(complaint_gold_df[["review_id_key", "gold_complaint_state"]], on="review_id_key", how="left")
    else:
        out["gold_complaint_state"] = ""
    if not theme_gold_df.empty:
        out = out.merge(theme_gold_df[["review_id_key", "gold_broad_theme"]], on="review_id_key", how="left")
    else:
        out["gold_broad_theme"] = ""

    out["complaint_supervision_source"] = np.where(out["complaint_label"] != -100, "weak", "none")
    complaint_gold_mask = out["gold_complaint_state"].isin(COMPLAINT_ORDER)
    out.loc[complaint_gold_mask, "complaint_state"] = out.loc[complaint_gold_mask, "gold_complaint_state"]
    out.loc[complaint_gold_mask, "complaint_label"] = out.loc[complaint_gold_mask, "gold_complaint_state"].map(COMPLAINT_TO_ID).astype(int)
    out.loc[complaint_gold_mask, "complaint_confidence"] = 1.0
    weak_complaint_mask = (~complaint_gold_mask) & (out["complaint_label"] != -100)
    out.loc[weak_complaint_mask, "complaint_confidence"] = (
        pd.to_numeric(out.loc[weak_complaint_mask, "complaint_confidence"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=weak_weight)
    )
    out.loc[weak_complaint_mask & (out["complaint_confidence"] <= 0.0), "complaint_confidence"] = weak_weight
    out.loc[complaint_gold_mask, "complaint_supervision_source"] = "gold"

    out["theme_supervision_source"] = np.where(out["theme_label"] != -100, "weak", "none")
    theme_gold_mask = out["gold_broad_theme"].isin(THEME_ORDER)
    out.loc[theme_gold_mask, "broad_theme"] = out.loc[theme_gold_mask, "gold_broad_theme"]
    out.loc[theme_gold_mask, "theme_label"] = out.loc[theme_gold_mask, "gold_broad_theme"].map(THEME_TO_ID).astype(int)
    out.loc[theme_gold_mask, "theme_confidence"] = 1.0
    weak_theme_mask = (~theme_gold_mask) & (out["theme_label"] != -100)
    out.loc[weak_theme_mask, "theme_confidence"] = (
        pd.to_numeric(out.loc[weak_theme_mask, "theme_confidence"], errors="coerce").fillna(0.0).clip(lower=0.0, upper=weak_weight)
    )
    out.loc[weak_theme_mask & (out["theme_confidence"] <= 0.0), "theme_confidence"] = weak_weight
    out.loc[theme_gold_mask, "theme_supervision_source"] = "gold"
    return out.reset_index(drop=True)


def gold_supervision_summary(split_df: pd.DataFrame) -> dict[str, int]:
    complaint_source = split_df.get("complaint_supervision_source", pd.Series(["none"] * len(split_df))).astype(str)
    theme_source = split_df.get("theme_supervision_source", pd.Series(["none"] * len(split_df))).astype(str)
    return {
        "complaint_gold_rows": int((complaint_source == "gold").sum()),
        "complaint_weak_rows": int((complaint_source == "weak").sum()),
        "theme_gold_rows": int((theme_source == "gold").sum()),
        "theme_weak_rows": int((theme_source == "weak").sum()),
    }


def safe_metric_value(value: float | int | None) -> float:
    if value is None:
        return -1.0
    numeric = float(value)
    if math.isnan(numeric):
        return -1.0
    return numeric


def compute_gold_subset_metrics(
    pred_df: pd.DataFrame,
    *,
    complaint_gold_df: pd.DataFrame,
    theme_gold_df: pd.DataFrame,
) -> dict[str, float | int | None]:
    output: dict[str, float | int | None] = {
        "gold_complaint_accuracy": None,
        "gold_complaint_macro_f1": None,
        "gold_complaint_support": 0,
        "gold_theme_accuracy": None,
        "gold_theme_macro_f1": None,
        "gold_theme_support": 0,
    }
    pred = pred_df.copy()
    pred["review_id_key"] = pred.get("review_id", pd.Series([""] * len(pred))).map(normalize_review_id)
    if not complaint_gold_df.empty:
        complaint_eval = pred.merge(complaint_gold_df[["review_id_key", "gold_complaint_state"]], on="review_id_key", how="inner")
        if not complaint_eval.empty:
            gold_true = complaint_eval["gold_complaint_state"].map(COMPLAINT_TO_ID).astype(int).to_numpy()
            gold_pred = complaint_eval["pred_complaint_id"].astype(int).to_numpy()
            output["gold_complaint_accuracy"] = float(accuracy_score(gold_true, gold_pred))
            output["gold_complaint_macro_f1"] = float(f1_score(gold_true, gold_pred, average="macro", zero_division=0))
            output["gold_complaint_support"] = int(len(complaint_eval))
    if not theme_gold_df.empty:
        theme_eval = pred.merge(theme_gold_df[["review_id_key", "gold_broad_theme"]], on="review_id_key", how="inner")
        if not theme_eval.empty:
            gold_true = theme_eval["gold_broad_theme"].map(THEME_TO_ID).astype(int).to_numpy()
            gold_pred = theme_eval["pred_theme_id"].astype(int).to_numpy()
            output["gold_theme_accuracy"] = float(accuracy_score(gold_true, gold_pred))
            output["gold_theme_macro_f1"] = float(f1_score(gold_true, gold_pred, average="macro", zero_division=0))
            output["gold_theme_support"] = int(len(theme_eval))
    return output


def build_gold_selection_key(val_metrics: dict[str, float], gold_metrics: dict[str, float | int | None]) -> tuple[float, float, float, float, float]:
    return (
        float(val_metrics["macro_f1"]),
        safe_metric_value(gold_metrics.get("gold_theme_macro_f1")),
        safe_metric_value(gold_metrics.get("gold_complaint_macro_f1")),
        float(val_metrics["neutral_f1"]),
        float(val_metrics["accuracy"]),
    )


class JointDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int):
        self.df = df.reset_index(drop=True).copy()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.df.iloc[idx]
        encoded = self.tokenizer(str(row["text"]), truncation=True, max_length=self.max_length, padding=False)
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": int(row["label_id"]),
            "complaint_labels": int(row["complaint_label"]),
            "theme_labels": int(row["theme_label"]),
            "lang_ids": int(row["lang_id"]),
            "complaint_weights": float(row.get("complaint_confidence", 1.0)) if int(row["complaint_label"]) != -100 else 0.0,
            "theme_weights": float(row.get("theme_confidence", 1.0)) if int(row["theme_label"]) != -100 else 0.0,
            "review_id": row.get("review_id"),
            "final_lang": str(row.get("final_lang", "unknown")),
            "text": str(row["text"]),
        }


class JointCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, object]]) -> dict[str, torch.Tensor | list[str]]:
        text_values = [item.pop("text") for item in features]
        review_ids = [item.pop("review_id") for item in features]
        final_langs = [item.pop("final_lang") for item in features]
        complaint_weights = torch.tensor([float(item.pop("complaint_weights")) for item in features], dtype=torch.float32)
        theme_weights = torch.tensor([float(item.pop("theme_weights")) for item in features], dtype=torch.float32)
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        batch["texts"] = text_values
        batch["review_ids"] = review_ids
        batch["final_langs"] = final_langs
        batch["complaint_weights"] = complaint_weights
        batch["theme_weights"] = theme_weights
        return batch


class LanguageAwareFocalLoss(nn.Module):
    def __init__(self, alpha_matrix: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("alpha_matrix", alpha_matrix)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, lang_ids: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        target_log_probs = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        alpha = self.alpha_matrix[lang_ids, labels]
        return (-alpha * ((1 - target_probs) ** self.gamma) * target_log_probs).mean()


class LinearSentimentHead(nn.Module):
    def __init__(self, input_dim: int, num_labels: int):
        super().__init__()
        self.classifier = nn.Linear(input_dim, num_labels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features)


class RobertaStyleSentimentHead(nn.Module):
    def __init__(self, input_dim: int, hidden_size: int, num_labels: int, dropout_prob: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout_prob)
        self.dense = nn.Linear(input_dim, hidden_size)
        self.out_proj = nn.Linear(hidden_size, num_labels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.dropout(features)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        return self.out_proj(x)


def init_linear_head(target: LinearSentimentHead, source_linear: nn.Linear) -> None:
    with torch.no_grad():
        target.classifier.weight.zero_()
        target.classifier.bias.zero_()
        target.classifier.weight[:, : source_linear.in_features].copy_(source_linear.weight)
        target.classifier.bias.copy_(source_linear.bias)


def init_roberta_style_head(target: RobertaStyleSentimentHead, source_head) -> None:
    with torch.no_grad():
        nn.init.xavier_uniform_(target.dense.weight)
        nn.init.zeros_(target.dense.bias)
        target.dense.weight[:, : source_head.dense.in_features].copy_(source_head.dense.weight)
        target.dense.bias.copy_(source_head.dense.bias)
        target.out_proj.weight.copy_(source_head.out_proj.weight)
        target.out_proj.bias.copy_(source_head.out_proj.bias)


class LanguageConditionedGate(nn.Module):
    def __init__(self, num_languages: int, lang_embed_dim: int, hidden_size: int):
        super().__init__()
        self.lang_embedding = nn.Embedding(num_languages, lang_embed_dim)
        self.scale_proj = nn.Linear(lang_embed_dim, hidden_size)
        self.shift_proj = nn.Linear(lang_embed_dim, hidden_size)
        nn.init.zeros_(self.scale_proj.weight)
        nn.init.zeros_(self.scale_proj.bias)
        nn.init.zeros_(self.shift_proj.weight)
        nn.init.zeros_(self.shift_proj.bias)

    def forward(self, features: torch.Tensor, lang_ids: torch.Tensor) -> torch.Tensor:
        lang_repr = self.lang_embedding(lang_ids)
        scale = torch.tanh(self.scale_proj(lang_repr))
        shift = self.shift_proj(lang_repr)
        return features * (1.0 + (0.10 * scale)) + (0.10 * shift)


def detect_head_style(base_model) -> str:
    classifier = getattr(base_model, "classifier", None)
    if classifier is None:
        raise ValueError("Unsupported checkpoint: missing classifier head.")
    if hasattr(classifier, "dense") and hasattr(classifier, "out_proj"):
        return "roberta"
    if hasattr(classifier, "weight") and hasattr(classifier, "bias"):
        return "linear"
    raise ValueError(f"Unsupported classifier head type: {type(classifier)!r}")


class GenericLAMSForJointClassification(nn.Module):
    def __init__(self, model_path: Path, *, lang_conditioning: str, lang_embed_dim: int):
        super().__init__()
        base = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.config = base.config
        self.model_type = str(base.config.model_type)
        self.head_style = detect_head_style(base)
        self.encoder = getattr(base, base.base_model_prefix)

        hidden_size = int(base.config.hidden_size)
        self.lang_conditioning = lang_conditioning
        feature_dim = hidden_size + (lang_embed_dim if lang_conditioning == "concat" else 0)

        classifier_dropout = getattr(base.config, "classifier_dropout", None)
        hidden_dropout = getattr(base.config, "hidden_dropout_prob", 0.1)
        dropout_prob = float(classifier_dropout if classifier_dropout is not None else hidden_dropout)

        self.lang_embedding = nn.Embedding(len(LANG_ORDER), lang_embed_dim) if lang_conditioning == "concat" else None
        self.lang_gate = LanguageConditionedGate(len(LANG_ORDER), lang_embed_dim, hidden_size) if lang_conditioning == "gate" else None
        self.complaint_dropout = nn.Dropout(dropout_prob)

        if self.head_style == "roberta":
            self.sentiment_head = RobertaStyleSentimentHead(feature_dim, hidden_size, len(SENTIMENT_ORDER), dropout_prob)
            init_roberta_style_head(self.sentiment_head, base.classifier)
            self.sentiment_dropout = None
        else:
            self.sentiment_head = LinearSentimentHead(feature_dim, len(SENTIMENT_ORDER))
            init_linear_head(self.sentiment_head, base.classifier)
            self.sentiment_dropout = nn.Dropout(dropout_prob)

        self.complaint_head = nn.Linear(feature_dim, len(COMPLAINT_ORDER))
        nn.init.xavier_uniform_(self.complaint_head.weight)
        nn.init.zeros_(self.complaint_head.bias)
        self.theme_head = nn.Linear(feature_dim, len(THEME_ORDER))
        nn.init.xavier_uniform_(self.theme_head.weight)
        nn.init.zeros_(self.theme_head.bias)

    def _extract_features(self, outputs) -> torch.Tensor:
        if self.head_style == "roberta":
            return outputs.last_hidden_state[:, 0]
        pooler_output = getattr(outputs, "pooler_output", None)
        if pooler_output is not None:
            return pooler_output
        return outputs.last_hidden_state[:, 0]

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, lang_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        features = self._extract_features(outputs)
        if self.lang_conditioning == "concat" and self.lang_embedding is not None:
            features = torch.cat([features, self.lang_embedding(lang_ids)], dim=-1)
        elif self.lang_conditioning == "gate" and self.lang_gate is not None:
            features = self.lang_gate(features, lang_ids)

        if self.sentiment_dropout is not None:
            sentiment_logits = self.sentiment_head(self.sentiment_dropout(features))
        else:
            sentiment_logits = self.sentiment_head(features)
        complaint_logits = self.complaint_head(self.complaint_dropout(features))
        theme_logits = self.theme_head(self.complaint_dropout(features))
        return sentiment_logits, complaint_logits, theme_logits


def compute_sentiment_metrics(labels: np.ndarray | list[int], preds: np.ndarray | list[int]) -> dict[str, float]:
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "neutral_f1": float(
            f1_score((labels == SENTIMENT_TO_ID["neu"]).astype(int), (preds == SENTIMENT_TO_ID["neu"]).astype(int), zero_division=0)
        ),
    }


def evaluate_joint_model(
    model: GenericLAMSForJointClassification,
    data_loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], pd.DataFrame, dict[str, float | int | None]]:
    model.eval()
    sent_preds: list[int] = []
    sent_labels: list[int] = []
    complaint_preds: list[int] = []
    complaint_labels: list[int] = []
    complaint_preds_all: list[int] = []
    complaint_labels_all: list[int] = []
    theme_preds: list[int] = []
    theme_labels: list[int] = []
    theme_preds_all: list[int] = []
    theme_labels_all: list[int] = []
    texts: list[str] = []
    review_ids: list[object] = []
    final_langs: list[str] = []
    probability_batches: list[np.ndarray] = []

    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            lang_ids = batch["lang_ids"].to(device)
            sent_logits, complaint_logits, theme_logits = model(input_ids=input_ids, attention_mask=attention_mask, lang_ids=lang_ids)
            sent_probs = torch.softmax(sent_logits, dim=-1).cpu().numpy()
            sent_preds.extend(sent_logits.argmax(dim=-1).cpu().tolist())
            sent_labels.extend(batch["labels"].tolist())
            complaint_pred_batch = complaint_logits.argmax(dim=-1).cpu().tolist()
            complaint_label_batch = batch["complaint_labels"].tolist()
            complaint_preds_all.extend(complaint_pred_batch)
            complaint_labels_all.extend(complaint_label_batch)
            theme_pred_batch = theme_logits.argmax(dim=-1).cpu().tolist()
            theme_label_batch = batch["theme_labels"].tolist()
            theme_preds_all.extend(theme_pred_batch)
            theme_labels_all.extend(theme_label_batch)
            texts.extend(batch["texts"])
            review_ids.extend(batch["review_ids"])
            final_langs.extend(batch["final_langs"])
            probability_batches.append(sent_probs)
            valid = batch["complaint_labels"] != -100
            if valid.any():
                complaint_preds.extend(complaint_logits.argmax(dim=-1).cpu()[valid].tolist())
                complaint_labels.extend(batch["complaint_labels"][valid].tolist())
            valid_theme = batch["theme_labels"] != -100
            if valid_theme.any():
                theme_preds.extend(theme_logits.argmax(dim=-1).cpu()[valid_theme].tolist())
                theme_labels.extend(batch["theme_labels"][valid_theme].tolist())

    metrics = compute_sentiment_metrics(sent_labels, sent_preds)
    complaint_macro = float(f1_score(complaint_labels, complaint_preds, average="macro", zero_division=0)) if complaint_labels else None
    theme_macro = float(f1_score(theme_labels, theme_preds, average="macro", zero_division=0)) if theme_labels else None
    probabilities = np.vstack(probability_batches) if probability_batches else np.zeros((0, len(SENTIMENT_ORDER)))
    pred_df = pd.DataFrame(
        {
            "review_id": review_ids,
            "text": texts,
            "final_lang": final_langs,
            "true_label": [SENTIMENT_ID_TO_LABEL[int(x)] for x in sent_labels],
            "pred_label": [SENTIMENT_ID_TO_LABEL[int(x)] for x in sent_preds],
            "true_id": sent_labels,
            "pred_id": sent_preds,
            "true_complaint_state": [COMPLAINT_ID_TO_LABEL[int(x)] if int(x) != -100 else "" for x in complaint_labels_all],
            "pred_complaint_state": [COMPLAINT_ID_TO_LABEL[int(x)] for x in complaint_preds_all],
            "true_complaint_id": complaint_labels_all,
            "pred_complaint_id": complaint_preds_all,
            "true_broad_theme": [THEME_ID_TO_LABEL[int(x)] if int(x) != -100 else "" for x in theme_labels_all],
            "pred_broad_theme": [THEME_ID_TO_LABEL[int(x)] for x in theme_preds_all],
            "true_theme_id": theme_labels_all,
            "pred_theme_id": theme_preds_all,
            "prob_neg": probabilities[:, 0],
            "prob_neu": probabilities[:, 1],
            "prob_pos": probabilities[:, 2],
        }
    )
    aux_metrics: dict[str, float | int | None] = {
        "complaint_macro_f1": complaint_macro,
        "complaint_support": int(len(complaint_labels)),
        "theme_macro_f1": theme_macro,
        "theme_support": int(len(theme_labels)),
    }
    return metrics, pred_df, aux_metrics


def evaluate_reference_model(model_path: Path, source_df: pd.DataFrame, *, max_length: int, batch_size: int, device: torch.device) -> tuple[dict[str, float], pd.DataFrame]:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    texts = source_df["text"].astype(str).tolist()
    all_logits: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(batch_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            logits = model(**encoded).logits.cpu().numpy()
        all_logits.append(logits)

    logits = np.vstack(all_logits)
    probabilities = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    preds = np.argmax(logits, axis=1)
    labels = source_df["label_id"].tolist()
    metrics = compute_sentiment_metrics(labels, preds)
    pred_df = source_df[[column for column in ["review_id", "text", "label", "final_lang"] if column in source_df.columns]].copy().reset_index(drop=True)
    pred_df["true_label"] = source_df["label"].tolist()
    pred_df["pred_label"] = [SENTIMENT_ID_TO_LABEL[int(x)] for x in preds]
    pred_df["true_id"] = labels
    pred_df["pred_id"] = preds.tolist()
    pred_df["prob_neg"] = probabilities[:, 0]
    pred_df["prob_neu"] = probabilities[:, 1]
    pred_df["prob_pos"] = probabilities[:, 2]
    return metrics, pred_df


def apply_neutral_bias(pred_df: pd.DataFrame, neutral_bias: float) -> pd.DataFrame:
    scores = np.log(np.clip(pred_df[PROBABILITY_COLUMNS].to_numpy(dtype=float), 1e-12, 1.0))
    scores[:, SENTIMENT_TO_ID["neu"]] += float(neutral_bias)
    pred_ids = scores.argmax(axis=1)
    output = pred_df.copy()
    output["pred_id"] = pred_ids
    output["pred_label"] = [SENTIMENT_ID_TO_LABEL[int(idx)] for idx in pred_ids]
    output["neutral_bias"] = float(neutral_bias)
    return output


def search_best_neutral_bias(val_pred_df: pd.DataFrame) -> tuple[float, dict[str, float]]:
    y_true = val_pred_df["true_id"].to_numpy()
    best_bias = 0.0
    best_metrics = compute_sentiment_metrics(y_true, val_pred_df["pred_id"].to_numpy())
    best_key = (
        best_metrics["macro_f1"],
        best_metrics["neutral_f1"],
        best_metrics["accuracy"],
        -abs(best_bias),
    )
    for bias in NEUTRAL_BIAS_GRID:
        calibrated = apply_neutral_bias(val_pred_df, float(bias))
        metrics = compute_sentiment_metrics(y_true, calibrated["pred_id"].to_numpy())
        key = (
            metrics["macro_f1"],
            metrics["neutral_f1"],
            metrics["accuracy"],
            -abs(float(bias)),
        )
        if key > best_key:
            best_key = key
            best_bias = float(bias)
            best_metrics = metrics
    return best_bias, best_metrics


def per_language_metrics(source_df: pd.DataFrame, pred_df: pd.DataFrame, model_name: str, split_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    work = source_df[["final_lang", "label_id"]].copy().reset_index(drop=True)
    work["pred_id"] = pred_df["pred_id"].to_numpy()
    for lang, subset in work.groupby("final_lang"):
        metrics = compute_sentiment_metrics(subset["label_id"].to_numpy(), subset["pred_id"].to_numpy())
        rows.append(
            {
                "Model_Variant": model_name,
                "Split": split_name,
                "Language": lang,
                "Support": int(len(subset)),
                "Accuracy": metrics["accuracy"],
                "Macro_F1": metrics["macro_f1"],
                "Weighted_F1": metrics["weighted_f1"],
                "Neutral_F1": metrics["neutral_f1"],
            }
        )
    return rows


def paired_bootstrap_delta(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, *, n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    macro_deltas: list[float] = []
    neutral_deltas: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        pa = pred_a[idx]
        pb = pred_b[idx]
        macro_deltas.append(f1_score(yt, pb, average="macro", zero_division=0) - f1_score(yt, pa, average="macro", zero_division=0))
        neutral_deltas.append(
            f1_score((yt == SENTIMENT_TO_ID["neu"]).astype(int), (pb == SENTIMENT_TO_ID["neu"]).astype(int), zero_division=0)
            - f1_score((yt == SENTIMENT_TO_ID["neu"]).astype(int), (pa == SENTIMENT_TO_ID["neu"]).astype(int), zero_division=0)
        )
    macro = np.asarray(macro_deltas)
    neutral = np.asarray(neutral_deltas)
    return {
        "macro_delta_mean": float(macro.mean()),
        "macro_delta_ci_low": float(np.quantile(macro, 0.025)),
        "macro_delta_ci_high": float(np.quantile(macro, 0.975)),
        "macro_delta_prob_positive": float((macro > 0).mean()),
        "neutral_delta_mean": float(neutral.mean()),
        "neutral_delta_ci_low": float(np.quantile(neutral, 0.025)),
        "neutral_delta_ci_high": float(np.quantile(neutral, 0.975)),
        "neutral_delta_prob_positive": float((neutral > 0).mean()),
    }


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float | int]:
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    p_value = 1.0 if n == 0 else float(min(1.0, 2 * binomtest(min(b, c), n, 0.5).pvalue))
    return {
        "b_plain_correct_model_wrong": b,
        "c_plain_wrong_model_correct": c,
        "n_discordant": n,
        "p_value": p_value,
    }


def build_alpha_matrix(train_df: pd.DataFrame) -> torch.Tensor:
    counts = (
        train_df.groupby(["final_lang", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=LANG_ORDER, columns=SENTIMENT_ORDER, fill_value=0)
    )
    counts_smooth = counts + 1
    alpha_matrix = 1.0 - counts_smooth.div(counts_smooth.sum(axis=1), axis=0)
    return torch.tensor(alpha_matrix.to_numpy(), dtype=torch.float32)


def build_figure(summary_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics = ["Test_Accuracy", "Test_Macro_F1", "Test_Neutral_F1"]
    titles = ["Test Accuracy", "Test Macro-F1", "Test Neutral F1"]
    color_map = plt.get_cmap("tab10")
    colors = [color_map(idx % 10) for idx in range(len(summary_df))]

    for ax, metric, title in zip(axes, metrics, titles):
        ax.bar(summary_df["Model_Variant"], summary_df[metric], color=colors)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylim(0, 1.02)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_readme(output_dir: Path) -> None:
    readme = output_dir / "README_RESULTS.txt"
    readme.write_text(
        "\n".join(
            [
                "Please send these files back to Codex after the run:",
                f"- {output_dir.name}/lams_summary.csv",
                f"- {output_dir.name}/lams_by_language.csv",
                f"- {output_dir.name}/lams_comparison.png",
                f"- {output_dir.name}/lams_significance_summary.json",
                f"- {output_dir.name}/lams_manifest.json",
                "- every selected_backbone_* folder under the output directory, especially each folder's review_metrics.json and test_predictions.csv",
            ]
        ),
        encoding="utf-8",
    )


@dataclass(frozen=True)
class RunConfig:
    backbone: str
    backbone_label: str
    suite: str
    model_dir: str
    train_path: str
    val_path: str
    test_path: str
    output_dir: str
    seed: int
    max_length: int
    batch_size: int
    grad_accum_steps: int
    num_epochs: int
    learning_rate: float
    weight_decay: float
    complaint_lambda: float
    theme_lambda: float
    lang_embed_dim: int
    patience: int
    la_gamma: float
    gold_theme_pack: str
    gold_complaint_pack: str
    gold_refine_epochs: int
    gold_refine_learning_rate: float
    gold_refine_patience: int
    gold_refine_weak_weight: float


def train_variant(
    *,
    model_path: Path,
    output_dir: Path,
    display_name: str,
    run_name: str,
    lang_conditioning: str,
    use_la_focal: bool,
    use_complaint_multitask: bool,
    use_theme_multitask: bool,
    use_confidence_weighted_aux: bool,
    tokenizer,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    alpha_tensor: torch.Tensor,
    device: torch.device,
    config: RunConfig,
) -> dict[str, object]:
    train_dataset = JointDataset(train_df, tokenizer, config.max_length)
    val_dataset = JointDataset(val_df, tokenizer, config.max_length)
    test_dataset = JointDataset(test_df, tokenizer, config.max_length)
    collator = JointCollator(tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collator)

    model = GenericLAMSForJointClassification(model_path, lang_conditioning=lang_conditioning, lang_embed_dim=config.lang_embed_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = math.ceil(len(train_loader) / config.grad_accum_steps) * config.num_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(0.1 * total_steps)), total_steps)
    focal_loss = LanguageAwareFocalLoss(alpha_tensor.to(device), gamma=config.la_gamma)
    ce_loss = nn.CrossEntropyLoss()
    complaint_aux_loss = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    theme_aux_loss = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_state = None
    best_history: list[dict[str, float | int | None]] = []
    best_history_snapshot: list[dict[str, float | int | None]] = []
    best_val_macro = -1.0
    patience_left = config.patience

    for epoch in range(config.num_epochs):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            complaint_labels = batch["complaint_labels"].to(device)
            theme_labels = batch["theme_labels"].to(device)
            lang_ids = batch["lang_ids"].to(device)
            complaint_weights = batch["complaint_weights"].to(device)
            theme_weights = batch["theme_weights"].to(device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                sent_logits, complaint_logits, theme_logits = model(input_ids=input_ids, attention_mask=attention_mask, lang_ids=lang_ids)
                sent_loss = focal_loss(sent_logits, labels, lang_ids) if use_la_focal else ce_loss(sent_logits, labels)
                total_loss = sent_loss
                if use_complaint_multitask:
                    aux_vector = complaint_aux_loss(complaint_logits, complaint_labels)
                    valid_aux = complaint_labels != -100
                    if valid_aux.any():
                        if use_confidence_weighted_aux:
                            weight_sum = complaint_weights[valid_aux].sum().clamp(min=1e-6)
                            aux_component = (aux_vector[valid_aux] * complaint_weights[valid_aux]).sum() / weight_sum
                        else:
                            aux_component = aux_vector[valid_aux].mean()
                        total_loss = total_loss + (config.complaint_lambda * aux_component)
                if use_theme_multitask:
                    theme_vector = theme_aux_loss(theme_logits, theme_labels)
                    valid_theme = theme_labels != -100
                    if valid_theme.any():
                        if use_confidence_weighted_aux:
                            weight_sum = theme_weights[valid_theme].sum().clamp(min=1e-6)
                            theme_component = (theme_vector[valid_theme] * theme_weights[valid_theme]).sum() / weight_sum
                        else:
                            theme_component = theme_vector[valid_theme].mean()
                        total_loss = total_loss + (config.theme_lambda * theme_component)
                total_loss = total_loss / config.grad_accum_steps
            scaler.scale(total_loss).backward()
            running_loss += float(total_loss.item()) * config.grad_accum_steps
            if step % config.grad_accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        val_metrics, _, val_aux_metrics = evaluate_joint_model(model, val_loader, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": running_loss / max(1, len(train_loader)),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_neutral_f1": val_metrics["neutral_f1"],
            "val_complaint_macro_f1": val_aux_metrics["complaint_macro_f1"],
            "val_theme_macro_f1": val_aux_metrics["theme_macro_f1"],
        }
        best_history.append(record)
        print(display_name, "epoch", epoch + 1, record)
        if val_metrics["macro_f1"] > best_val_macro:
            best_val_macro = val_metrics["macro_f1"]
            patience_left = config.patience
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_history_snapshot = list(best_history)
        else:
            patience_left -= 1
            if patience_left < 0:
                break

    if best_state is None:
        raise RuntimeError(f"No best state captured for {display_name}")
    model.load_state_dict(best_state)

    val_metrics, val_pred_df, val_aux_metrics = evaluate_joint_model(model, val_loader, device)
    test_metrics, test_pred_df, test_aux_metrics = evaluate_joint_model(model, test_loader, device)

    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "history.json").write_text(json.dumps(best_history_snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "review_metrics.json").write_text(
        json.dumps(
            {
                "display_name": display_name,
                "variant": run_name,
                "val": val_metrics,
                "test": test_metrics,
                "val_complaint_macro_f1": val_aux_metrics["complaint_macro_f1"],
                "test_complaint_macro_f1": test_aux_metrics["complaint_macro_f1"],
                "val_theme_macro_f1": val_aux_metrics["theme_macro_f1"],
                "test_theme_macro_f1": test_aux_metrics["theme_macro_f1"],
                "val_complaint_support": val_aux_metrics["complaint_support"],
                "test_complaint_support": test_aux_metrics["complaint_support"],
                "val_theme_support": val_aux_metrics["theme_support"],
                "test_theme_support": test_aux_metrics["theme_support"],
                "complaint_lambda": config.complaint_lambda if use_complaint_multitask else 0.0,
                "theme_lambda": config.theme_lambda if use_theme_multitask else 0.0,
                "lang_conditioning": lang_conditioning,
                "use_la_focal": use_la_focal,
                "use_complaint_multitask": use_complaint_multitask,
                "use_theme_multitask": use_theme_multitask,
                "use_confidence_weighted_aux": use_confidence_weighted_aux,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    val_pred_df.to_csv(run_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
    test_pred_df.to_csv(run_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    by_language_rows = per_language_metrics(val_df, val_pred_df, display_name, "Validation") + per_language_metrics(test_df, test_pred_df, display_name, "Test")
    return {
        "display_name": display_name,
        "run_name": run_name,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_aux_metrics": val_aux_metrics,
        "test_aux_metrics": test_aux_metrics,
        "val_pred_df": val_pred_df,
        "test_pred_df": test_pred_df,
        "by_language_rows": by_language_rows,
        "best_state": best_state,
    }


def train_variant_with_gold_refine(
    *,
    model_path: Path,
    output_dir: Path,
    display_name: str,
    run_name: str,
    lang_conditioning: str,
    use_la_focal: bool,
    use_complaint_multitask: bool,
    use_theme_multitask: bool,
    tokenizer,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    alpha_tensor: torch.Tensor,
    device: torch.device,
    config: RunConfig,
    complaint_gold_train_df: pd.DataFrame,
    complaint_gold_val_df: pd.DataFrame,
    complaint_gold_test_df: pd.DataFrame,
    theme_gold_train_df: pd.DataFrame,
    theme_gold_val_df: pd.DataFrame,
    theme_gold_test_df: pd.DataFrame,
) -> dict[str, object]:
    weak_train_dataset = JointDataset(train_df, tokenizer, config.max_length)
    weak_val_dataset = JointDataset(val_df, tokenizer, config.max_length)
    weak_test_dataset = JointDataset(test_df, tokenizer, config.max_length)
    collator = JointCollator(tokenizer)
    weak_train_loader = DataLoader(weak_train_dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collator)
    weak_val_loader = DataLoader(weak_val_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collator)
    weak_test_loader = DataLoader(weak_test_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collator)

    model = GenericLAMSForJointClassification(model_path, lang_conditioning=lang_conditioning, lang_embed_dim=config.lang_embed_dim).to(device)
    focal_loss = LanguageAwareFocalLoss(alpha_tensor.to(device), gamma=config.la_gamma)
    ce_loss = nn.CrossEntropyLoss()
    complaint_aux_loss = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    theme_aux_loss = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = math.ceil(len(weak_train_loader) / config.grad_accum_steps) * config.num_epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(0.1 * total_steps)), total_steps)

    weak_best_state = None
    weak_best_history: list[dict[str, float | int | None | str]] = []
    weak_best_history_snapshot: list[dict[str, float | int | None | str]] = []
    weak_best_val_macro = -1.0
    patience_left = config.patience

    for epoch in range(config.num_epochs):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        for step, batch in enumerate(weak_train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            complaint_labels = batch["complaint_labels"].to(device)
            theme_labels = batch["theme_labels"].to(device)
            lang_ids = batch["lang_ids"].to(device)
            complaint_weights = batch["complaint_weights"].to(device)
            theme_weights = batch["theme_weights"].to(device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                sent_logits, complaint_logits, theme_logits = model(input_ids=input_ids, attention_mask=attention_mask, lang_ids=lang_ids)
                sent_loss = focal_loss(sent_logits, labels, lang_ids) if use_la_focal else ce_loss(sent_logits, labels)
                total_loss = sent_loss
                if use_complaint_multitask:
                    aux_vector = complaint_aux_loss(complaint_logits, complaint_labels)
                    valid_aux = complaint_labels != -100
                    if valid_aux.any():
                        weight_sum = complaint_weights[valid_aux].sum().clamp(min=1e-6)
                        aux_component = (aux_vector[valid_aux] * complaint_weights[valid_aux]).sum() / weight_sum
                        total_loss = total_loss + (config.complaint_lambda * aux_component)
                if use_theme_multitask:
                    theme_vector = theme_aux_loss(theme_logits, theme_labels)
                    valid_theme = theme_labels != -100
                    if valid_theme.any():
                        weight_sum = theme_weights[valid_theme].sum().clamp(min=1e-6)
                        theme_component = (theme_vector[valid_theme] * theme_weights[valid_theme]).sum() / weight_sum
                        total_loss = total_loss + (config.theme_lambda * theme_component)
                total_loss = total_loss / config.grad_accum_steps
            scaler.scale(total_loss).backward()
            running_loss += float(total_loss.item()) * config.grad_accum_steps
            if step % config.grad_accum_steps == 0 or step == len(weak_train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        val_metrics, _, val_aux_metrics = evaluate_joint_model(model, weak_val_loader, device)
        record = {
            "stage": "weak_pretrain",
            "epoch": epoch + 1,
            "train_loss": running_loss / max(1, len(weak_train_loader)),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_neutral_f1": val_metrics["neutral_f1"],
            "val_complaint_macro_f1": val_aux_metrics["complaint_macro_f1"],
            "val_theme_macro_f1": val_aux_metrics["theme_macro_f1"],
        }
        weak_best_history.append(record)
        print(display_name, "weak_pretrain epoch", epoch + 1, record)
        if val_metrics["macro_f1"] > weak_best_val_macro:
            weak_best_val_macro = val_metrics["macro_f1"]
            patience_left = config.patience
            weak_best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            weak_best_history_snapshot = list(weak_best_history)
        else:
            patience_left -= 1
            if patience_left < 0:
                break

    if weak_best_state is None:
        raise RuntimeError(f"No weak-pretrain checkpoint captured for {display_name}")

    refined_train_df = apply_gold_supervision(
        train_df,
        complaint_gold_df=complaint_gold_train_df,
        theme_gold_df=theme_gold_train_df,
        weak_weight=config.gold_refine_weak_weight,
    )
    refined_val_df = apply_gold_supervision(
        val_df,
        complaint_gold_df=complaint_gold_val_df,
        theme_gold_df=theme_gold_val_df,
        weak_weight=config.gold_refine_weak_weight,
    )
    refined_train_dataset = JointDataset(refined_train_df, tokenizer, config.max_length)
    refined_train_loader = DataLoader(refined_train_dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collator)

    model.load_state_dict(weak_best_state)
    refine_optimizer = torch.optim.AdamW(model.parameters(), lr=config.gold_refine_learning_rate, weight_decay=config.weight_decay)
    refine_total_steps = math.ceil(len(refined_train_loader) / config.grad_accum_steps) * config.gold_refine_epochs
    refine_scheduler = get_linear_schedule_with_warmup(refine_optimizer, max(1, int(0.1 * refine_total_steps)), refine_total_steps)

    best_state = {key: value.detach().cpu().clone() for key, value in weak_best_state.items()}
    best_history_snapshot = list(weak_best_history_snapshot)
    best_selection_key = (-1.0, -1.0, -1.0, -1.0, -1.0)
    patience_left = config.gold_refine_patience

    for epoch in range(config.gold_refine_epochs):
        model.train()
        refine_optimizer.zero_grad()
        running_loss = 0.0
        for step, batch in enumerate(refined_train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            complaint_labels = batch["complaint_labels"].to(device)
            theme_labels = batch["theme_labels"].to(device)
            lang_ids = batch["lang_ids"].to(device)
            complaint_weights = batch["complaint_weights"].to(device)
            theme_weights = batch["theme_weights"].to(device)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                sent_logits, complaint_logits, theme_logits = model(input_ids=input_ids, attention_mask=attention_mask, lang_ids=lang_ids)
                sent_loss = focal_loss(sent_logits, labels, lang_ids) if use_la_focal else ce_loss(sent_logits, labels)
                total_loss = sent_loss
                if use_complaint_multitask:
                    aux_vector = complaint_aux_loss(complaint_logits, complaint_labels)
                    valid_aux = complaint_labels != -100
                    if valid_aux.any():
                        weight_sum = complaint_weights[valid_aux].sum().clamp(min=1e-6)
                        aux_component = (aux_vector[valid_aux] * complaint_weights[valid_aux]).sum() / weight_sum
                        total_loss = total_loss + (config.complaint_lambda * aux_component)
                if use_theme_multitask:
                    theme_vector = theme_aux_loss(theme_logits, theme_labels)
                    valid_theme = theme_labels != -100
                    if valid_theme.any():
                        weight_sum = theme_weights[valid_theme].sum().clamp(min=1e-6)
                        theme_component = (theme_vector[valid_theme] * theme_weights[valid_theme]).sum() / weight_sum
                        total_loss = total_loss + (config.theme_lambda * theme_component)
                total_loss = total_loss / config.grad_accum_steps
            scaler.scale(total_loss).backward()
            running_loss += float(total_loss.item()) * config.grad_accum_steps
            if step % config.grad_accum_steps == 0 or step == len(refined_train_loader):
                scaler.step(refine_optimizer)
                scaler.update()
                refine_optimizer.zero_grad()
                refine_scheduler.step()

        val_metrics, val_pred_df, val_aux_metrics = evaluate_joint_model(model, weak_val_loader, device)
        val_gold_metrics = compute_gold_subset_metrics(
            val_pred_df,
            complaint_gold_df=complaint_gold_val_df,
            theme_gold_df=theme_gold_val_df,
        )
        record = {
            "stage": "gold_refine",
            "epoch": epoch + 1,
            "train_loss": running_loss / max(1, len(refined_train_loader)),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_neutral_f1": val_metrics["neutral_f1"],
            "val_complaint_macro_f1": val_aux_metrics["complaint_macro_f1"],
            "val_theme_macro_f1": val_aux_metrics["theme_macro_f1"],
            "gold_val_complaint_macro_f1": val_gold_metrics["gold_complaint_macro_f1"],
            "gold_val_theme_macro_f1": val_gold_metrics["gold_theme_macro_f1"],
        }
        weak_best_history_snapshot.append(record)
        print(display_name, "gold_refine epoch", epoch + 1, record)
        selection_key = build_gold_selection_key(val_metrics, val_gold_metrics)
        if selection_key > best_selection_key:
            best_selection_key = selection_key
            patience_left = config.gold_refine_patience
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_history_snapshot = list(weak_best_history_snapshot)
        else:
            patience_left -= 1
            if patience_left < 0:
                break

    model.load_state_dict(best_state)

    val_metrics, val_pred_df, val_aux_metrics = evaluate_joint_model(model, weak_val_loader, device)
    test_metrics, test_pred_df, test_aux_metrics = evaluate_joint_model(model, weak_test_loader, device)
    val_gold_metrics = compute_gold_subset_metrics(
        val_pred_df,
        complaint_gold_df=complaint_gold_val_df,
        theme_gold_df=theme_gold_val_df,
    )
    test_gold_metrics = compute_gold_subset_metrics(
        test_pred_df,
        complaint_gold_df=complaint_gold_test_df,
        theme_gold_df=theme_gold_test_df,
    )

    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "history.json").write_text(json.dumps(best_history_snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "gold_alignment.json").write_text(
        json.dumps(
            {
                "train": gold_supervision_summary(refined_train_df),
                "val": gold_supervision_summary(refined_val_df),
                "test_gold_rows": {
                    "complaint_gold_rows": int(len(complaint_gold_test_df)),
                    "theme_gold_rows": int(len(theme_gold_test_df)),
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_dir / "review_metrics.json").write_text(
        json.dumps(
            {
                "display_name": display_name,
                "variant": run_name,
                "val": val_metrics,
                "test": test_metrics,
                "val_complaint_macro_f1": val_aux_metrics["complaint_macro_f1"],
                "test_complaint_macro_f1": test_aux_metrics["complaint_macro_f1"],
                "val_theme_macro_f1": val_aux_metrics["theme_macro_f1"],
                "test_theme_macro_f1": test_aux_metrics["theme_macro_f1"],
                "gold_val_subset": val_gold_metrics,
                "gold_test_subset": test_gold_metrics,
                "complaint_lambda": config.complaint_lambda if use_complaint_multitask else 0.0,
                "theme_lambda": config.theme_lambda if use_theme_multitask else 0.0,
                "lang_conditioning": lang_conditioning,
                "use_la_focal": use_la_focal,
                "use_complaint_multitask": use_complaint_multitask,
                "use_theme_multitask": use_theme_multitask,
                "gold_refine_epochs": config.gold_refine_epochs,
                "gold_refine_learning_rate": config.gold_refine_learning_rate,
                "gold_refine_weak_weight": config.gold_refine_weak_weight,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    val_pred_df.to_csv(run_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
    test_pred_df.to_csv(run_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    by_language_rows = per_language_metrics(val_df, val_pred_df, display_name, "Validation") + per_language_metrics(test_df, test_pred_df, display_name, "Test")
    return {
        "display_name": display_name,
        "run_name": run_name,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_aux_metrics": val_aux_metrics,
        "test_aux_metrics": test_aux_metrics,
        "val_gold_metrics": val_gold_metrics,
        "test_gold_metrics": test_gold_metrics,
        "val_pred_df": val_pred_df,
        "test_pred_df": test_pred_df,
        "by_language_rows": by_language_rows,
        "best_state": best_state,
    }


def build_calibrated_variant(
    *,
    source_result: dict[str, object],
    output_dir: Path,
    display_name: str,
    run_name: str,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, object]:
    val_pred_df = source_result["val_pred_df"]
    test_pred_df = source_result["test_pred_df"]
    neutral_bias, tuned_val_metrics = search_best_neutral_bias(val_pred_df)
    calibrated_val = apply_neutral_bias(val_pred_df, neutral_bias)
    calibrated_test = apply_neutral_bias(test_pred_df, neutral_bias)
    val_metrics = compute_sentiment_metrics(calibrated_val["true_id"].to_numpy(), calibrated_val["pred_id"].to_numpy())
    test_metrics = compute_sentiment_metrics(calibrated_test["true_id"].to_numpy(), calibrated_test["pred_id"].to_numpy())
    source_val_aux_metrics = source_result.get("val_aux_metrics", {})
    source_test_aux_metrics = source_result.get("test_aux_metrics", {})

    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "history.json").write_text(
        json.dumps(
            [
                {
                    "source_run": source_result["run_name"],
                    "calibration": "neutral_bias_search",
                    "neutral_bias": neutral_bias,
                    "validation_metrics_after_calibration": tuned_val_metrics,
                }
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_dir / "review_metrics.json").write_text(
        json.dumps(
            {
                "display_name": display_name,
                "variant": run_name,
                "source_run": source_result["run_name"],
                "neutral_bias": neutral_bias,
                "val": val_metrics,
                "test": test_metrics,
                "val_complaint_macro_f1": source_val_aux_metrics.get("complaint_macro_f1"),
                "test_complaint_macro_f1": source_test_aux_metrics.get("complaint_macro_f1"),
                "val_theme_macro_f1": source_val_aux_metrics.get("theme_macro_f1"),
                "test_theme_macro_f1": source_test_aux_metrics.get("theme_macro_f1"),
                "val_complaint_support": source_val_aux_metrics.get("complaint_support"),
                "test_complaint_support": source_test_aux_metrics.get("complaint_support"),
                "val_theme_support": source_val_aux_metrics.get("theme_support"),
                "test_theme_support": source_test_aux_metrics.get("theme_support"),
                "calibration_objective": "validation_macro_f1_then_neutral_f1_then_accuracy",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (run_dir / "calibration.json").write_text(
        json.dumps(
            {
                "neutral_bias": neutral_bias,
                "bias_grid": [float(item) for item in NEUTRAL_BIAS_GRID.tolist()],
                "source_run": source_result["run_name"],
                "validation_metrics_after_calibration": tuned_val_metrics,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    calibrated_val.to_csv(run_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
    calibrated_test.to_csv(run_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    by_language_rows = per_language_metrics(val_df, calibrated_val, display_name, "Validation") + per_language_metrics(
        test_df, calibrated_test, display_name, "Test"
    )
    return {
        "display_name": display_name,
        "run_name": run_name,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_aux_metrics": source_val_aux_metrics,
        "test_aux_metrics": source_test_aux_metrics,
        "val_pred_df": calibrated_val,
        "test_pred_df": calibrated_test,
        "by_language_rows": by_language_rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser(SPEC)
    parser.add_argument("--backbone", choices=["mbert", "xlmr"], default="mbert")
    parser.add_argument("--suite", choices=["legacy", "routeb", "routec", "full"], default="full")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--val-path", type=Path, default=None)
    parser.add_argument("--test-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--num-epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--complaint-lambda", type=float, default=0.25)
    parser.add_argument("--theme-lambda", type=float, default=0.15)
    parser.add_argument("--lang-embed-dim", type=int, default=16)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--la-gamma", type=float, default=2.0)
    parser.add_argument("--gold-theme-pack", type=Path, default=DEFAULT_THEME_GOLD_PACK)
    parser.add_argument("--gold-complaint-pack", type=Path, default=DEFAULT_COMPLAINT_GOLD_PACK)
    parser.add_argument(
        "--only-run-names",
        nargs="+",
        default=None,
        help="Optional subset of variant run_name values to execute within the selected suite.",
    )
    parser.add_argument("--gold-refine-epochs", type=int, default=2)
    parser.add_argument("--gold-refine-learning-rate", type=float, default=5e-6)
    parser.add_argument("--gold-refine-patience", type=int, default=1)
    parser.add_argument("--gold-refine-weak-weight", type=float, default=0.15)
    args = parser.parse_args(argv)

    print_spec(SPEC)
    if args.describe:
        return 0

    model_dir = args.model_dir or (MBERT_TRAINED_MODEL_DIR if args.backbone == "mbert" else XLMR_TRAINED_MODEL_DIR)
    train_path = args.train_path or resolve_default_split("train")
    val_path = args.val_path or resolve_default_split("val")
    test_path = args.test_path or resolve_default_split("test")
    output_dir = args.output_dir or (RESULTS_DIR / f"lams_{args.backbone}_study")
    output_dir.mkdir(parents=True, exist_ok=True)

    backbone_label = "mBERT" if args.backbone == "mbert" else "XLM-R"
    config = RunConfig(
        backbone=args.backbone,
        backbone_label=backbone_label,
        suite=args.suite,
        model_dir=str(model_dir),
        train_path=str(train_path),
        val_path=str(val_path),
        test_path=str(test_path),
        output_dir=str(output_dir),
        seed=args.seed,
        max_length=args.max_length,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        complaint_lambda=args.complaint_lambda,
        theme_lambda=args.theme_lambda,
        lang_embed_dim=args.lang_embed_dim,
        patience=args.patience,
        la_gamma=args.la_gamma,
        gold_theme_pack=str(args.gold_theme_pack),
        gold_complaint_pack=str(args.gold_complaint_pack),
        gold_refine_epochs=args.gold_refine_epochs,
        gold_refine_learning_rate=args.gold_refine_learning_rate,
        gold_refine_patience=args.gold_refine_patience,
        gold_refine_weak_weight=args.gold_refine_weak_weight,
    )

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("MODEL_DIR =", model_dir)
    print("TRAIN_PATH =", train_path)
    print("VAL_PATH =", val_path)
    print("TEST_PATH =", test_path)
    print("OUTPUT_DIR =", output_dir)
    print("cuda available =", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu =", torch.cuda.get_device_name(0))

    train_df = sanitize_split(pd.read_csv(train_path))
    val_df = sanitize_split(pd.read_csv(val_path))
    test_df = sanitize_split(pd.read_csv(test_path))
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        print(f"\n### {name}")
        print("rows =", len(df))
        print("sentiment distribution =", df["label"].value_counts().to_dict())
        print("language distribution =", df["final_lang"].value_counts().to_dict())
        print("complaint supervision available =", int((df["complaint_label"] != -100).sum()), "/", len(df))
        print("theme supervision available =", int((df["theme_label"] != -100).sum()), "/", len(df))

    complaint_gold_train_df = pd.DataFrame(columns=["review_id_key", "gold_complaint_state"])
    complaint_gold_val_df = pd.DataFrame(columns=["review_id_key", "gold_complaint_state"])
    complaint_gold_test_df = pd.DataFrame(columns=["review_id_key", "gold_complaint_state"])
    theme_gold_train_df = pd.DataFrame(columns=["review_id_key", "gold_broad_theme"])
    theme_gold_val_df = pd.DataFrame(columns=["review_id_key", "gold_broad_theme"])
    theme_gold_test_df = pd.DataFrame(columns=["review_id_key", "gold_broad_theme"])
    if args.suite == "routec":
        if not args.gold_theme_pack.exists():
            raise FileNotFoundError(f"Missing gold theme pack: {args.gold_theme_pack}")
        if not args.gold_complaint_pack.exists():
            raise FileNotFoundError(f"Missing gold complaint pack: {args.gold_complaint_pack}")
        theme_gold_all = load_gold_theme_annotations(args.gold_theme_pack)
        complaint_gold_all = load_gold_complaint_annotations(args.gold_complaint_pack)
        theme_gold_train_df = slice_gold_by_split(train_df, theme_gold_all)
        theme_gold_val_df = slice_gold_by_split(val_df, theme_gold_all)
        theme_gold_test_df = slice_gold_by_split(test_df, theme_gold_all)
        complaint_gold_train_df = slice_gold_by_split(train_df, complaint_gold_all)
        complaint_gold_val_df = slice_gold_by_split(val_df, complaint_gold_all)
        complaint_gold_test_df = slice_gold_by_split(test_df, complaint_gold_all)
        print("\nGold supervision overlap audit:")
        print(
            {
                "theme_train": int(len(theme_gold_train_df)),
                "theme_val": int(len(theme_gold_val_df)),
                "theme_test": int(len(theme_gold_test_df)),
                "complaint_train": int(len(complaint_gold_train_df)),
                "complaint_val": int(len(complaint_gold_val_df)),
                "complaint_test": int(len(complaint_gold_test_df)),
            }
        )

    if int((train_df["complaint_label"] != -100).sum()) == 0:
        raise ValueError(
            "No complaint_state supervision was found in the training split. Pass complaint-enriched train/val/test CSV files."
        )

    alpha_tensor = build_alpha_matrix(train_df)
    counts = (
        train_df.groupby(["final_lang", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=LANG_ORDER, columns=SENTIMENT_ORDER, fill_value=0)
    )
    print("\nLanguage-aware class counts:")
    print(counts)

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    ref_val_metrics, ref_val_preds = evaluate_reference_model(model_dir, val_df, max_length=config.max_length, batch_size=config.batch_size, device=device)
    ref_test_metrics, ref_test_preds = evaluate_reference_model(model_dir, test_df, max_length=config.max_length, batch_size=config.batch_size, device=device)

    plain_display = f"Selected backbone plain {backbone_label} (review-level)"
    plain_dir = output_dir / "selected_backbone_plain_reference"
    plain_dir.mkdir(parents=True, exist_ok=True)
    (plain_dir / "review_metrics.json").write_text(
        json.dumps({"display_name": plain_display, "val": ref_val_metrics, "test": ref_test_metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    ref_val_preds.to_csv(plain_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
    ref_test_preds.to_csv(plain_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    reference_rows = per_language_metrics(val_df, ref_val_preds, plain_display, "Validation") + per_language_metrics(test_df, ref_test_preds, plain_display, "Test")
    print("Reference test metrics", ref_test_metrics)

    legacy_variant_specs = [
        ("selected_backbone_la_focal", f"Selected backbone {backbone_label} + LA-Focal", "none", True, False, False, False),
        ("selected_backbone_multitask", f"Selected backbone {backbone_label} + Complaint-State Multi-Task", "none", False, True, False, False),
        (
            "selected_backbone_confweighted_multitask",
            f"Selected backbone {backbone_label} + Confidence-Weighted Complaint Multi-Task",
            "none",
            False,
            True,
            False,
            True,
        ),
        ("selected_backbone_lams", f"LAMS-{backbone_label} (LA-Focal + Multi-Task + LangEmbedding)", "concat", True, True, False, False),
    ]
    routeb_variant_specs = [
        (
            "selected_backbone_routeb_tritask",
            f"Route-B {backbone_label} Tri-Task LAMS (Sentiment + Complaint + Theme)",
            "concat",
            True,
            True,
            True,
            False,
        ),
        (
            "selected_backbone_routeb_langgate",
            f"Route-B {backbone_label} Tri-Task + LangGate",
            "gate",
            True,
            True,
            True,
            False,
        ),
        (
            "selected_backbone_routeb_langgate_conf",
            f"Route-B {backbone_label} Tri-Task + LangGate + Confidence",
            "gate",
            True,
            True,
            True,
            True,
        ),
    ]
    selected_run_names = set(args.only_run_names or [])

    def keep_specs(specs: list[tuple[str, str, str, bool, bool, bool, bool]]) -> list[tuple[str, str, str, bool, bool, bool, bool]]:
        if not selected_run_names:
            return specs
        return [spec for spec in specs if spec[0] in selected_run_names]

    results: list[dict[str, object]] = []
    if args.suite in {"legacy", "full"}:
        for run_name, display_name, lang_conditioning, use_la_focal, use_complaint_multitask, use_theme_multitask, use_confidence_weighted_aux in keep_specs(legacy_variant_specs):
            results.append(
                train_variant(
                    model_path=model_dir,
                    output_dir=output_dir,
                    display_name=display_name,
                    run_name=run_name,
                    lang_conditioning=lang_conditioning,
                    use_la_focal=use_la_focal,
                    use_complaint_multitask=use_complaint_multitask,
                    use_theme_multitask=use_theme_multitask,
                    use_confidence_weighted_aux=use_confidence_weighted_aux,
                    tokenizer=tokenizer,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    alpha_tensor=alpha_tensor,
                    device=device,
                    config=config,
                )
            )
    if args.suite in {"routeb", "full"}:
        routeb_specs_to_run = list(routeb_variant_specs)
        if args.suite == "routeb":
            routeb_specs_to_run = [
                ("selected_backbone_lams", f"LAMS-{backbone_label} (LA-Focal + Multi-Task + LangEmbedding)", "concat", True, True, False, False),
                *routeb_specs_to_run,
            ]
        for run_name, display_name, lang_conditioning, use_la_focal, use_complaint_multitask, use_theme_multitask, use_confidence_weighted_aux in keep_specs(routeb_specs_to_run):
            results.append(
                train_variant(
                    model_path=model_dir,
                    output_dir=output_dir,
                    display_name=display_name,
                    run_name=run_name,
                    lang_conditioning=lang_conditioning,
                    use_la_focal=use_la_focal,
                    use_complaint_multitask=use_complaint_multitask,
                    use_theme_multitask=use_theme_multitask,
                    use_confidence_weighted_aux=use_confidence_weighted_aux,
                    tokenizer=tokenizer,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    alpha_tensor=alpha_tensor,
                    device=device,
                    config=config,
                )
            )
    if args.suite == "routec":
        results.append(
            train_variant(
                model_path=model_dir,
                output_dir=output_dir,
                display_name=f"Route-B {backbone_label} Tri-Task + LangGate",
                run_name="selected_backbone_routeb_langgate",
                lang_conditioning="gate",
                use_la_focal=True,
                use_complaint_multitask=True,
                use_theme_multitask=True,
                use_confidence_weighted_aux=False,
                tokenizer=tokenizer,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                alpha_tensor=alpha_tensor,
                device=device,
                config=config,
            )
        )
        routec_variant_specs = [
            (
                "selected_backbone_routec_tritask_goldrefine",
                f"Route-C {backbone_label} Tri-Task + Gold Refine",
                "concat",
            ),
            (
                "selected_backbone_routec_langgate_goldrefine",
                f"Route-C {backbone_label} Tri-Task + LangGate + Gold Refine",
                "gate",
            ),
        ]
        for run_name, display_name, lang_conditioning in routec_variant_specs:
            results.append(
                train_variant_with_gold_refine(
                    model_path=model_dir,
                    output_dir=output_dir,
                    display_name=display_name,
                    run_name=run_name,
                    lang_conditioning=lang_conditioning,
                    use_la_focal=True,
                    use_complaint_multitask=True,
                    use_theme_multitask=True,
                    tokenizer=tokenizer,
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    alpha_tensor=alpha_tensor,
                    device=device,
                    config=config,
                    complaint_gold_train_df=complaint_gold_train_df,
                    complaint_gold_val_df=complaint_gold_val_df,
                    complaint_gold_test_df=complaint_gold_test_df,
                    theme_gold_train_df=theme_gold_train_df,
                    theme_gold_val_df=theme_gold_val_df,
                    theme_gold_test_df=theme_gold_test_df,
                )
            )

    if any(item["run_name"] == "selected_backbone_confweighted_multitask" for item in results):
        confweighted_source = next(item for item in results if item["run_name"] == "selected_backbone_confweighted_multitask")
        calibrated_result = build_calibrated_variant(
            source_result=confweighted_source,
            output_dir=output_dir,
            display_name=f"Selected backbone {backbone_label} + Confidence-Weighted Multi-Task + Neutral Calibration",
            run_name="selected_backbone_confweighted_multitask_calibrated",
            val_df=val_df,
            test_df=test_df,
        )
        results.append(calibrated_result)

    if any(item["run_name"] == "selected_backbone_routec_langgate_goldrefine" for item in results):
        full_model = next(item for item in results if item["run_name"] == "selected_backbone_routec_langgate_goldrefine")
    elif any(item["run_name"] == "selected_backbone_routeb_langgate" for item in results):
        full_model = next(item for item in results if item["run_name"] == "selected_backbone_routeb_langgate")
    else:
        full_model = next(item for item in results if item["run_name"] == "selected_backbone_lams")
    significance = {
        "paired_bootstrap_vs_plain": paired_bootstrap_delta(
            ref_test_preds["true_id"].to_numpy(),
            ref_test_preds["pred_id"].to_numpy(),
            full_model["test_pred_df"]["pred_id"].to_numpy(),
            seed=config.seed,
        ),
        "mcnemar_exact_vs_plain": mcnemar_exact(
            ref_test_preds["true_id"].to_numpy(),
            ref_test_preds["pred_id"].to_numpy(),
            full_model["test_pred_df"]["pred_id"].to_numpy(),
        ),
        "all_variants_vs_plain": {
            item["run_name"]: {
                "display_name": item["display_name"],
                "paired_bootstrap_vs_plain": paired_bootstrap_delta(
                    ref_test_preds["true_id"].to_numpy(),
                    ref_test_preds["pred_id"].to_numpy(),
                    item["test_pred_df"]["pred_id"].to_numpy(),
                    seed=config.seed,
                ),
                "mcnemar_exact_vs_plain": mcnemar_exact(
                    ref_test_preds["true_id"].to_numpy(),
                    ref_test_preds["pred_id"].to_numpy(),
                    item["test_pred_df"]["pred_id"].to_numpy(),
                ),
            }
            for item in results
        },
    }
    (output_dir / "lams_significance_summary.json").write_text(json.dumps(significance, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_rows = [
        {
            "Model_Variant": plain_display,
            "Val_Accuracy": ref_val_metrics["accuracy"],
            "Val_Macro_F1": ref_val_metrics["macro_f1"],
            "Val_Neutral_F1": ref_val_metrics["neutral_f1"],
            "Test_Accuracy": ref_test_metrics["accuracy"],
            "Test_Macro_F1": ref_test_metrics["macro_f1"],
            "Test_Neutral_F1": ref_test_metrics["neutral_f1"],
            "Val_Complaint_Macro_F1": None,
            "Test_Complaint_Macro_F1": None,
            "Val_Theme_Macro_F1": None,
            "Test_Theme_Macro_F1": None,
            "Val_Gold_Complaint_Macro_F1": None,
            "Test_Gold_Complaint_Macro_F1": None,
            "Val_Gold_Theme_Macro_F1": None,
            "Test_Gold_Theme_Macro_F1": None,
        }
    ]
    for item in results:
        summary_rows.append(
            {
                "Model_Variant": item["display_name"],
                "Val_Accuracy": item["val_metrics"]["accuracy"],
                "Val_Macro_F1": item["val_metrics"]["macro_f1"],
                "Val_Neutral_F1": item["val_metrics"]["neutral_f1"],
                "Test_Accuracy": item["test_metrics"]["accuracy"],
                "Test_Macro_F1": item["test_metrics"]["macro_f1"],
                "Test_Neutral_F1": item["test_metrics"]["neutral_f1"],
                "Val_Complaint_Macro_F1": item["val_aux_metrics"].get("complaint_macro_f1"),
                "Test_Complaint_Macro_F1": item["test_aux_metrics"].get("complaint_macro_f1"),
                "Val_Theme_Macro_F1": item["val_aux_metrics"].get("theme_macro_f1"),
                "Test_Theme_Macro_F1": item["test_aux_metrics"].get("theme_macro_f1"),
                "Val_Gold_Complaint_Macro_F1": item.get("val_gold_metrics", {}).get("gold_complaint_macro_f1"),
                "Test_Gold_Complaint_Macro_F1": item.get("test_gold_metrics", {}).get("gold_complaint_macro_f1"),
                "Val_Gold_Theme_Macro_F1": item.get("val_gold_metrics", {}).get("gold_theme_macro_f1"),
                "Test_Gold_Theme_Macro_F1": item.get("test_gold_metrics", {}).get("gold_theme_macro_f1"),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / "lams_summary.csv", index=False, encoding="utf-8-sig")

    by_language_df = pd.DataFrame(reference_rows + [row for item in results for row in item["by_language_rows"]])
    by_language_df.to_csv(output_dir / "lams_by_language.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "run_config": asdict(config),
        "device": str(device),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "train_complaint_supervision_rows": int((train_df["complaint_label"] != -100).sum()),
        "val_complaint_supervision_rows": int((val_df["complaint_label"] != -100).sum()),
        "test_complaint_supervision_rows": int((test_df["complaint_label"] != -100).sum()),
        "train_theme_supervision_rows": int((train_df["theme_label"] != -100).sum()),
        "val_theme_supervision_rows": int((val_df["theme_label"] != -100).sum()),
        "test_theme_supervision_rows": int((test_df["theme_label"] != -100).sum()),
        "train_gold_complaint_rows": int(len(complaint_gold_train_df)),
        "val_gold_complaint_rows": int(len(complaint_gold_val_df)),
        "test_gold_complaint_rows": int(len(complaint_gold_test_df)),
        "train_gold_theme_rows": int(len(theme_gold_train_df)),
        "val_gold_theme_rows": int(len(theme_gold_val_df)),
        "test_gold_theme_rows": int(len(theme_gold_test_df)),
        "head_style": detect_head_style(AutoModelForSequenceClassification.from_pretrained(model_dir)),
    }
    (output_dir / "lams_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    build_figure(summary_df, output_dir / "lams_comparison.png")
    write_readme(output_dir)

    print("\nFinal summary:")
    print(summary_df.to_string(index=False))
    print("\nSignificance vs plain reference:")
    print(json.dumps(significance, ensure_ascii=False, indent=2))
    print("\nOutputs saved to", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
