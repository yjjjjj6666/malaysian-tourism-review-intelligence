from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import (
    NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV,
    NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_PARQUET,
    NON_ACTIONABLE_THEMES,
)
from emotion_layer import split_weighted_clauses
from pipelines.review_data import read_table


NORMALIZED_NON_ACTIONABLE_THEMES = {str(item).strip().lower() for item in NON_ACTIONABLE_THEMES}
CONTRAST_TERMS = (
    " but ",
    " however ",
    " though ",
    " although ",
    " yet ",
    " nevertheless ",
    " tetapi ",
    " tapi ",
    " namun ",
    " walaupun ",
    "但是",
    "可是",
    "不过",
    "然而",
)


def _pick_first_existing(*paths: Path) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _contains_term(text: str, term: str) -> bool:
    return term.lower() in text.lower()


def _predict_probabilities(
    texts: list[str],
    tokenizer,
    model,
    max_length: int = 128,
) -> np.ndarray:
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return probs


def _has_contrastive_cue(text: str) -> bool:
    normalized = f" {str(text or '').lower()} "
    return any(term in normalized for term in CONTRAST_TERMS)


def build_review_level_sentiment(
    text: str,
    tokenizer,
    model,
    label_map: dict[int, str],
    max_length: int = 128,
) -> dict[str, Any]:
    normalized_text = str(text or "").strip()
    if not normalized_text:
        return {
            "sentiment_label": "neu",
            "prediction_source": "fallback_empty_text",
            "neg_prob": 0.0,
            "neu_prob": 1.0,
            "pos_prob": 0.0,
            "aggregation_mode": "fallback_empty_text",
            "clause_breakdown": pd.DataFrame(
                [{"clause_index": 1, "clause_text": "", "weight": 1.0, "clause_label": "neu"}]
            ),
        }
    if tokenizer is None or model is None:
        return {
            "sentiment_label": "neu",
            "prediction_source": "fallback_no_model",
            "neg_prob": None,
            "neu_prob": None,
            "pos_prob": None,
            "aggregation_mode": "fallback_no_model",
            "clause_breakdown": pd.DataFrame(
                [{"clause_index": 1, "clause_text": normalized_text, "weight": 1.0, "clause_label": "neu"}]
            ),
        }

    probs = _predict_probabilities([normalized_text], tokenizer, model, max_length=max_length)[0]
    pred_idx = int(probs.argmax())
    return {
        "sentiment_label": label_map.get(pred_idx, "neu"),
        "prediction_source": "review_level_transformer",
        "neg_prob": round(float(probs[0]), 4),
        "neu_prob": round(float(probs[1]), 4),
        "pos_prob": round(float(probs[2]), 4),
        "aggregation_mode": "review_level",
        "clause_breakdown": pd.DataFrame(
            [
                {
                    "clause_index": 1,
                    "clause_text": normalized_text,
                    "weight": 1.0,
                    "clause_label": label_map.get(pred_idx, "neu"),
                    "neg_prob": round(float(probs[0]), 4),
                    "neu_prob": round(float(probs[1]), 4),
                    "pos_prob": round(float(probs[2]), 4),
                }
            ]
        ),
    }


def build_clause_sentiment(
    text: str,
    tokenizer,
    model,
    label_map: dict[int, str],
    max_length: int = 128,
) -> dict[str, Any]:
    normalized_text = str(text or "").strip()
    clauses = split_weighted_clauses(normalized_text)
    if not normalized_text:
        return {
            "sentiment_label": "neu",
            "prediction_source": "fallback_empty_text",
            "neg_prob": 0.0,
            "neu_prob": 1.0,
            "pos_prob": 0.0,
            "aggregation_mode": "fallback_empty_text",
            "clause_breakdown": pd.DataFrame(
                [{"clause_index": 1, "clause_text": "", "weight": 1.0, "clause_label": "neu"}]
            ),
        }
    if tokenizer is None or model is None:
        return {
            "sentiment_label": "neu",
            "prediction_source": "fallback_no_model",
            "neg_prob": None,
            "neu_prob": None,
            "pos_prob": None,
            "aggregation_mode": "fallback_no_model",
            "clause_breakdown": pd.DataFrame(
                [{"clause_index": 1, "clause_text": normalized_text, "weight": 1.0, "clause_label": "neu"}]
            ),
        }

    clause_texts = [clause.strip() for clause, _ in clauses if clause.strip()]
    clause_weights = []
    for clause_text, base_weight in clauses:
        stripped = clause_text.strip()
        if not stripped:
            continue
        token_count = max(1, len(stripped.split()))
        length_weight = min(1.35, 0.75 + token_count / 20.0)
        clause_weights.append(round(base_weight * length_weight, 3))

    if not clause_texts:
        return {
            "sentiment_label": "neu",
            "prediction_source": "fallback_empty_clauses",
            "neg_prob": 0.0,
            "neu_prob": 1.0,
            "pos_prob": 0.0,
            "aggregation_mode": "fallback_empty_clauses",
            "clause_breakdown": pd.DataFrame(
                [{"clause_index": 1, "clause_text": normalized_text, "weight": 1.0, "clause_label": "neu"}]
            ),
        }

    probs = _predict_probabilities(clause_texts, tokenizer, model, max_length=max_length)

    weighted = probs.copy()
    for index, weight in enumerate(clause_weights):
        weighted[index] = weighted[index] * weight
    aggregate = weighted.sum(axis=0) / max(sum(clause_weights), 1e-9)
    pred_idx = int(aggregate.argmax())

    rows = []
    for idx, (clause_text, weight, clause_probs) in enumerate(zip(clause_texts, clause_weights, probs), start=1):
        clause_pred = int(clause_probs.argmax())
        rows.append(
            {
                "clause_index": idx,
                "clause_text": clause_text,
                "weight": weight,
                "clause_label": label_map.get(clause_pred, "neu"),
                "neg_prob": round(float(clause_probs[0]), 4),
                "neu_prob": round(float(clause_probs[1]), 4),
                "pos_prob": round(float(clause_probs[2]), 4),
            }
        )

    return {
        "sentiment_label": label_map.get(pred_idx, "neu"),
        "prediction_source": "clause_weighted_transformer",
        "neg_prob": round(float(aggregate[0]), 4),
        "neu_prob": round(float(aggregate[1]), 4),
        "pos_prob": round(float(aggregate[2]), 4),
        "aggregation_mode": "clause_weighted",
        "clause_breakdown": pd.DataFrame(rows),
    }


def build_contrast_aware_sentiment(
    text: str,
    tokenizer,
    model,
    label_map: dict[int, str],
    blend_alpha: float = 0.6,
    max_length: int = 128,
) -> dict[str, Any]:
    review_result = build_review_level_sentiment(
        text=text,
        tokenizer=tokenizer,
        model=model,
        label_map=label_map,
        max_length=max_length,
    )
    clause_result = build_clause_sentiment(
        text=text,
        tokenizer=tokenizer,
        model=model,
        label_map=label_map,
        max_length=max_length,
    )

    if review_result["prediction_source"].startswith("fallback"):
        review_result["contrastive_blend_applied"] = False
        review_result["review_level_probs"] = {
            "neg": review_result["neg_prob"],
            "neu": review_result["neu_prob"],
            "pos": review_result["pos_prob"],
        }
        review_result["clause_level_probs"] = {
            "neg": clause_result["neg_prob"],
            "neu": clause_result["neu_prob"],
            "pos": clause_result["pos_prob"],
        }
        return review_result

    if not _has_contrastive_cue(text):
        review_result["contrastive_blend_applied"] = False
        review_result["review_level_probs"] = {
            "neg": review_result["neg_prob"],
            "neu": review_result["neu_prob"],
            "pos": review_result["pos_prob"],
        }
        review_result["clause_level_probs"] = {
            "neg": clause_result["neg_prob"],
            "neu": clause_result["neu_prob"],
            "pos": clause_result["pos_prob"],
        }
        return review_result

    review_probs = np.array(
        [review_result["neg_prob"], review_result["neu_prob"], review_result["pos_prob"]],
        dtype=float,
    )
    clause_probs = np.array(
        [clause_result["neg_prob"], clause_result["neu_prob"], clause_result["pos_prob"]],
        dtype=float,
    )
    blended = blend_alpha * review_probs + (1 - blend_alpha) * clause_probs
    pred_idx = int(blended.argmax())

    return {
        "sentiment_label": label_map.get(pred_idx, "neu"),
        "prediction_source": "contrast_aware_blended_transformer",
        "neg_prob": round(float(blended[0]), 4),
        "neu_prob": round(float(blended[1]), 4),
        "pos_prob": round(float(blended[2]), 4),
        "aggregation_mode": "contrast_aware_blend",
        "clause_breakdown": clause_result["clause_breakdown"],
        "contrastive_blend_applied": True,
        "review_level_probs": {
            "neg": review_result["neg_prob"],
            "neu": review_result["neu_prob"],
            "pos": review_result["pos_prob"],
        },
        "clause_level_probs": {
            "neg": clause_result["neg_prob"],
            "neu": clause_result["neu_prob"],
            "pos": clause_result["pos_prob"],
        },
    }


def build_theme_router(theme_rules: dict[str, list[str]], max_examples_per_theme: int = 300) -> dict[str, Any] | None:
    path = _pick_first_existing(
        NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_PARQUET,
        NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV,
    )
    if path is None:
        return None

    examples = read_table(path)
    if examples.empty or not {"text", "broad_theme"}.issubset(examples.columns):
        return None

    examples = examples[["text", "broad_theme"]].copy()
    examples["text"] = examples["text"].fillna("").astype(str).str.strip()
    examples["broad_theme"] = examples["broad_theme"].fillna("").astype(str).str.strip()
    examples = examples[
        examples["text"].ne("")
        & examples["broad_theme"].ne("")
        & (~examples["broad_theme"].str.lower().isin(NORMALIZED_NON_ACTIONABLE_THEMES))
    ].reset_index(drop=True)
    if examples.empty:
        return None

    sampled = (
        examples.groupby("broad_theme", group_keys=False)
        .head(max_examples_per_theme)
        .reset_index(drop=True)
    )
    seed_rows = []
    for theme_name, terms in theme_rules.items():
        seed_rows.append({"text": " ".join(sorted(set(terms))), "broad_theme": theme_name})
    sampled = pd.concat([sampled, pd.DataFrame(seed_rows)], ignore_index=True)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=1,
        max_features=35000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(sampled["text"].tolist())
    theme_names = sorted(sampled["broad_theme"].unique().tolist())
    centroids = []
    example_counts = {}
    for theme_name in theme_names:
        mask = sampled["broad_theme"].eq(theme_name).to_numpy()
        theme_matrix = matrix[mask]
        centroids.append(np.asarray(theme_matrix.mean(axis=0)).ravel())
        example_counts[theme_name] = int(mask.sum())
    centroid_matrix = np.vstack(centroids)

    return {
        "vectorizer": vectorizer,
        "centroid_matrix": centroid_matrix,
        "theme_names": theme_names,
        "example_counts": example_counts,
    }


def infer_theme_hybrid(
    text: str,
    theme_rules: dict[str, list[str]],
    theme_router: dict[str, Any] | None,
) -> tuple[str | None, pd.DataFrame]:
    clauses = split_weighted_clauses(text)
    normalized_text = str(text or "").strip()
    clause_count = max(len(clauses), 1)

    semantic_scores = {}
    if theme_router is not None:
        vectorizer = theme_router["vectorizer"]
        centroid_matrix = theme_router["centroid_matrix"]
        query_vector = vectorizer.transform([normalized_text])
        similarities = cosine_similarity(query_vector, centroid_matrix)[0]
        semantic_scores = {
            theme_name: round(float(score), 4)
            for theme_name, score in zip(theme_router["theme_names"], similarities)
        }

    rows = []
    for theme_name, terms in theme_rules.items():
        evidence_terms: list[str] = []
        matched_clauses: list[str] = []
        clause_hits = 0
        rule_score = 0.0
        for clause_text, clause_weight in clauses:
            clause_evidence = [term for term in terms if _contains_term(clause_text, term)]
            if clause_evidence:
                clause_hits += 1
                rule_score += clause_weight * len(clause_evidence)
                evidence_terms.extend(clause_evidence)
                matched_clauses.append(clause_text.strip())
        rule_component = min(rule_score / 3.0, 1.0)
        clause_component = clause_hits / clause_count
        semantic_score = float(semantic_scores.get(theme_name, 0.0))
        hybrid_score = round(0.55 * rule_component + 0.35 * semantic_score + 0.10 * clause_component, 4)
        rows.append(
            {
                "broad_theme": theme_name,
                "rule_score": round(rule_score, 3),
                "semantic_score": round(semantic_score, 4),
                "clause_hit_ratio": round(clause_component, 4),
                "hybrid_score": hybrid_score,
                "evidence_terms": ", ".join(sorted(set(evidence_terms[:12]))),
                "matched_clauses": " | ".join(matched_clauses[:3]),
            }
        )

    score_df = pd.DataFrame(rows).sort_values(
        ["hybrid_score", "rule_score", "semantic_score"],
        ascending=False,
    ).reset_index(drop=True)
    if score_df.empty:
        return None, score_df

    top = score_df.iloc[0]
    has_rule_signal = float(top["rule_score"]) > 0
    has_semantic_signal = float(top["semantic_score"]) >= 0.16
    has_hybrid_signal = float(top["hybrid_score"]) >= 0.15
    if not (has_rule_signal or has_semantic_signal or has_hybrid_signal):
        return None, score_df
    return str(top["broad_theme"]), score_df
