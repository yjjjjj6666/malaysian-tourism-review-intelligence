from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    APP_REVIEWS_MASTER_CSV,
    APP_REVIEWS_MASTER_PARQUET,
    BERTOPIC_TOPIC_INFO_CSV,
    BERTOPIC_TOPIC_LOOKUP_JSON,
    BROAD_THEME_SUMMARY_FIXED_CSV,
    EMBEDDING_MODEL_NAME_TXT,
    FINAL_CASE_EXAMPLES_CSV,
    FINAL_THEME_SUMMARY_CSV,
    NEGATIVE_EMBEDDINGS_NPY,
    NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV,
    NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_PARQUET,
    NEGATIVE_REVIEWS_WITH_TOPICS_CSV,
    PHASE0_ARCHIVE_RESULTS_DIR,
    PHASE0_SNAPSHOT_RESULTS_DIR,
    PROCESSED_DASHBOARD_DATASET_CSV,
    PROCESSED_DASHBOARD_DATASET_PARQUET,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import normalize_text, read_table, save_table


ACTIONABLE_THEMES = [
    "Booking / Refund / Reservation problems",
    "Customer support / Complaint handling problems",
    "Service quality / Staff attitude problems",
    "Food quality / Dining problems",
    "Technical / App / Payment problems",
    "Scam / Fake listing / Trust problems",
    "Pricing / Hidden charge / Overpricing problems",
    "Cleanliness / Environment / Facility problems",
]
THEME_ORDER = ["Outlier / Mixed"] + ACTIONABLE_THEMES
TOPIC_IDS = {
    "Outlier / Mixed": -1,
    "Booking / Refund / Reservation problems": 0,
    "Food quality / Dining problems": 1,
    "Service quality / Staff attitude problems": 2,
    "Pricing / Hidden charge / Overpricing problems": 7,
    "Customer support / Complaint handling problems": 9,
    "Technical / App / Payment problems": 21,
    "Scam / Fake listing / Trust problems": 28,
    "Cleanliness / Environment / Facility problems": 40,
}
MANUAL_TOPIC_NAMES = {
    "Outlier / Mixed": "Outlier / Mixed complaints",
    "Booking / Refund / Reservation problems": "Booking / refund / reservation issue",
    "Customer support / Complaint handling problems": "Customer support / complaint handling issue",
    "Service quality / Staff attitude problems": "Service quality / staff attitude issue",
    "Food quality / Dining problems": "Food quality / dining issue",
    "Technical / App / Payment problems": "Technical / app / payment issue",
    "Scam / Fake listing / Trust problems": "Scam / fake listing / trust issue",
    "Pricing / Hidden charge / Overpricing problems": "Pricing / hidden charge / overpricing issue",
    "Cleanliness / Environment / Facility problems": "Cleanliness / environment / facility issue",
}

THEME_RULES = {
    "Booking / Refund / Reservation problems": [
        "booking", "booked", "reservation", "refund", "refunded", "cancel", "cancelled", "cancellation",
        "reschedule", "rebook", "itinerary", "ticket", "voucher", "check-in", "check in", "confirmation",
        "booking code", "overbooked", "no room", "room unavailable",
    ],
    "Customer support / Complaint handling problems": [
        "customer service", "customer support", "support", "support team", "support agent", "chatbot", "bot",
        "hotline", "live agent", "human agent", "email", "reply", "response", "no response", "complaint",
        "ticket", "escalat", "contact centre", "call center", "call centre",
    ],
    "Service quality / Staff attitude problems": [
        "rude", "attitude", "unfriendly", "impolite", "ignored", "ignore", "staff", "service", "waiter",
        "waitress", "slow service", "delayed service", "queue", "waiting", "apology", "hospitality",
        "poor service", "bad service", "front desk",
    ],
    "Food quality / Dining problems": [
        "food", "breakfast", "lunch", "dinner", "restaurant", "taste", "tasted", "dish", "dishes", "meal",
        "buffet", "menu", "freshness", "stale", "bland", "cold", "salty", "uncooked", "overcooked", "pasta",
    ],
    "Technical / App / Payment problems": [
        "app", "payment", "pay", "paid", "card", "credit card", "debit card", "transaction", "error", "bug",
        "crash", "login", "otp", "verification", "system", "website", "checkout", "charged", "payment failed",
        "double charge", "technical",
    ],
    "Scam / Fake listing / Trust problems": [
        "scam", "scammed", "fraud", "fraudulent", "fake", "fake photos", "misleading", "cheated", "deceptive",
        "unsafe", "suspicious", "trust", "not real", "bait", "scammer",
    ],
    "Pricing / Hidden charge / Overpricing problems": [
        "price", "pricing", "expensive", "overprice", "overpriced", "hidden fee", "hidden fees", "extra charge",
        "extra charges", "additional charge", "surcharge", "taxes", "tax", "fee", "fees", "too expensive",
    ],
    "Cleanliness / Environment / Facility problems": [
        "dirty", "filthy", "smelly", "smell", "odor", "mould", "mold", "toilet", "bathroom", "room", "bedsheet",
        "towel", "unhygienic", "hygiene", "kotor", "busuk", "noisy", "noise", "construction", "broken",
        "facility", "facilities", "cleanliness", "dusty", "cockroach", "insect", "aircon", "ac", "lock",
    ],
}
STRONG_CLEANLINESS_TERMS = {"dirty", "filthy", "smelly", "mold", "mould", "hygiene", "unhygienic", "kotor", "busuk", "cockroach"}

SPEC = PipelineSpec(
    name="06_theme_mining",
    description="Mine negative-review topics and merge them into broad complaint themes.",
    notebook_sections=(
        "Cell 17-30: negative review corpus prep, BERTopic, theme naming, broad-theme merge, case export",
        "Execution adjustment: seed from legacy thesis mappings, then fill new reviews with deterministic theme rules",
    ),
    inputs=(
        PROCESSED_DASHBOARD_DATASET_CSV,
    ),
    outputs=(
        NEGATIVE_REVIEWS_WITH_TOPICS_CSV,
        NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV,
        BERTOPIC_TOPIC_LOOKUP_JSON,
        FINAL_THEME_SUMMARY_CSV,
        FINAL_CASE_EXAMPLES_CSV,
    ),
)


def _dataset_path(csv_path: Path, parquet_path: Path) -> Path:
    return parquet_path if parquet_path.exists() else csv_path


def _legacy_file(filename: str) -> Path | None:
    candidates = [base_dir / filename for base_dir in [PHASE0_SNAPSHOT_RESULTS_DIR, PHASE0_ARCHIVE_RESULTS_DIR]]
    candidates.append(Path("results") / filename)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _review_key(row: pd.Series) -> str:
    raw = "||".join(
        [
            str(row.get("source_review_id") or ""),
            str(row.get("platform") or ""),
            str(row.get("date") or ""),
            str(row.get("item_name") or ""),
            normalize_text(row.get("text") or ""),
        ]
    )
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _keyword_hits(text: str, keywords: list[str]) -> list[str]:
    lowered = f" {text.lower()} "
    hits = []
    for keyword in keywords:
        if f" {keyword.lower()} " in lowered or keyword.lower() in lowered:
            hits.append(keyword)
    return sorted(set(hits))


def _rule_assign_theme(row: pd.Series) -> dict[str, object]:
    text = normalize_text(row.get("text") or "")
    theme_hits = {theme: _keyword_hits(text, keywords) for theme, keywords in THEME_RULES.items()}
    theme_scores = {theme: len(hits) for theme, hits in theme_hits.items()}

    best_theme = max(theme_scores, key=theme_scores.get)
    best_score = theme_scores[best_theme]
    sorted_scores = sorted(theme_scores.values(), reverse=True)
    second_score = sorted_scores[1] if len(sorted_scores) > 1 else 0

    rating = float(row.get("rating") or 0.0)
    is_low_rating = 1 if rating <= 2 else 0

    if best_score <= 0 or (best_score == second_score and best_score < 2):
        broad_theme = "Outlier / Mixed"
    elif best_score == 1 and is_low_rating == 0:
        broad_theme = "Outlier / Mixed"
    else:
        broad_theme = best_theme

    assigned_hits = theme_hits.get(broad_theme, []) if broad_theme != "Outlier / Mixed" else []
    topic_id = TOPIC_IDS[broad_theme]
    topic_confidence = round(min(1.0, 0.18 + 0.18 * best_score + 0.08 * is_low_rating), 4)
    if broad_theme == "Outlier / Mixed":
        topic_confidence = round(min(0.35, 0.1 + 0.08 * best_score), 4)

    cleanliness_hits = theme_hits["Cleanliness / Environment / Facility problems"]
    cleanliness_strong = [term for term in cleanliness_hits if term in STRONG_CLEANLINESS_TERMS]
    result = {
        "topic": topic_id,
        "topic_confidence": topic_confidence,
        "manual_topic_name_x": MANUAL_TOPIC_NAMES[broad_theme],
        "manual_topic_name_y": MANUAL_TOPIC_NAMES[broad_theme],
        "topic_broad_theme": broad_theme,
        "broad_theme": broad_theme,
        "cleanliness_evidence_terms": ", ".join(cleanliness_hits) if cleanliness_hits else None,
        "cleanliness_strong_terms": ", ".join(cleanliness_strong) if cleanliness_strong else None,
        "cleanliness_rule_strength": len(cleanliness_hits),
        "scam_rule_strength": len(theme_hits["Scam / Fake listing / Trust problems"]),
        "support_rule_strength": len(theme_hits["Customer support / Complaint handling problems"]),
        "booking_rule_strength": len(theme_hits["Booking / Refund / Reservation problems"]),
        "cleanliness_rule_hit": bool(cleanliness_hits),
        "theme_match_score": best_score + is_low_rating,
        "keyword_evidence_terms": ", ".join(assigned_hits) if assigned_hits else None,
    }
    return result


def _seed_from_legacy(negative_df: pd.DataFrame) -> pd.DataFrame:
    legacy_path = _legacy_file("negative_reviews_with_broad_themes_fixed.csv")
    if legacy_path is None:
        return pd.DataFrame()
    legacy_df = pd.read_csv(legacy_path).copy()
    negative = negative_df.copy()
    legacy_df["_review_key"] = legacy_df.apply(_review_key, axis=1)
    negative["_review_key"] = negative.apply(_review_key, axis=1)
    keep_cols = [
        column
        for column in [
            "topic",
            "topic_confidence",
            "manual_topic_name_x",
            "manual_topic_name_y",
            "topic_broad_theme",
            "broad_theme",
            "cleanliness_evidence_terms",
            "cleanliness_strong_terms",
            "cleanliness_rule_strength",
            "scam_rule_strength",
            "support_rule_strength",
            "booking_rule_strength",
            "cleanliness_rule_hit",
            "theme_match_score",
            "keyword_evidence_terms",
        ]
        if column in legacy_df.columns
    ]
    seeded = negative.merge(legacy_df[["_review_key"] + keep_cols].drop_duplicates("_review_key"), on="_review_key", how="left")
    return seeded


def _fill_theme_assignments(negative_df: pd.DataFrame) -> pd.DataFrame:
    seeded = _seed_from_legacy(negative_df)
    if seeded.empty:
        seeded = negative_df.copy()
        seeded["_review_key"] = seeded.apply(_review_key, axis=1)

    rows = []
    for _, row in seeded.iterrows():
        needs_rule_fill = pd.isna(row.get("broad_theme"))
        values = row.to_dict()
        if needs_rule_fill:
            values.update(_rule_assign_theme(row))
        else:
            if pd.isna(values.get("theme_match_score")):
                values["theme_match_score"] = round(float(values.get("topic_confidence") or 0.0) * 5, 4)
            for numeric_col in ["cleanliness_rule_strength", "scam_rule_strength", "support_rule_strength", "booking_rule_strength"]:
                numeric_value = pd.to_numeric(values.get(numeric_col), errors="coerce")
                values[numeric_col] = int(0 if pd.isna(numeric_value) else numeric_value)
            hit_value = values.get("cleanliness_rule_hit")
            values["cleanliness_rule_hit"] = False if pd.isna(hit_value) else bool(hit_value)
        rows.append(values)

    output = pd.DataFrame(rows)
    if "_review_key" in output.columns:
        output = output.drop(columns=["_review_key"])
    output["topic"] = pd.to_numeric(output["topic"], errors="coerce").fillna(-1).astype(int)
    output["topic_confidence"] = pd.to_numeric(output["topic_confidence"], errors="coerce").fillna(0.0).round(4)
    output["theme_match_score"] = pd.to_numeric(output["theme_match_score"], errors="coerce").fillna(0.0).round(4)
    output["broad_theme"] = output["broad_theme"].fillna("Outlier / Mixed").astype(str)
    output["topic_broad_theme"] = output["topic_broad_theme"].fillna(output["broad_theme"]).astype(str)
    output["manual_topic_name_x"] = output["manual_topic_name_x"].fillna(output["broad_theme"].map(MANUAL_TOPIC_NAMES)).astype(str)
    output["manual_topic_name_y"] = output["manual_topic_name_y"].fillna(output["manual_topic_name_x"]).astype(str)
    output["cleanliness_rule_hit"] = output["cleanliness_rule_hit"].fillna(False).astype(bool)
    return output


def _keywords_to_theme(keywords: list[str]) -> tuple[str, list[str]]:
    keyword_text = " ".join(str(keyword).lower() for keyword in keywords)
    best_theme = "Outlier / Mixed"
    best_hits: list[str] = []
    for theme_name, rules in THEME_RULES.items():
        hits = [rule for rule in rules if rule.lower() in keyword_text]
        if len(hits) > len(best_hits):
            best_theme = theme_name
            best_hits = hits
    if not best_hits:
        return "Outlier / Mixed", []
    return best_theme, best_hits


def _build_bertopic_assignments(
    negative_df: pd.DataFrame,
    *,
    embedding_model_name: str,
    min_topic_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, object]], np.ndarray]:
    try:
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "BERTopic mode requires 'bertopic' and 'sentence-transformers'. "
            "Install the Colab/GPU requirements before using --use-bertopic."
        ) from exc

    output = negative_df.copy().reset_index(drop=True)
    texts = output["text"].fillna("").astype(str).tolist()

    sentence_model = SentenceTransformer(embedding_model_name)
    embeddings = sentence_model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    topic_model = BERTopic(
        embedding_model=None,
        language="multilingual",
        min_topic_size=min_topic_size,
        verbose=True,
        calculate_probabilities=False,
    )
    topics, _ = topic_model.fit_transform(texts, embeddings)

    rule_features = output.apply(_rule_assign_theme, axis=1, result_type="expand")
    topic_lookup: dict[str, dict[str, object]] = {}
    mapped_theme_by_topic: dict[int, str] = {}

    for topic_id in sorted(set(int(topic) for topic in topics)):
        if topic_id == -1:
            keywords = ["outlier"]
        else:
            keywords = [word for word, _score in (topic_model.get_topic(topic_id) or [])[:10]]
        mapped_theme, theme_hits = _keywords_to_theme(keywords)
        topic_lookup[str(topic_id)] = {
            "manual_topic_name": MANUAL_TOPIC_NAMES[mapped_theme],
            "broad_theme": mapped_theme,
            "top_keywords": ", ".join(keywords),
            "matched_rule_terms": ", ".join(theme_hits),
        }
        mapped_theme_by_topic[topic_id] = mapped_theme

    output["topic"] = [int(topic) for topic in topics]
    output["topic_confidence"] = [0.78 if int(topic) != -1 else 0.12 for topic in topics]
    output["topic_broad_theme"] = output["topic"].map(mapped_theme_by_topic).fillna("Outlier / Mixed")
    output["broad_theme"] = output["topic_broad_theme"]
    output["manual_topic_name_x"] = output["broad_theme"].map(MANUAL_TOPIC_NAMES)
    output["manual_topic_name_y"] = output["manual_topic_name_x"]

    # Keep rule-derived evidence fields for downstream complaint/governance logic.
    for column in [
        "cleanliness_evidence_terms",
        "cleanliness_strong_terms",
        "cleanliness_rule_strength",
        "scam_rule_strength",
        "support_rule_strength",
        "booking_rule_strength",
        "cleanliness_rule_hit",
        "theme_match_score",
        "keyword_evidence_terms",
    ]:
        output[column] = rule_features[column]

    # If BERTopic maps to outlier but rules found a clear actionable theme, keep the actionable theme.
    actionable_rule_mask = (
        output["broad_theme"].astype(str).eq("Outlier / Mixed")
        & rule_features["broad_theme"].astype(str).ne("Outlier / Mixed")
        & (pd.to_numeric(rule_features["theme_match_score"], errors="coerce").fillna(0) >= 2)
    )
    output.loc[actionable_rule_mask, "broad_theme"] = rule_features.loc[actionable_rule_mask, "broad_theme"]
    output.loc[actionable_rule_mask, "manual_topic_name_x"] = rule_features.loc[actionable_rule_mask, "manual_topic_name_x"]
    output.loc[actionable_rule_mask, "manual_topic_name_y"] = rule_features.loc[actionable_rule_mask, "manual_topic_name_y"]

    topic_info = topic_model.get_topic_info().copy()
    if "Representation" in topic_info.columns:
        topic_info["Top_Keywords"] = topic_info["Representation"].apply(
            lambda value: ", ".join(value) if isinstance(value, list) else str(value)
        )
    else:
        topic_info["Top_Keywords"] = ""
    topic_info["manual_topic_name"] = topic_info["Topic"].astype(str).map(
        lambda value: topic_lookup.get(value, {}).get("manual_topic_name", MANUAL_TOPIC_NAMES["Outlier / Mixed"])
    )
    topic_info["broad_theme"] = topic_info["Topic"].astype(str).map(
        lambda value: topic_lookup.get(value, {}).get("broad_theme", "Outlier / Mixed")
    )
    return output, topic_info, topic_lookup, np.asarray(embeddings, dtype=np.float32)


def _build_topic_lookup(theme_df: pd.DataFrame) -> dict[str, dict[str, object]]:
    lookup = {}
    for theme_name in THEME_ORDER:
        topic_id = TOPIC_IDS[theme_name]
        theme_rows = theme_df[theme_df["broad_theme"].astype(str) == theme_name].copy()
        evidence = []
        if "keyword_evidence_terms" in theme_rows.columns:
            evidence = (
                theme_rows["keyword_evidence_terms"]
                .dropna()
                .astype(str)
                .str.split(", ")
                .explode()
                .dropna()
                .astype(str)
                .value_counts()
                .head(10)
                .index.tolist()
            )
        if not evidence:
            evidence = THEME_RULES.get(theme_name, ["outlier"])[:10]
        lookup[str(topic_id)] = {
            "manual_topic_name": MANUAL_TOPIC_NAMES[theme_name],
            "broad_theme": theme_name,
            "top_keywords": ", ".join(evidence),
        }
    return lookup


def _build_topic_info(theme_df: pd.DataFrame, topic_lookup: dict[str, dict[str, object]]) -> pd.DataFrame:
    rows = []
    for topic_value, group in theme_df.groupby("topic"):
        lookup = topic_lookup.get(str(int(topic_value)), {})
        docs = group["text"].astype(str).head(3).tolist()
        rows.append(
            {
                "Topic": int(topic_value),
                "Count": int(len(group)),
                "Name": lookup.get("manual_topic_name", MANUAL_TOPIC_NAMES["Outlier / Mixed"]),
                "Representation": lookup.get("top_keywords", ""),
                "Representative_Docs": json.dumps(docs, ensure_ascii=False),
                "Top_Keywords": lookup.get("top_keywords", ""),
            }
        )
    return pd.DataFrame(rows).sort_values(["Count", "Topic"], ascending=[False, True]).reset_index(drop=True)


def _build_theme_summaries(theme_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = (
        theme_df["broad_theme"]
        .value_counts(dropna=False)
        .rename_axis("broad_theme")
        .reset_index(name="count")
    )
    summary["percentage"] = (summary["count"] / max(len(theme_df), 1) * 100).round(4)
    summary["broad_theme"] = pd.Categorical(summary["broad_theme"], categories=THEME_ORDER, ordered=True)
    summary = summary.sort_values("broad_theme").reset_index(drop=True)
    summary["broad_theme"] = summary["broad_theme"].astype(str)

    final_summary = summary[summary["broad_theme"].isin(ACTIONABLE_THEMES)].reset_index(drop=True)
    return summary, final_summary


def _build_case_examples(theme_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    actionable_df = theme_df[theme_df["broad_theme"].isin(ACTIONABLE_THEMES)].copy()
    actionable_df["date"] = pd.to_datetime(actionable_df["date"], errors="coerce")

    for theme_name, group in actionable_df.groupby("broad_theme"):
        sort_cols = ["theme_match_score", "topic_confidence", "rating", "date"]
        ascending = [False, False, True, False]
        topk = group.sort_values(sort_cols, ascending=ascending).head(3)
        for _, row in topk.iterrows():
            rows.append(
                {
                    "broad_theme": theme_name,
                    "topic": row.get("topic"),
                    "rating": row.get("rating"),
                    "date": row.get("date"),
                    "location": row.get("location"),
                    "theme_match_score": row.get("theme_match_score"),
                    "cleanliness_rule_hit": row.get("cleanliness_rule_hit", False),
                    "cleanliness_rule_strength": row.get("cleanliness_rule_strength", 0),
                    "short_text": normalize_text(row.get("text"))[:500],
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--reviews-path",
        type=Path,
        default=_dataset_path(PROCESSED_DASHBOARD_DATASET_CSV, PROCESSED_DASHBOARD_DATASET_PARQUET)
        if PROCESSED_DASHBOARD_DATASET_CSV.exists() or PROCESSED_DASHBOARD_DATASET_PARQUET.exists()
        else _dataset_path(APP_REVIEWS_MASTER_CSV, APP_REVIEWS_MASTER_PARQUET),
        help="Path to the dashboard/app review dataset csv/parquet.",
    )
    parser.add_argument(
        "--use-bertopic",
        action="store_true",
        help="Use BERTopic + sentence-transformers to rebuild topics. Intended for Colab/GPU sessions.",
    )
    parser.add_argument(
        "--embedding-model-name",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="Sentence-transformers model used when --use-bertopic is enabled.",
    )
    parser.add_argument(
        "--min-topic-size",
        type=int,
        default=25,
        help="Minimum topic size for BERTopic rebuild mode.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    reviews_df = read_table(args.reviews_path).copy()
    reviews_df["label"] = reviews_df["label"].astype(str)
    negative_df = reviews_df[reviews_df["label"] == "neg"].copy().reset_index(drop=True)
    embedding_payload = np.empty((0, 0), dtype=np.float32)

    if args.use_bertopic:
        themed_df, topic_info_df, topic_lookup, embedding_payload = _build_bertopic_assignments(
            negative_df,
            embedding_model_name=args.embedding_model_name,
            min_topic_size=args.min_topic_size,
        )
    else:
        themed_df = _fill_theme_assignments(negative_df)
        topic_lookup = _build_topic_lookup(themed_df)
        topic_info_df = _build_topic_info(themed_df, topic_lookup)

    negative_topics_df = themed_df[
        [
            "review_id",
            "source_review_id",
            "text",
            "label",
            "rating",
            "date",
            "platform",
            "source_file",
            "location",
            "item_name",
            "country",
            "final_lang",
            "lang_group_simple",
            "lang_raw",
            "lang_prob",
            "is_mixed",
            "topic",
            "topic_confidence",
        ]
    ].copy()

    broad_theme_summary_df, final_theme_summary_df = _build_theme_summaries(themed_df)
    case_examples_df = _build_case_examples(themed_df)

    save_table(negative_topics_df, NEGATIVE_REVIEWS_WITH_TOPICS_CSV)
    save_table(themed_df, NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV, NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_PARQUET)
    broad_theme_summary_df.to_csv(BROAD_THEME_SUMMARY_FIXED_CSV, index=False)
    final_theme_summary_df.to_csv(FINAL_THEME_SUMMARY_CSV, index=False)
    case_examples_df.to_csv(FINAL_CASE_EXAMPLES_CSV, index=False)
    topic_info_df.to_csv(BERTOPIC_TOPIC_INFO_CSV, index=False)
    BERTOPIC_TOPIC_LOOKUP_JSON.write_text(json.dumps(topic_lookup, ensure_ascii=False, indent=2), encoding="utf-8")
    EMBEDDING_MODEL_NAME_TXT.write_text(args.embedding_model_name if args.use_bertopic else "", encoding="utf-8")
    np.save(NEGATIVE_EMBEDDINGS_NPY, embedding_payload)

    print(f"Negative reviews in app master: {len(negative_df)}")
    print(f"Themed negative rows: {len(themed_df)}")
    print(f"BERTopic mode: {args.use_bertopic}")
    print(f"Final actionable themes: {len(final_theme_summary_df)}")
    print(f"Case examples: {len(case_examples_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
