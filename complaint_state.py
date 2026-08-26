from __future__ import annotations

import hashlib
import re
from typing import Any

import pandas as pd

from emotion_layer import tag_emotions


COMPLAINT_TERMS = {
    "complaint", "complain", "issue", "problem", "bad service", "poor service",
    "change hotel", "switch hotel", "never again", "not staying again",
    "投诉", "问题", "差评", "换酒店", "不会再来",
    "aduan", "masalah", "servis buruk", "tukar hotel", "takkan datang lagi",
}

UNRESOLVED_TERMS = {
    "no response", "no reply", "not responding", "still waiting", "ignored", "ghosted",
    "没有回复", "没人回复", "不处理", "未解决",
    "tak jawab", "tiada respon", "belum selesai",
}

ESCALATION_TERMS = {
    "refund", "chargeback", "scam", "fake", "fraud", "warning", "avoid", "report",
    "退款", "骗局", "虚假", "举报",
    "tipu", "penipuan", "lapor",
}

SUPPORT_TERMS = {
    "customer support", "customer service", "hotline", "escalation", "agent", "ticket",
    "客服", "人工客服", "售后",
    "sokongan", "khidmat pelanggan",
}

OWNER_REPLY_TERMS = {
    "thank you for your feedback", "we are sorry", "please contact us", "reach out",
}

NEGATIVE_INTENSIFIERS = {"very", "really", "extremely", "worst", "horrible", "太", "非常", "sangat", "terlalu"}

SEVERE_DISSATISFACTION_TERMS = {
    "dirty everywhere", "very dirty", "filthy", "unclean", "won't stay again", "will not come back",
    "到处都很脏", "很脏", "不会再住", "不会再来",
    "kotor", "tak bersih", "tidak akan berada di sini lagi", "tidak akan datang lagi",
}


def _text(value: Any) -> str:
    return str(value or "").strip()


def _contains(text_lower: str, phrase: str) -> bool:
    escaped = re.escape(phrase.lower())
    return re.search(rf"(?<!\w){escaped}(?!\w)", text_lower) is not None


def _hits(text: str, terms: set[str]) -> list[str]:
    lowered = text.lower()
    found = []
    for term in terms:
        if " " in term:
            if _contains(lowered, term):
                found.append(term)
        else:
            if re.search(r"[\u4e00-\u9fff]", term):
                if term in text:
                    found.append(term)
            elif term.lower() in lowered:
                found.append(term)
    return sorted(set(found))


def stable_review_uid(row: pd.Series | dict[str, Any]) -> str:
    source_review_id = _text(row.get("source_review_id"))  # type: ignore[arg-type]
    platform = _text(row.get("platform"))  # type: ignore[arg-type]
    item_name = _text(row.get("item_name"))  # type: ignore[arg-type]
    date = _text(row.get("date"))  # type: ignore[arg-type]
    text = _text(row.get("text"))  # type: ignore[arg-type]
    payload = "||".join([platform, item_name, source_review_id, date, text])
    return hashlib.sha1(payload.encode("utf-8", errors="ignore")).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha1(_text(text).encode("utf-8", errors="ignore")).hexdigest()


def complaint_input_signature(row: pd.Series | dict[str, Any]) -> str:
    payload = "||".join(
        [
            stable_review_uid(row),
            text_hash(_text(row.get("text"))),  # type: ignore[arg-type]
            _text(row.get("label")),  # type: ignore[arg-type]
            _text(row.get("rating")),  # type: ignore[arg-type]
            _text(row.get("broad_theme")),  # type: ignore[arg-type]
            _text(row.get("reply_text")),  # type: ignore[arg-type]
            _text(row.get("reply_date")),  # type: ignore[arg-type]
        ]
    )
    return hashlib.sha1(payload.encode("utf-8", errors="ignore")).hexdigest()


def classify_complaint_state(
    text: str,
    sentiment_label: str | None = None,
    rating: float | None = None,
    broad_theme: str | None = None,
    owner_reply_text: str | None = None,
    owner_reply_date: str | None = None,
) -> dict[str, Any]:
    normalized_text = _text(text)
    lowered = normalized_text.lower()
    complaint_hits = _hits(normalized_text, COMPLAINT_TERMS)
    unresolved_hits = _hits(normalized_text, UNRESOLVED_TERMS)
    escalation_hits = _hits(normalized_text, ESCALATION_TERMS)
    support_hits = _hits(normalized_text, SUPPORT_TERMS)
    intensity_hits = _hits(normalized_text, NEGATIVE_INTENSIFIERS)
    severe_dissatisfaction_hits = _hits(normalized_text, SEVERE_DISSATISFACTION_TERMS)

    owner_reply_present = bool(_text(owner_reply_text) or _text(owner_reply_date))
    reply_hits: list[str] = []
    if owner_reply_present and owner_reply_text:
        reply_hits = _hits(_text(owner_reply_text), OWNER_REPLY_TERMS)

    neg_bias = 0.0
    if sentiment_label == "neg":
        neg_bias += 0.35
    elif sentiment_label == "neu":
        neg_bias += 0.10

    if rating is not None:
        try:
            if float(rating) <= 2:
                neg_bias += 0.25
            elif float(rating) == 3:
                neg_bias += 0.08
        except (TypeError, ValueError):
            pass

    complaint_score = min(
        1.0,
        0.15
        + 0.22 * len(complaint_hits)
        + 0.10 * len(support_hits)
        + 0.06 * len(intensity_hits)
        + 0.16 * len(severe_dissatisfaction_hits)
        + neg_bias,
    )

    unresolved_score = min(
        1.0,
        0.05
        + 0.25 * len(unresolved_hits)
        + 0.12 * len(support_hits)
        + 0.18 * int(not owner_reply_present and complaint_score >= 0.45)
        + 0.08 * int(broad_theme is not None and "Customer support" in broad_theme),
    )

    escalation_score = min(
        1.0,
        0.03
        + 0.28 * len(escalation_hits)
        + 0.12 * int(broad_theme is not None and "Scam / Fake listing / Trust" in broad_theme)
        + 0.08 * int("refund" in lowered or "退款" in normalized_text),
    )

    if escalation_score >= 0.38 or unresolved_score >= 0.55:
        state = "unresolved_or_escalated"
    elif complaint_score >= 0.45:
        state = "complaint"
    else:
        state = "general_opinion"

    evidence_terms = sorted(
        set(
            complaint_hits
            + unresolved_hits
            + escalation_hits
            + support_hits
            + intensity_hits
            + severe_dissatisfaction_hits
        )
    )

    reason_parts = []
    if complaint_hits:
        reason_parts.append(f"complaint terms: {', '.join(complaint_hits)}")
    if unresolved_hits:
        reason_parts.append(f"unresolved cues: {', '.join(unresolved_hits)}")
    if escalation_hits:
        reason_parts.append(f"escalation cues: {', '.join(escalation_hits)}")
    if support_hits:
        reason_parts.append(f"support cues: {', '.join(support_hits)}")
    if severe_dissatisfaction_hits:
        reason_parts.append(f"severe dissatisfaction cues: {', '.join(severe_dissatisfaction_hits)}")
    if not owner_reply_present:
        reason_parts.append("no owner reply metadata")
    if owner_reply_present and reply_hits:
        reason_parts.append(f"owner reply cues: {', '.join(reply_hits)}")
    if not reason_parts:
        reason_parts.append("negative tone without explicit complaint intent")

    emotion = tag_emotions(
        normalized_text,
        sentiment_label=sentiment_label,
        complaint_state=state,
        broad_theme=broad_theme,
    )

    return {
        "complaint_state": state,
        "complaint_score": round(complaint_score, 3),
        "unresolved_score": round(unresolved_score, 3),
        "escalation_score": round(escalation_score, 3),
        "state_reason": "; ".join(reason_parts),
        "owner_reply_present": owner_reply_present,
        "complaint_terms": complaint_hits,
        "unresolved_terms": unresolved_hits,
        "escalation_terms": escalation_hits,
        "support_terms": support_hits,
        "evidence_terms": evidence_terms,
        **emotion,
    }


def analyze_reviews(
    reviews_df: pd.DataFrame,
    theme_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    reviews = reviews_df.copy()
    if theme_df is not None and not theme_df.empty and "review_id" in theme_df.columns:
        theme_columns = [column for column in theme_df.columns if column in {"review_id", "broad_theme", "topic", "topic_confidence"}]
        reviews = reviews.merge(theme_df[theme_columns].drop_duplicates(subset=["review_id"]), on="review_id", how="left")

    rows = []
    for _, row in reviews.iterrows():
        theme_name = row.get("broad_theme")
        result = classify_complaint_state(
            text=row.get("text"),
            sentiment_label=row.get("label"),
            rating=row.get("rating"),
            broad_theme=theme_name if pd.notna(theme_name) else None,
            owner_reply_text=row.get("reply_text"),
            owner_reply_date=row.get("reply_date"),
        )
        rows.append(
            {
                "review_uid": stable_review_uid(row),
                "text_hash": text_hash(row.get("text")),
                "input_signature": complaint_input_signature(row),
                "review_id": row.get("review_id"),
                "source_review_id": row.get("source_review_id"),
                "platform": row.get("platform"),
                "item_name": row.get("item_name"),
                "location": row.get("location"),
                "country": row.get("country"),
                "date": row.get("date"),
                "rating": row.get("rating"),
                "sentiment_label": row.get("label"),
                "broad_theme": theme_name,
                **result,
            }
        )

    return pd.DataFrame(rows)
