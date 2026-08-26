from __future__ import annotations

import re
from collections import defaultdict


EMOTION_CUES = {
    "praise": [
        "excellent", "amazing", "wonderful", "fantastic", "superb", "brilliant",
        "推荐", "满意", "很好", "棒", "bagus", "terbaik", "cemerlang",
    ],
    "satisfaction": [
        "good", "nice", "clean", "comfortable", "friendly", "pleasant", "worth it",
        "不错", "舒服", "干净", "满意", "selesa", "baik", "berbaloi",
    ],
    "complaint": [
        "problem", "issue", "complaint", "bad experience", "not good", "poor",
        "dirty", "filthy", "unclean", "change hotel", "switch hotel", "never again",
        "问题", "投诉", "糟糕", "差", "很脏", "很差", "换酒店", "不会再来",
        "masalah", "aduan", "teruk", "kotor", "tak bersih", "tukar hotel", "takkan datang lagi",
    ],
    "anger": [
        "furious", "angry", "outrageous", "ridiculous", "worst", "horrible",
        "生气", "气死", "离谱", "最差", "marah", "geram", "terlalu teruk",
    ],
    "frustration": [
        "frustrating", "annoying", "tired of", "wasted time", "still waiting",
        "dirty everywhere", "very dirty", "scared", "afraid", "want to change hotel",
        "失望", "烦", "浪费时间", "一直等", "到处都很脏", "很害怕", "想换酒店",
        "mengecewakan", "menyusahkan", "penat", "takut", "mahu tukar hotel",
    ],
    "disappointment": [
        "disappointed", "let down", "expected better", "not worth", "below expectation",
        "won't stay again", "would not stay again", "will not come back",
        "失望", "不值得", "不如预期", "不会再住", "不会再来",
        "kecewa", "tak berbaloi", "harap lebih baik", "tidak akan berada di sini lagi", "tidak akan datang lagi",
    ],
    "warning_or_trust_risk": [
        "scam", "fake", "fraud", "avoid", "warning", "misleading", "unsafe",
        "诈骗", "虚假", "小心", "别去", "tipu", "penipuan", "awas",
    ],
    "neutral_information": [
        "located", "price", "opening", "service available", "information", "note",
        "位置", "价格", "营业", "信息", "maklumat", "harga", "lokasi",
    ],
}

INTENSIFIERS = {
    "very", "really", "extremely", "too", "so", "超级", "非常", "太", "terlalu", "sangat",
}

NEGATIONS = {"not", "never", "no", "没", "没有", "不", "tak", "tidak", "bukan"}
POSITIVE_EMOTIONS = {"praise", "satisfaction"}
NEGATIVE_EMOTIONS = {"complaint", "anger", "frustration", "disappointment", "warning_or_trust_risk"}

CONTRASTIVE_CONNECTOR_RE = re.compile(
    r"(?i)\b(?:but|however|though|although|yet|tetapi|tapi|namun)\b|但是|可是|但"
)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[\w\u4e00-\u9fff'-]+", text.lower())


def _contains_phrase(text_lower: str, phrase: str) -> bool:
    escaped = re.escape(phrase.lower())
    return re.search(rf"(?<!\w){escaped}(?!\w)", text_lower) is not None


def _cue_hit(text_lower: str, token_set: set[str], cue: str) -> bool:
    cue_lower = cue.lower()
    if " " in cue_lower:
        return _contains_phrase(text_lower, cue_lower)
    if re.search(r"[\u4e00-\u9fff]", cue_lower):
        return cue_lower in text_lower
    return cue_lower in token_set


def _split_weighted_clauses(text: str) -> list[tuple[str, float]]:
    marked = CONTRASTIVE_CONNECTOR_RE.sub(" __CONTRAST__ ", text)
    parts = re.split(r"(__CONTRAST__|[.!?;,，。！？；]+)", marked)
    clauses: list[tuple[str, float]] = []
    next_weight = 1.0
    for part in parts:
        token = part.strip()
        if not token:
            continue
        if token == "__CONTRAST__":
            next_weight = 1.8
            continue
        if re.fullmatch(r"[.!?;,，。！？；]+", token):
            next_weight = 1.0
            continue
        clauses.append((token, next_weight))
        next_weight = 1.0
    return clauses or [(text, 1.0)]


def split_weighted_clauses(text: str) -> list[tuple[str, float]]:
    """Expose clause splitting for other app layers such as Review Lab sentiment aggregation."""
    return _split_weighted_clauses(text)


def _score_clause(text: str, clause_weight: float) -> tuple[dict[str, float], dict[str, list[str]]]:
    text_lower = text.lower()
    tokens = _tokenize(text)
    token_set = set(tokens)
    intensifier_boost = 1.0 + min(0.3, 0.05 * sum(token in INTENSIFIERS for token in tokens))
    negation_count = sum(token in NEGATIONS for token in tokens)

    scores = defaultdict(float)
    evidence = defaultdict(list)

    for emotion, cues in EMOTION_CUES.items():
        for cue in cues:
            if _cue_hit(text_lower, token_set, cue):
                scores[emotion] += 1.0 * clause_weight
                evidence[emotion].append(cue)

    for emotion in ("anger", "frustration", "disappointment", "warning_or_trust_risk"):
        scores[emotion] *= intensifier_boost

    if negation_count and (scores["praise"] > 0 or scores["satisfaction"] > 0):
        scores["complaint"] += 0.8 * clause_weight
        scores["disappointment"] += 0.4 * clause_weight
        scores["praise"] *= 0.5
        scores["satisfaction"] *= 0.35
        evidence["complaint"].append("negated_positive_statement")

    return dict(scores), {key: sorted(set(values)) for key, values in evidence.items()}


def _score_emotions(text: str) -> tuple[dict[str, float], dict[str, list[str]]]:
    scores = defaultdict(float)
    evidence = defaultdict(list)

    for clause, clause_weight in _split_weighted_clauses(text):
        clause_scores, clause_evidence = _score_clause(clause, clause_weight)
        for emotion, score in clause_scores.items():
            scores[emotion] += score
        for emotion, values in clause_evidence.items():
            evidence[emotion].extend(values)

    negative_total = sum(scores[emotion] for emotion in NEGATIVE_EMOTIONS)
    positive_total = sum(scores[emotion] for emotion in POSITIVE_EMOTIONS)
    if negative_total > positive_total:
        scores["praise"] *= 0.35
        scores["satisfaction"] *= 0.25

    return dict(scores), {key: sorted(set(values)) for key, values in evidence.items()}


def tag_emotions(
    text: str,
    sentiment_label: str | None = None,
    complaint_state: str | None = None,
    broad_theme: str | None = None,
) -> dict[str, object]:
    scores, evidence = _score_emotions(text)

    if complaint_state == "unresolved_or_escalated":
        scores["warning_or_trust_risk"] = scores.get("warning_or_trust_risk", 0.0) + 1.2
        scores["frustration"] = scores.get("frustration", 0.0) + 0.6
    elif complaint_state == "complaint":
        scores["complaint"] = scores.get("complaint", 0.0) + 0.8

    if broad_theme and "Scam / Fake listing / Trust" in broad_theme:
        scores["warning_or_trust_risk"] = scores.get("warning_or_trust_risk", 0.0) + 0.8
    if broad_theme and "Customer support" in broad_theme:
        scores["frustration"] = scores.get("frustration", 0.0) + 0.5
    if broad_theme and "Service quality" in broad_theme:
        scores["disappointment"] = scores.get("disappointment", 0.0) + 0.4
    if broad_theme and "Cleanliness" in broad_theme:
        scores["complaint"] = scores.get("complaint", 0.0) + 0.5
        scores["disappointment"] = scores.get("disappointment", 0.0) + 0.4

    if sentiment_label == "pos":
        scores["praise"] = scores.get("praise", 0.0) + 0.5
        scores["satisfaction"] = scores.get("satisfaction", 0.0) + 0.5
    elif sentiment_label == "neg":
        scores["complaint"] = scores.get("complaint", 0.0) + 0.6
        scores["disappointment"] = scores.get("disappointment", 0.0) + 0.4

    negative_total = sum(scores.get(emotion, 0.0) for emotion in NEGATIVE_EMOTIONS)
    positive_total = sum(scores.get(emotion, 0.0) for emotion in POSITIVE_EMOTIONS)
    if negative_total > positive_total:
        scores["praise"] = scores.get("praise", 0.0) * 0.3
        scores["satisfaction"] = scores.get("satisfaction", 0.0) * 0.2

    if not scores:
        return {
            "primary_emotion": "neutral_information",
            "secondary_emotion": None,
            "emotion_confidence": 0.35,
            "emotion_evidence_terms": [],
        }

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    primary_emotion, primary_score = ranked[0]
    secondary_emotion = ranked[1][0] if len(ranked) > 1 and ranked[1][1] > 0 else None
    total = sum(max(score, 0.0) for _, score in ranked) or 1.0
    confidence = round(min(0.95, primary_score / total + 0.35), 3)
    evidence_terms = evidence.get(primary_emotion, [])
    if secondary_emotion:
        evidence_terms = sorted(set(evidence_terms + evidence.get(secondary_emotion, [])))

    return {
        "primary_emotion": primary_emotion,
        "secondary_emotion": secondary_emotion,
        "emotion_confidence": confidence,
        "emotion_evidence_terms": evidence_terms,
    }
