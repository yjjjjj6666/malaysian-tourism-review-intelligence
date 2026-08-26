"""
Build weak complaint-topic labels from Tier 1 Malaysia-local venue reviews.

Scope:
- Only use weak-negative reviews from the Tier 1 venue corpus
- Assign one complaint topic using multilingual keyword rules
- Output a weakly labeled complaint-train pool for later model training

Current complaint labels:
- food
- service
- facility_condition
- cleanliness
- value
- location_access
- other
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/tier1/tier1_malaysia_venue_langtagged_v2.parquet"
GOLD_TEXTS = ROOT / "data/complaint_gold/complaint_gold_all_round1.csv"
OUT = ROOT / "data/complaint_weak"
OUT.mkdir(parents=True, exist_ok=True)


TOPIC_PATTERNS = {
    "food": [
        r"\bfood\b", r"\btaste\b", r"\btasteless\b", r"\bsalty\b", r"\bbland\b", r"\bcold\b",
        r"\bundercooked\b", r"\bovercooked\b", r"\bportion\b", r"\bserving\b", r"\bdish\b",
        r"\bmeal\b", r"\bmenu\b", r"\blacksa\b", r"\bnasi\b", r"\bdim sum\b", r"\bporridge\b",
        r"\bsedap\b", r"\btak sedap\b", r"\bx sedap\b", r"\bmakanan\b", r"\brasa\b",
        r"\b不好吃\b", r"\b难吃\b", r"\b太咸\b", r"\b没味道\b", r"\b食物\b", r"\b味道\b",
        r"\b月光河\b", r"\b虾饺\b", r"\b烧卖\b",
    ],
    "service": [
        r"\bstaff\b", r"\bwaiter\b", r"\bwaitress\b", r"\bserver\b", r"\bservice\b",
        r"\brude\b", r"\bslow\b", r"\bignored\b", r"\battitude\b", r"\bqueue\b",
        r"\bmanager\b", r"\bcomplain(?:ed)?\b", r"\bnot helpful\b", r"\bunfriendly\b",
        r"\blambat\b", r"\bkakitangan\b", r"\bpelayan\b", r"\bservis\b", r"\bbiadab\b",
        r"\b服务\b", r"\b服务员\b", r"\b态度\b", r"\b上菜慢\b", r"\b没人理\b", r"\b翻白眼\b",
    ],
    "facility_condition": [
        r"\broom\b", r"\bair ?con\b", r"\baircond\b", r"\bac\b", r"\bbed\b", r"\bbathroom\b",
        r"\btoilet\b", r"\bshower\b", r"\bwater heater\b", r"\belevator\b", r"\blift\b",
        r"\bfacilit(?:y|ies)\b", r"\bbroken\b", r"\bmaintenance\b", r"\bseat\b",
        r"\bchair\b", r"\btable\b", r"\bparking machine\b", r"\brosak\b", r"\bbilik\b",
        r"\btandas\b", r"\bkemudahan\b", r"\b房间\b", r"\b空调\b", r"\b厕所\b", r"\b设备\b",
        r"\b设施\b", r"\b坏了\b", r"\b不能用\b",
    ],
    "cleanliness": [
        r"\bdirty\b", r"\bfilthy\b", r"\bsmell(?:y)?\b", r"\bsmelly\b", r"\bstain(?:ed)?\b",
        r"\bdusty\b", r"\bmold\b", r"\bmould\b", r"\bcockroach\b", r"\binsect\b", r"\bhair\b",
        r"\bunclean\b", r"\b卫生\b", r"\b脏\b", r"\b很脏\b", r"\b臭\b", r"\b异味\b",
        r"\bdirty toilet\b", r"\bkotor\b", r"\bberbau\b", r"\blipas\b", r"\btak bersih\b",
    ],
    "value": [
        r"\bexpensive\b", r"\boverpriced\b", r"\bpricey\b", r"\bnot worth\b", r"\bworth the money\b",
        r"\btoo pricey\b", r"\bhidden charge\b", r"\bcharges\b", r"\bprice\b", r"\bcost\b",
        r"\bmahal\b", r"\bberbaloi\b", r"\btidak berbaloi\b", r"\bharga\b", r"\b贵\b", r"\b太贵\b",
        r"\b不值\b", r"\b性价比\b", r"\b收费\b",
    ],
    "location_access": [
        r"\bparking\b", r"\bhard to find\b", r"\binconvenient\b", r"\bfar\b", r"\baccess\b",
        r"\bentrance\b", r"\bentry\b", r"\bticket\b", r"\bqueue\b", r"\bcrowd(?:ed)?\b",
        r"\bjam\b", r"\btraffic\b", r"\bparkir\b", r"\bsusah cari\b", r"\bsusah parking\b",
        r"\b位置\b", r"\b停车\b", r"\b排队\b", r"\b门票\b", r"\b检票\b", r"\b入场\b",
    ],
}

TOPIC_ORDER = [
    "cleanliness",
    "facility_condition",
    "service",
    "food",
    "value",
    "location_access",
]


def normalize_rating(rating, source):
    try:
        x = float(rating)
    except (TypeError, ValueError):
        return None
    if source == "booking_hf_malaysia":
        x = x / 2.0
    return x


def rating_to_weak_sent(rating_norm):
    if rating_norm is None or pd.isna(rating_norm):
        return None
    if rating_norm >= 4.0:
        return "pos"
    if rating_norm <= 2.0:
        return "neg"
    if 2.5 <= rating_norm <= 3.5:
        return "neu"
    return None


def classify_topic(text: str) -> tuple[str, int]:
    text = str(text).lower()
    scores = {}
    for topic, patterns in TOPIC_PATTERNS.items():
        hit = 0
        for pat in patterns:
            if re.search(pat, text, flags=re.IGNORECASE):
                hit += 1
        scores[topic] = hit

    best_score = max(scores.values()) if scores else 0
    if best_score <= 0:
        return "other", 0

    best_topics = [k for k, v in scores.items() if v == best_score]
    for topic in TOPIC_ORDER:
        if topic in best_topics:
            return topic, best_score
    return best_topics[0], best_score


def main():
    df = pd.read_parquet(SRC)
    gold = pd.read_csv(GOLD_TEXTS, encoding="utf-8-sig")
    gold_texts = set(gold["text"].astype(str))

    df["rating_norm"] = [normalize_rating(r, s) for r, s in zip(df["rating"], df["source"])]
    df["weak_sent"] = df["rating_norm"].apply(rating_to_weak_sent)
    df = df[df["weak_sent"] == "neg"].copy()
    df = df[~df["text"].isin(gold_texts)].copy()

    topics, hits = [], []
    for text in df["text"].astype(str):
        t, h = classify_topic(text)
        topics.append(t)
        hits.append(h)
    df["complaint_topic_weak"] = topics
    df["rule_hit_count"] = hits
    df["lang_group_final"] = df["detected_lang_v2"].map(
        lambda x: "ms_related" if str(x) in {"ms", "mixed", "code_switched"} else str(x)
    )

    out_cols = [
        "text",
        "rating",
        "rating_norm",
        "source",
        "domain",
        "item_name",
        "city",
        "country",
        "detected_lang_v2",
        "lang_group_final",
        "weak_sent",
        "complaint_topic_weak",
        "rule_hit_count",
    ]
    out = df[out_cols].copy().reset_index(drop=True)

    out_csv = OUT / "complaint_weak_train_round1.csv"
    out_parquet = OUT / "complaint_weak_train_round1.parquet"
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    out.to_parquet(out_parquet, index=False)

    summary = []
    summary.append("# Complaint Weak Labels Round 1\n")
    summary.append(f"Rows: {len(out):,}\n")
    summary.append("## Topic distribution\n")
    for k, v in Counter(out["complaint_topic_weak"]).most_common():
        summary.append(f"- {k}: {v}")
    summary.append("\n## Lang group distribution\n")
    for k, v in Counter(out["lang_group_final"]).most_common():
        summary.append(f"- {k}: {v}")
    summary.append("\n## Topic x lang group\n")
    summary.append("```\n" + pd.crosstab(out["lang_group_final"], out["complaint_topic_weak"]).to_string() + "\n```")
    summary.append("\n## Topic x domain\n")
    summary.append("```\n" + pd.crosstab(out["domain"], out["complaint_topic_weak"]).to_string() + "\n```")
    (OUT / "SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")

    print(f"[done] -> {out_csv} ({len(out)} rows)")
    print(f"[done] -> {out_parquet}")
    print(f"[done] -> {OUT / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
