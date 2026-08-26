from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path

import pandas as pd

from build_complaint_weak_labels import classify_topic, normalize_rating, rating_to_weak_sent


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "annotation_packs" / f"complaint_topic_round3_targeted_{date.today().isoformat()}"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]

TARGETS = {
    "topic_cleanliness_weak": 70,
    "topic_facility_condition_weak": 70,
    "topic_value_weak": 70,
    "topic_other_weak": 50,
    "hotel_low_rating": 120,
    "ms_related_low_rating": 100,
}


def norm_text(text: object) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def text_hash(text: object) -> str:
    return hashlib.sha1(norm_text(text).encode("utf-8")).hexdigest()


def add_common_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in [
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
        "weak_topic",
        "rule_hit_count",
        "source_bucket",
        "candidate_reason",
    ]:
        if col not in out.columns:
            out[col] = ""
    return out


def sample_n(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    return df.sample(n=n, random_state=seed).copy()


def load_gold_text_hashes() -> set[str]:
    gold_path = ROOT / "data" / "complaint_gold_round2" / "complaint_gold_all_round2.csv"
    gold = pd.read_csv(gold_path)
    return set(gold["text"].dropna().map(text_hash))


def weak_topic_candidates(gold_hashes: set[str]) -> list[pd.DataFrame]:
    weak_path = ROOT / "data" / "complaint_weak" / "complaint_weak_train_round1.csv"
    weak = pd.read_csv(weak_path)
    weak = weak.dropna(subset=["text", "complaint_topic_weak"]).copy()
    weak["text_hash"] = weak["text"].map(text_hash)
    weak = weak[~weak["text_hash"].isin(gold_hashes)]
    weak = weak[weak["weak_sent"].eq("neg")]
    weak["weak_topic"] = weak["complaint_topic_weak"]

    buckets = []
    topic_map = {
        "topic_cleanliness_weak": "cleanliness",
        "topic_facility_condition_weak": "facility_condition",
        "topic_value_weak": "value",
        "topic_other_weak": "other",
    }
    for bucket, topic in topic_map.items():
        g = weak[weak["weak_topic"].eq(topic)].copy()
        if topic != "other":
            g = g[g["rule_hit_count"].fillna(0).astype(int) >= 1]
        g["source_bucket"] = bucket
        g["candidate_reason"] = f"weak complaint-topic rule predicted {topic}; target class is underrepresented in current gold"
        buckets.append(sample_n(g, TARGETS[bucket]))
    return buckets


def tier1_candidates(gold_hashes: set[str]) -> list[pd.DataFrame]:
    tier1_path = ROOT / "data" / "tier1" / "tier1_malaysia_venue_langtagged_v2.parquet"
    df = pd.read_parquet(
        tier1_path,
        columns=[
            "text",
            "rating",
            "source",
            "domain",
            "item_name",
            "city",
            "country",
            "detected_lang_v2",
        ],
    )
    df = df.dropna(subset=["text"]).copy()
    df["text_hash"] = df["text"].map(text_hash)
    df = df[~df["text_hash"].isin(gold_hashes)]
    df["rating_norm"] = [normalize_rating(r, s) for r, s in zip(df["rating"], df["source"])]
    df["weak_sent"] = df["rating_norm"].apply(rating_to_weak_sent)
    df["lang_group_final"] = df["detected_lang_v2"].map(
        lambda x: "ms_related" if str(x) in {"ms", "code_switched"} else str(x)
    )

    hotel = df[df["domain"].eq("hotel") & df["rating_norm"].le(3.5)].copy()
    hotel_predicted = [classify_topic(x) for x in hotel["text"].astype(str)]
    hotel["weak_topic"] = [x[0] for x in hotel_predicted]
    hotel["rule_hit_count"] = [x[1] for x in hotel_predicted]
    hotel = hotel.sort_values(["rule_hit_count", "rating_norm"], ascending=[False, True])
    hotel["source_bucket"] = "hotel_low_rating"
    hotel["candidate_reason"] = "hotel-domain low or mid rating candidate; hotel complaint gold is currently underrepresented"

    ms_related = df[
        df["detected_lang_v2"].isin(["ms", "code_switched"]) & df["rating_norm"].le(3.5)
    ].copy()
    ms_predicted = [classify_topic(x) for x in ms_related["text"].astype(str)]
    ms_related["weak_topic"] = [x[0] for x in ms_predicted]
    ms_related["rule_hit_count"] = [x[1] for x in ms_predicted]
    ms_related = ms_related.sort_values(["rule_hit_count", "rating_norm"], ascending=[False, True])
    ms_related["source_bucket"] = "ms_related_low_rating"
    ms_related["candidate_reason"] = "Malay-related or code-switched low/mid rating candidate; ms_related gold is currently underrepresented"

    return [
        sample_n(hotel, TARGETS["hotel_low_rating"]),
        sample_n(ms_related, TARGETS["ms_related_low_rating"]),
    ]


def build_pack() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gold_hashes = load_gold_text_hashes()

    parts = []
    parts.extend(weak_topic_candidates(gold_hashes))
    parts.extend(tier1_candidates(gold_hashes))

    pack = pd.concat(parts, ignore_index=True)
    pack = add_common_columns(pack)
    pack["text_hash"] = pack["text"].map(text_hash)
    pack = pack.drop_duplicates(subset=["text_hash"], keep="first").reset_index(drop=True)

    pack.insert(0, "candidate_id", [f"R3_{i:04d}" for i in range(1, len(pack) + 1)])
    pack["verified_lang"] = ""
    pack["verified_sentiment"] = ""
    pack["verified_complaint_topic"] = ""
    pack["notes"] = ""

    out_cols = [
        "candidate_id",
        "source_bucket",
        "candidate_reason",
        "verified_lang",
        "verified_sentiment",
        "verified_complaint_topic",
        "notes",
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
        "weak_topic",
        "rule_hit_count",
        "text_hash",
    ]
    pack = pack[out_cols]

    csv_path = OUT_DIR / "round3_targeted_annotation_pack.csv"
    pack.to_csv(csv_path, index=False, encoding="utf-8-sig")

    xlsx_path = OUT_DIR / "round3_targeted_annotation_pack.xlsx"
    try:
        pack.to_excel(xlsx_path, index=False)
    except Exception:
        xlsx_path = None

    summary = {
        "rows": int(len(pack)),
        "output_csv": str(csv_path),
        "output_xlsx": str(xlsx_path) if xlsx_path else None,
        "source_bucket_distribution": pack["source_bucket"].value_counts().to_dict(),
        "weak_topic_distribution": pack["weak_topic"].value_counts().to_dict(),
        "domain_distribution": pack["domain"].value_counts(dropna=False).to_dict(),
        "language_distribution": pack["lang_group_final"].value_counts(dropna=False).to_dict(),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    readme = f"""# Complaint Topic Round 3 Targeted Annotation Pack

Purpose: expand manually verified gold data for the weakest parts of the thesis dataset.

Rows: {len(pack)}

## What to fill

Only fill these columns:

- verified_lang
- verified_sentiment
- verified_complaint_topic
- notes, optional

## Labels

verified_sentiment:

- neg
- neu
- pos

verified_complaint_topic, only when verified_sentiment = neg:

- food
- service
- facility_condition
- cleanliness
- value
- location_access
- other

Leave verified_complaint_topic blank if the row is not a negative complaint.

## Why this pack exists

This is not random expansion. It targets current gold-data weaknesses:

- small complaint-topic classes: cleanliness, facility_condition, value, other
- hotel-domain negative complaints
- Malay-related / English-Malay code-switched negative candidates

## Source bucket distribution

```
{pack["source_bucket"].value_counts().to_string()}
```

## Weak topic distribution

```
{pack["weak_topic"].value_counts().to_string()}
```

## Important

This pack does not use the deleted contaminated Ctrip auto-discovery data.
It uses only existing Malaysia-local Tier 1 venue data and existing weak complaint-topic labels.
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    return OUT_DIR


if __name__ == "__main__":
    out = build_pack()
    print(f"Round 3 targeted annotation pack ready: {out}")
