from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "annotation_packs" / "complaint_topic_round3_2026-04-23"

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
    "cleanliness": 450,
    "facility_condition": 450,
    "value": 450,
    "location_access": 450,
    "service": 350,
    "food": 300,
    "other": 550,
}

KEYWORDS = {
    "cleanliness": [
        "dirty", "filthy", "unclean", "smelly", "smell", "stink", "hygiene",
        "mold", "mould", "cockroach", "roach", "insect", "bug", "dust", "stain",
        "toilet", "bathroom", "kotor", "bau", "tandas", "lipas", "habuk",
        "脏", "髒", "臭", "卫生", "衛生", "厕所", "廁所", "垃圾", "蟑螂", "虫",
        "发霉", "發霉", "污", "异味", "異味",
    ],
    "facility_condition": [
        "broken", "old", "dated", "maintenance", "malfunction", "damage", "damaged",
        "aircond", "air con", "air-con", "air conditioning", "ac", "lift", "elevator",
        "wifi", "shower", "water heater", "bed", "pillow", "door", "toilet flush",
        "rosak", "buruk", "lama", "bilik", "katil", "pintu", "aircond",
        "坏", "壞", "旧", "舊", "破", "维修", "維修", "设备", "設備", "设施", "設施",
        "空调", "冷气", "電梯", "电梯", "房间", "房間", "床", "热水", "熱水", "损坏", "損壞",
    ],
    "value": [
        "expensive", "overpriced", "pricey", "not worth", "poor value", "value for money",
        "hidden charge", "extra charge", "charged", "bill", "scam", "rip off", "tourist trap",
        "mahal", "harga", "tak berbaloi", "berbaloi", "caj", "bayaran",
        "贵", "貴", "太贵", "太貴", "不值", "价格", "價錢", "价钱", "收费", "收費",
        "票价", "票價", "坑", "宰客", "性价比", "性價比",
    ],
    "location_access": [
        "far", "hard to find", "location", "parking", "traffic", "queue", "crowd", "crowded",
        "waiting", "waited", "access", "entrance", "ticket", "transport", "grab", "taxi",
        "jauh", "parking", "sesak", "beratur", "tiket", "masuk", "trafik",
        "远", "遠", "位置", "停车", "停車", "交通", "排队", "排隊", "队伍", "隊伍",
        "拥挤", "擁擠", "人多", "等", "入场", "入場", "门票", "門票", "找不到",
    ],
    "service": [
        "rude", "slow service", "bad service", "poor service", "staff", "waiter", "waitress",
        "ignored", "attitude", "unfriendly", "manager", "reception", "check in", "check-in",
        "servis", "layanan", "pekerja", "staf", "lambat", "kurang ajar",
        "服务", "服務", "态度", "態度", "工作人员", "工作人員", "员工", "員工",
        "导游", "導遊", "慢", "不理", "差",
    ],
    "food": [
        "food", "taste", "tasteless", "cold food", "portion", "undercooked", "overcooked",
        "stale", "fresh", "not fresh", "salty", "bland", "dish", "meal", "breakfast",
        "makanan", "rasa", "tak sedap", "sejuk", "mentah", "masin", "sarapan",
        "食物", "菜", "饭", "飯", "味道", "难吃", "難吃", "冷", "新鲜", "新鮮",
        "餐", "早餐", "鱼", "魚", "肉", "咸",
    ],
}


def norm_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return re.sub(r"\s+", " ", text.strip().lower())


def text_key(value: object) -> str:
    return hashlib.sha1(norm_text(value).encode("utf-8", errors="ignore")).hexdigest()


def lang_group(row: pd.Series) -> str:
    for col in ["lang_group_final", "detected_lang_v2", "verified_lang", "lang_hint"]:
        if col in row and pd.notna(row[col]):
            val = str(row[col]).strip().lower()
            if val in {"en", "eng", "english"}:
                return "en"
            if val in {"zh", "cn", "chinese", "zh-cn", "zh-tw"}:
                return "zh"
            if val in {"ms", "msa", "malay", "code_switched", "mixed", "ms_related"}:
                return "ms_related"
    text = norm_text(row.get("text", ""))
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    return "en"


def keyword_topic(text: str) -> tuple[str, str, int]:
    lower = norm_text(text)
    hits = {}
    hit_terms = {}
    for topic, terms in KEYWORDS.items():
        topic_hits = [term for term in terms if term.lower() in lower]
        if topic_hits:
            hits[topic] = len(topic_hits)
            hit_terms[topic] = topic_hits[:6]
    if not hits:
        return "other", "", 0
    topic = max(hits, key=lambda k: (hits[k], -LABELS.index(k)))
    return topic, ", ".join(hit_terms[topic]), hits[topic]


def rating_norm(value: object) -> float | None:
    try:
        x = float(value)
    except Exception:
        return None
    if x > 5:
        return round(x / 2, 2)
    return x


def weak_sent_from_rating(value: object) -> str:
    rn = rating_norm(value)
    if rn is None:
        return "unknown"
    if rn <= 2:
        return "neg"
    if rn <= 3:
        return "neu_or_neg"
    return "candidate_by_keyword"


def base_rows(df: pd.DataFrame, source_pool: str, candidate_reason: str) -> pd.DataFrame:
    out = pd.DataFrame()
    out["text"] = df["text"].astype(str)
    out["rating"] = df.get("rating", pd.Series([None] * len(df))).values
    out["rating_norm"] = out["rating"].map(rating_norm)
    out["source"] = df.get("source", pd.Series([""] * len(df))).astype(str).values
    out["domain"] = df.get("domain", pd.Series([""] * len(df))).astype(str).values
    out["item_name"] = df.get("item_name", df.get("poi_name", pd.Series([""] * len(df)))).astype(str).values
    out["city"] = df.get("city", df.get("district_name", pd.Series([""] * len(df)))).astype(str).values
    out["country"] = df.get("country", pd.Series(["Malaysia"] * len(df))).astype(str).values
    out["review_id"] = df.get("review_id", pd.Series([""] * len(df))).astype(str).values
    out["source_pool"] = source_pool
    out["candidate_reason"] = candidate_reason
    out["lang_group_final"] = df.apply(lang_group, axis=1)
    out["weak_sent"] = df.get("weak_sent", df.get("weak_sentiment", out["rating"].map(weak_sent_from_rating))).astype(str).values
    topic_data = out["text"].map(keyword_topic)
    out["candidate_topic"] = [x[0] for x in topic_data]
    out["keyword_hits"] = [x[1] for x in topic_data]
    out["keyword_hit_count"] = [x[2] for x in topic_data]
    if "complaint_topic_weak" in df.columns:
        out["candidate_topic"] = df["complaint_topic_weak"].astype(str).values
        out["candidate_reason"] = candidate_reason + "; weak_topic_rules"
    return out


def sample_by_topic(df: pd.DataFrame, quotas: dict[str, int], seed: int) -> pd.DataFrame:
    parts = []
    used = set()
    for topic, n in quotas.items():
        sub = df[(df["candidate_topic"] == topic) & (~df.index.isin(used))]
        if len(sub) == 0:
            continue
        take = min(n, len(sub))
        picked = sub.sample(take, random_state=seed + len(parts))
        used.update(picked.index)
        parts.append(picked)
    if not parts:
        return pd.DataFrame(columns=df.columns)
    return pd.concat(parts, ignore_index=True)


def frame_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_None_"
    table = df.reset_index()
    table.columns = [str(c) for c in table.columns]
    rows = []
    rows.append("| " + " | ".join(table.columns) + " |")
    rows.append("| " + " | ".join(["---"] * len(table.columns)) + " |")
    for _, row in table.iterrows():
        rows.append("| " + " | ".join(str(row[c]) for c in table.columns) + " |")
    return "\n".join(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    gold = pd.read_csv(ROOT / "data" / "complaint_gold_round2" / "complaint_gold_all_round2.csv")
    gold_keys = set(gold["text"].map(text_key))

    weak = pd.read_parquet(ROOT / "data" / "complaint_weak" / "complaint_weak_train_round1.parquet")
    tier1 = pd.read_parquet(ROOT / "data" / "final" / "tier1_train.parquet")
    ctrip = pd.read_parquet(ROOT / "data" / "ctrip_verified" / "ctrip_verified_malaysia_attractions_clean.parquet")

    weak = weak[~weak["text"].map(text_key).isin(gold_keys)].copy()
    tier1 = tier1[~tier1["text"].map(text_key).isin(gold_keys)].copy()
    ctrip = ctrip[~ctrip["text"].map(text_key).isin(gold_keys)].copy()

    pools = []

    weak_rows = base_rows(weak, "weak_complaint_rules_restaurant", "existing weak complaint topic candidate")
    pools.append(
        sample_by_topic(
            weak_rows,
            {
                "cleanliness": 260,
                "facility_condition": 260,
                "value": 230,
                "location_access": 180,
                "other": 320,
                "service": 160,
                "food": 120,
            },
            3101,
        )
    )

    hotel = tier1[tier1["domain"].astype(str).str.lower().eq("hotel")].copy()
    hotel = hotel[(hotel["sentiment_weak"].astype(str).isin(["neg", "neu"])) | (hotel["rating"].map(rating_norm).fillna(5) <= 3)]
    hotel_rows = base_rows(hotel, "tier1_hotel_low_rating", "hotel domain gap; low rating or neutral-negative")
    pools.append(
        sample_by_topic(
            hotel_rows,
            {
                "cleanliness": 180,
                "facility_condition": 220,
                "value": 120,
                "service": 140,
                "location_access": 80,
                "other": 160,
                "food": 40,
            },
            3201,
        )
    )

    ms = tier1[tier1["detected_lang_v2"].astype(str).isin(["ms", "code_switched"])].copy()
    ms = ms[(ms["sentiment_weak"].astype(str).isin(["neg", "neu"])) | (ms["rating"].map(rating_norm).fillna(5) <= 3)]
    ms_rows = base_rows(ms, "tier1_ms_related_low_rating", "ms_related gap; low rating or neutral-negative")
    pools.append(
        sample_by_topic(
            ms_rows,
            {
                "food": 100,
                "service": 120,
                "value": 90,
                "cleanliness": 80,
                "facility_condition": 80,
                "location_access": 60,
                "other": 170,
            },
            3301,
        )
    )

    zh_venue = tier1[tier1["detected_lang_v2"].astype(str).eq("zh")].copy()
    zh_venue = zh_venue[(zh_venue["sentiment_weak"].astype(str).isin(["neg", "neu"])) | (zh_venue["rating"].map(rating_norm).fillna(5) <= 3)]
    zh_venue_rows = base_rows(zh_venue, "tier1_zh_venue_low_rating", "zh restaurant/hotel gap; low rating or neutral-negative")
    pools.append(
        sample_by_topic(
            zh_venue_rows,
            {
                "food": 70,
                "service": 70,
                "value": 70,
                "cleanliness": 50,
                "facility_condition": 50,
                "location_access": 50,
                "other": 90,
            },
            3401,
        )
    )

    ctrip_rows = base_rows(ctrip, "ctrip_verified_zh_attractions", "verified Malaysia attraction; zh pool")
    ctrip_rows["lang_group_final"] = "zh"
    ctrip_rows["domain"] = "attraction"
    ctrip_priority = ctrip_rows[
        ctrip_rows["weak_sent"].astype(str).isin(["neg", "neu"])
        | (ctrip_rows["candidate_topic"].isin(["value", "location_access", "facility_condition", "cleanliness", "other"]))
    ]
    pools.append(
        sample_by_topic(
            ctrip_priority,
            {
                "location_access": 220,
                "value": 180,
                "facility_condition": 150,
                "cleanliness": 100,
                "service": 80,
                "food": 70,
                "other": 200,
            },
            3501,
        )
    )

    pack = pd.concat(pools, ignore_index=True)
    pack["text_key"] = pack["text"].map(text_key)
    pack = pack.drop_duplicates("text_key").copy()

    # Prefer weak-negative / low rating rows and minority-topic candidates first.
    topic_rank = {t: i for i, t in enumerate(["cleanliness", "other", "facility_condition", "value", "location_access", "service", "food"])}
    lang_rank = {"ms_related": 0, "zh": 1, "en": 2, "other": 3}
    domain_rank = {"hotel": 0, "attraction": 1, "restaurant": 2}
    pack["_topic_rank"] = pack["candidate_topic"].map(topic_rank).fillna(9)
    pack["_lang_rank"] = pack["lang_group_final"].map(lang_rank).fillna(9)
    pack["_domain_rank"] = pack["domain"].map(domain_rank).fillna(9)
    pack["_rating_rank"] = pack["rating_norm"].fillna(9)
    pack = pack.sort_values(["_topic_rank", "_domain_rank", "_lang_rank", "_rating_rank", "keyword_hit_count"], ascending=[True, True, True, True, False])
    pack = pack.drop(columns=["_topic_rank", "_lang_rank", "_domain_rank", "_rating_rank"])

    pack = pack.head(3000).copy()
    pack.insert(0, "round3_id", [f"R3-{i:04d}" for i in range(1, len(pack) + 1)])
    pack.insert(1, "priority_phase", pd.cut(range(len(pack)), bins=[-1, 999, 1999, 2999], labels=["P1_must_label", "P2_strongly_recommended", "P3_extra_if_time"]).astype(str))

    pack["verified_lang"] = ""
    pack["verified_sentiment"] = ""
    pack["verified_complaint_topic"] = ""
    pack["secondary_topic_optional"] = ""
    pack["annotation_confidence"] = ""
    pack["notes"] = ""

    columns = [
        "round3_id",
        "priority_phase",
        "verified_lang",
        "verified_sentiment",
        "verified_complaint_topic",
        "secondary_topic_optional",
        "annotation_confidence",
        "notes",
        "candidate_topic",
        "candidate_reason",
        "keyword_hits",
        "keyword_hit_count",
        "weak_sent",
        "lang_group_final",
        "domain",
        "source_pool",
        "source",
        "item_name",
        "city",
        "country",
        "rating",
        "rating_norm",
        "review_id",
        "text",
        "text_key",
    ]
    pack = pack[columns]

    pack.to_csv(OUT / "round3_annotation_pack.csv", index=False, encoding="utf-8-sig")
    pack.to_json(OUT / "round3_annotation_pack.json", orient="records", force_ascii=False, indent=2)
    pack[pack["priority_phase"].eq("P1_must_label")].to_csv(OUT / "round3_P1_must_label.csv", index=False, encoding="utf-8-sig")
    pack[pack["priority_phase"].eq("P2_strongly_recommended")].to_csv(OUT / "round3_P2_strongly_recommended.csv", index=False, encoding="utf-8-sig")
    pack[pack["priority_phase"].eq("P3_extra_if_time")].to_csv(OUT / "round3_P3_extra_if_time.csv", index=False, encoding="utf-8-sig")

    intake_cols = [
        "external_id",
        "platform",
        "review_url",
        "place_name",
        "domain",
        "city",
        "country",
        "rating",
        "review_date",
        "text",
        "verified_lang",
        "verified_sentiment",
        "verified_complaint_topic",
        "secondary_topic_optional",
        "annotation_confidence",
        "notes",
    ]
    pd.DataFrame(columns=intake_cols).to_csv(OUT / "round3_external_new_reviews_template.csv", index=False, encoding="utf-8-sig")

    def md_table(s: pd.Series) -> str:
        if len(s) == 0:
            return "_None_\n"
        return "\n".join(f"- {idx}: {int(val)}" for idx, val in s.items()) + "\n"

    distribution = [
        "# Round 3 Candidate Distribution",
        "",
        f"- total candidates: {len(pack):,}",
        f"- P1 must-label: {(pack['priority_phase'] == 'P1_must_label').sum():,}",
        f"- P2 strongly recommended: {(pack['priority_phase'] == 'P2_strongly_recommended').sum():,}",
        f"- P3 extra if time: {(pack['priority_phase'] == 'P3_extra_if_time').sum():,}",
        "",
        "## Candidate topic",
        md_table(pack["candidate_topic"].value_counts()),
        "## Language group",
        md_table(pack["lang_group_final"].value_counts()),
        "## Domain",
        md_table(pack["domain"].value_counts()),
        "## Source pool",
        md_table(pack["source_pool"].value_counts()),
        "## Candidate topic x language",
        "",
        frame_to_markdown(pack.pivot_table(index="candidate_topic", columns="lang_group_final", values="round3_id", aggfunc="count", fill_value=0)),
        "",
        "## Candidate topic x domain",
        "",
        frame_to_markdown(pack.pivot_table(index="candidate_topic", columns="domain", values="round3_id", aggfunc="count", fill_value=0)),
        "",
    ]
    (OUT / "distribution.md").write_text("\n".join(distribution), encoding="utf-8")

    codebook = """# Complaint Topic Round 3 Codebook

Use this codebook for Round 3 manual annotation. Label the meaning of the review, not the star rating.

## Sentiment labels

- `neg`: the review contains a real complaint, dissatisfaction, warning, or negative experience.
- `neu`: mixed or factual review without clear complaint.
- `pos`: positive review; no complaint topic should be inferred aggressively.
- `irrelevant`: not a tourism venue review, unreadable, duplicate junk, or not useful.

## Complaint topic labels

- `food`: taste, freshness, portion, wrong order, undercooked food, over-salty, poor ingredients.
- `service`: rude staff, slow service, ignored complaints, poor attitude, check-in/reception/waiter problems.
- `facility_condition`: room, air-conditioning, bed, bathroom hardware, broken facilities, damaged seating, poor maintenance, malfunctioning venue equipment or infrastructure.
- `cleanliness`: dirty tableware, dirty room, insects, smell, unclean bathroom, hygiene problems.
- `value`: overpriced, hidden charges, unfair pricing, poor value for money, scams.
- `location_access`: hard to find, parking, transport, queue, crowding, entry, ticket, access management.
- `other`: a real complaint exists but does not fit the above.

## Rules

1. Fill `verified_lang`, `verified_sentiment`, `verified_complaint_topic`, and `annotation_confidence`.
2. If sentiment is `pos`, `neu`, or `irrelevant`, leave `verified_complaint_topic` blank unless a clear complaint topic is still present.
3. If there are multiple complaints, choose the main complaint as `verified_complaint_topic` and put the second one in `secondary_topic_optional`.
4. For attraction queue, entry, ticket, crowding, and transport complaints, use `location_access`.
5. Do not create new topic labels in Round 3.
6. If unsure, use `annotation_confidence=low` and write a short note.
"""
    (OUT / "CODEBOOK.md").write_text(codebook, encoding="utf-8")

    readme = """# Round 3 Complaint Topic Annotation Pack

This pack is designed to strengthen the thesis dataset for journal-style experiments.

## Why Round 3 exists

Round 2 is usable, but small classes and some language/domain cells are weak:

- `cleanliness` and `other` have too few gold examples.
- hotel complaints are underrepresented.
- `ms_related` is underrepresented.
- English and Malay data are mostly restaurant/hotel, while Chinese has many attractions.

## Recommended workflow

1. Open `round3_annotation_pack.xlsx`.
2. Read the `README` and `CODEBOOK` sheets.
3. Label rows with `priority_phase=P1_must_label` first.
4. Continue with `P2_strongly_recommended`.
5. Use `P3_extra_if_time` only after P1 and P2 are complete.

## Columns to fill

- `verified_lang`
- `verified_sentiment`
- `verified_complaint_topic`
- `secondary_topic_optional`
- `annotation_confidence`
- `notes`

## Important

The `candidate_topic` column is only a retrieval hint. It is not a label. You must overwrite it through the verified columns.

The external template is only for new reviews you manually collect later, especially English attraction or Malay hotel/attraction reviews from reliable Malaysia-local venue pages.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    print(f"Wrote {len(pack):,} candidates to {OUT}")


if __name__ == "__main__":
    main()
