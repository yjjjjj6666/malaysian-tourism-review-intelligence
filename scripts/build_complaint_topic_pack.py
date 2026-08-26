"""
Build a complaint-focused annotation pack aligned with the thesis title:

    Multilingual Sentiment Analysis and Complaint Topic Identification
    in Malaysian Tourism Reviews

This script does NOT sample all reviews. It only samples complaint candidates,
defined here as low-rating venue reviews (weak negative by rating).

Why this exists:
1. The current 449-row gold pack is useful for sentiment, but only 60 rows are
   negative complaints.
2. The current Route-B v2 training only covers sentiment, not complaint topic.
3. The thesis title explicitly requires complaint topic identification, so we
   need a complaint-focused gold pack.

Outputs:
  results/annotation_packs/complaint_topic_round1/
    - complaint_topic_pack.csv
    - complaint_seed_from_existing_gold.csv
    - CODEBOOK.md
    - README.md
    - distribution.md
"""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TIER1 = ROOT / "data/tier1/tier1_malaysia_venue_langtagged_v2.parquet"
OLD_GOLD = ROOT / "results/annotation_packs/tier1_eval_2026-04-22/tier1_eval_pack.csv"
OUT = ROOT / "results/annotation_packs/complaint_topic_round1"
OUT.mkdir(parents=True, exist_ok=True)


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


def lang_group(x: str) -> str | None:
    x = str(x)
    if x == "en":
        return "en"
    if x == "zh":
        return "zh"
    if x in {"ms", "code_switched"}:
        return "ms_related"
    return None


def map_existing_theme_to_complaint(theme: str) -> str:
    theme = str(theme).strip().lower()
    mapping = {
        "food": "food",
        "service": "service",
        "room": "facility_condition",
        "cleanliness": "cleanliness",
        "value": "value",
        "location": "location_access",
        "ambiance": "other",
        "experience": "other",
        "other": "other",
    }
    return mapping.get(theme, "other")


def write_codebook():
    text = """# Complaint Topic Codebook

This codebook is ONLY for complaint-topic identification.
You are labeling complaint topics, not general positive themes.

Use these labels:

- `food`: taste, freshness, portion, wrong order, undercooked food, over-salty, poor ingredients
- `service`: rude staff, slow service, ignored complaints, poor attitude, queue handling
- `facility_condition`: room, air-conditioning, bed, bathroom hardware, broken facilities, damaged seating,
  poor maintenance, malfunctioning venue equipment or physical infrastructure
- `cleanliness`: dirty tableware, dirty room, insects, smell, unclean bathroom or dining area
- `value`: overpriced, hidden charges, unfair pricing, poor value for money
- `location_access`: hard to find, bad access, parking issues, inconvenient location, entry/ticket/queue
  issues for attractions when the complaint is mainly about getting in or managing access
- `other`: complaint exists but does not fit the above

Rules:

1. Only label the MAIN complaint.
2. If a review mentions multiple problems, choose the one emphasized most strongly.
3. "Unresolved complaint" is NOT a separate class. Label the actual complaint topic.
4. If the review is not truly negative, change `verified_sentiment` accordingly and then
   still choose the most relevant topic or `other`.
5. Mixed-language reviews are normal in Malaysia. Judge by meaning, not by language purity.
6. For attraction reviews, queueing/ticket/entry complaints are TEMPORARILY grouped into
   `location_access` in this round. If attraction data later becomes large enough, we can
   split this into a separate `ticketing_queue` label in a later round.

Examples:

- "Food was cold and tasteless." -> `food`
- "Staff ignored us for 30 minutes." -> `service`
- "Aircond not working, room too hot." -> `facility_condition`
- "Toilet was dirty and smelled terrible." -> `cleanliness`
- "Too expensive for such a small portion." -> `value`
- "Parking impossible, very hard to access." -> `location_access`
- "Queue too long, ticket check chaotic, entry management poor." -> `location_access`
- "Terrible experience overall, never coming back." -> `other`
"""
    (OUT / "CODEBOOK.md").write_text(text, encoding="utf-8")


def write_readme(total_pack: int, seed_rows: int):
    text = f"""# Complaint Topic Pack

This folder contains the first complaint-focused annotation pack aligned with the thesis title.

Files:
- `complaint_topic_pack.csv`: new complaint candidates sampled from the 430k Malaysia-local venue corpus
- `complaint_seed_from_existing_gold.csv`: the negative subset mapped from the existing 449-row gold pack
- `CODEBOOK.md`: complaint-topic taxonomy
- `distribution.md`: language/source/domain summary

How to annotate:
1. Open `CODEBOOK.md` first.
2. Open `complaint_topic_pack.csv`.
3. Fill these columns manually:
   - `verified_lang`
   - `verified_sentiment`
   - `verified_complaint_topic`
   - `notes` (optional)

Current complaint-topic labels:
- `food`
- `service`
- `facility_condition`
- `cleanliness`
- `value`
- `location_access`
- `other`

Annotation strategy:
- This pack is complaint-only by design: it samples low-rating reviews first.
- Language groups are operationalized as:
  - `en`
  - `zh`
  - `ms_related` = pure Malay + Malay-English code-switched reviews
- Attraction-style ticket / queue / entry complaints currently go into `location_access`
  in this round.

Current scale:
- New complaint candidates: {total_pack}
- Existing mapped complaint seeds from old gold: {seed_rows}
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main():
    rng = random.Random(42)

    tier1 = pd.read_parquet(TIER1)
    gold = pd.read_csv(OLD_GOLD, encoding="utf-8-sig")

    # Reuse existing complaint seeds from the 449-row gold pack.
    gold_neg = gold[gold["verified_sentiment"] == "neg"].copy()
    gold_neg["complaint_lang_group"] = gold_neg["verified_lang"].map(
        lambda x: "ms_related" if x in {"ms", "mixed"} else x
    )
    gold_neg["verified_complaint_topic"] = gold_neg["verified_theme"].apply(
        map_existing_theme_to_complaint
    )
    gold_seed = gold_neg[
        [
            "verified_lang",
            "complaint_lang_group",
            "verified_sentiment",
            "verified_theme",
            "verified_complaint_topic",
            "source",
            "domain",
            "item_name",
            "city",
            "rating",
            "text",
        ]
    ].copy()
    gold_seed.to_csv(
        OUT / "complaint_seed_from_existing_gold.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Build new complaint candidate pool from Tier 1.
    tier1["rating_norm"] = [
        normalize_rating(r, s) for r, s in zip(tier1["rating"], tier1["source"])
    ]
    tier1["weak_sent"] = tier1["rating_norm"].apply(rating_to_weak_sent)
    tier1["complaint_lang_group"] = tier1["detected_lang_v2"].apply(lang_group)

    old_texts = set(gold["text"].astype(str))
    pool = tier1[
        (tier1["weak_sent"] == "neg")
        & (tier1["complaint_lang_group"].notna())
        & (~tier1["text"].isin(old_texts))
    ].copy()

    # Sampling targets:
    # - Keep all zh and all ms_related, because these are scarce and valuable.
    # - For en, keep a manageable but still journal-useful slice.
    # - Force all hotel complaints in, because current complaint pool is too restaurant-heavy.
    en = pool[pool["complaint_lang_group"] == "en"].copy()
    zh = pool[pool["complaint_lang_group"] == "zh"].copy()
    msr = pool[pool["complaint_lang_group"] == "ms_related"].copy()

    en_hotel = en[en["domain"] == "hotel"].copy()
    en_rest = en[en["domain"] != "hotel"].copy()

    target_en_total = 420
    take_en_hotel = en_hotel
    remaining_en = max(0, target_en_total - len(take_en_hotel))
    take_en_rest = (
        en_rest.sample(n=min(len(en_rest), remaining_en), random_state=rng.randint(0, 2**31))
        if remaining_en > 0
        else en_rest.head(0)
    )

    pack = pd.concat([take_en_hotel, take_en_rest, zh, msr], ignore_index=True)
    pack = pack.drop_duplicates(subset=["text"]).reset_index(drop=True)

    pack["verified_lang"] = ""
    pack["verified_sentiment"] = ""
    pack["verified_complaint_topic"] = ""
    pack["notes"] = ""

    pack = pack.sample(frac=1.0, random_state=7).reset_index(drop=True)
    pack.insert(0, "row_num", range(1, len(pack) + 1))

    front = [
        "row_num",
        "complaint_lang_group",
        "detected_lang_v2",
        "weak_sent",
        "verified_lang",
        "verified_sentiment",
        "verified_complaint_topic",
        "notes",
        "text",
        "rating",
        "source",
        "domain",
        "item_name",
        "city",
    ]
    rest = [c for c in pack.columns if c not in front]
    pack = pack[front + rest]

    pack_path = OUT / "complaint_topic_pack.csv"
    pack.to_csv(pack_path, index=False, encoding="utf-8-sig")

    report = []
    report.append("# Complaint Topic Candidate Pack\n")
    report.append(f"Total new complaint candidates: {len(pack)}\n")
    report.append("## By complaint language group\n")
    for k, v in Counter(pack["complaint_lang_group"]).most_common():
        report.append(f"- {k}: {v}")
    report.append("\n## By source\n")
    for k, v in Counter(pack["source"]).most_common():
        report.append(f"- {k}: {v}")
    report.append("\n## By domain\n")
    for k, v in Counter(pack["domain"]).most_common():
        report.append(f"- {k}: {v}")
    report.append("\n## Cross-tab: lang group x domain\n")
    report.append("```\n" + pd.crosstab(pack["complaint_lang_group"], pack["domain"]).to_string() + "\n```")
    report.append("\n## Existing complaint seeds from old gold\n")
    report.append(f"- rows: {len(gold_seed)}")
    report.append("```\n" + pd.crosstab(gold_seed["complaint_lang_group"], gold_seed["verified_complaint_topic"]).to_string() + "\n```")
    (OUT / "distribution.md").write_text("\n".join(report), encoding="utf-8")

    write_codebook()
    write_readme(len(pack), len(gold_seed))

    print(f"[done] -> {pack_path} ({len(pack)} rows)")
    print(f"[done] -> {OUT / 'complaint_seed_from_existing_gold.csv'} ({len(gold_seed)} rows)")
    print(f"[done] -> {OUT / 'distribution.md'}")
    print(f"[done] -> {OUT / 'CODEBOOK.md'}")
    print(f"[done] -> {OUT / 'README.md'}")


if __name__ == "__main__":
    main()
