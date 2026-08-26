from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "annotation_packs" / "complaint_topic_round4_critical_2026-04-23"


def norm_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return re.sub(r"\s+", " ", text.strip().lower())


def text_key(value: object) -> str:
    return hashlib.sha1(norm_text(value).encode("utf-8", errors="ignore")).hexdigest()


def pick_text_col(df: pd.DataFrame) -> str:
    for col in ["text", "review"]:
        if col in df.columns:
            return col
    raise KeyError("No text-like column found; expected one of: text, review")


def rating_norm(value: object) -> float | None:
    try:
        x = float(value)
    except Exception:
        return None
    if x > 5:
        return round(x / 2, 2)
    return x


def lang_group(row: pd.Series) -> str:
    for col in ["lang_group_final", "detected_lang_v2", "verified_lang", "lang_hint"]:
        if col in row and pd.notna(row[col]):
            val = str(row[col]).strip().lower()
            if val in {"en", "eng", "english"}:
                return "en"
            if val in {"zh", "cn", "chinese", "zh-cn", "zh-tw"}:
                return "zh"
            if val in {"ms", "malay", "code_switched", "mixed", "ms_related"}:
                return "ms_related"
    text = norm_text(row.get("text", ""))
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    return "en"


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
    out["weak_sent"] = df.get("weak_sent", df.get("weak_sentiment", pd.Series(["unknown"] * len(df)))).astype(str).values
    return out


def save_annotation_pack(df: pd.DataFrame, out_path: Path, id_prefix: str) -> None:
    pack = df.copy()
    pack.insert(0, "pack_id", [f"{id_prefix}-{i:04d}" for i in range(1, len(pack) + 1)])
    pack["verified_lang"] = ""
    pack["verified_sentiment"] = ""
    pack["verified_complaint_topic"] = ""
    pack["secondary_topic_optional"] = ""
    pack["annotation_confidence"] = ""
    pack["notes"] = ""
    cols = [
        "pack_id",
        "verified_lang",
        "verified_sentiment",
        "verified_complaint_topic",
        "secondary_topic_optional",
        "annotation_confidence",
        "notes",
        "lang_group_final",
        "domain",
        "source_pool",
        "candidate_reason",
        "weak_sent",
        "source",
        "item_name",
        "city",
        "country",
        "rating",
        "rating_norm",
        "review_id",
        "text",
    ]
    pack = pack[cols]
    pack.to_csv(out_path, index=False, encoding="utf-8-sig")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    gold = pd.read_csv(ROOT / "data" / "complaint_gold_round3" / "complaint_gold_all_round3.csv")
    gold_keys = set(gold["text"].map(text_key))

    tier1 = pd.read_parquet(ROOT / "data" / "final" / "tier1_train.parquet").copy()
    tier1["text_key"] = tier1["text"].map(text_key)
    tier1 = tier1[~tier1["text_key"].isin(gold_keys)].copy()
    tier1["rating_norm"] = tier1["rating"].map(rating_norm)

    # 1) Exhaust remaining ms-related low-rating candidates.
    ms = tier1[tier1["detected_lang_v2"].astype(str).isin(["ms", "code_switched"])].copy()
    ms = ms[(ms["sentiment_weak"].astype(str).isin(["neg", "neu"])) | (ms["rating_norm"].fillna(5) <= 3)].copy()
    ms_pack = base_rows(ms, "tier1_ms_related_remaining", "all remaining ms_related low-rating / neutral-negative candidates after round3")
    ms_pack = ms_pack.sort_values(["domain", "rating_norm", "source"]).reset_index(drop=True)
    save_annotation_pack(ms_pack, OUT / "ms_related_remaining_exhaustive_pack.csv", "MSR")

    # 2) Natural-distribution audit pack from main Malaysia-local venue pool.
    natural = tier1[(tier1["sentiment_weak"].astype(str).isin(["neg", "neu"])) | (tier1["rating_norm"].fillna(5) <= 3)].copy()
    natural = natural[~natural["detected_lang_v2"].astype(str).isin(["ja", "ko"])].copy()
    natural_rows = base_rows(natural, "tier1_natural_low_rating_random", "random low-rating venue sample for natural-distribution audit; do not use for prevalence claim without caution")
    natural_rows["lang_group_final"] = natural_rows["lang_group_final"].replace({"other": "en"})
    natural_parts = []
    # Approximate natural venue mix, but force a visible hotel slice.
    domain_targets = {"restaurant": 280, "hotel": 120}
    for domain, n in domain_targets.items():
        sub = natural_rows[natural_rows["domain"].astype(str).str.lower().eq(domain)].copy()
        if len(sub) == 0:
            continue
        take = min(n, len(sub))
        natural_parts.append(sub.sample(take, random_state=4100 + len(natural_parts)))
    natural_pack = pd.concat(natural_parts, ignore_index=True)
    save_annotation_pack(natural_pack, OUT / "natural_distribution_audit_pack.csv", "NAT")

    # 3) English-attraction manual collection targets and intake template.
    pois = pd.read_csv(ROOT / "scrapers" / "output" / "ctrip_verified_malaysia_attractions_pois.csv").copy()
    raw = pd.read_csv(ROOT / "scrapers" / "output" / "ctrip_verified_malaysia_attractions_raw.csv").copy()
    poi_col = "poi_name"
    raw_text_col = pick_text_col(raw)
    neg_counts = (
        raw.assign(rating_norm=raw["rating"].map(rating_norm))
        .assign(is_neg=lambda d: d["rating_norm"].fillna(5) <= 2)
        .groupby(poi_col, as_index=False)
        .agg(total_reviews=(raw_text_col, "count"), weak_neg=("is_neg", "sum"))
    )
    pois = pois.merge(neg_counts, on=poi_col, how="left")
    pois["total_reviews"] = pois["total_reviews"].fillna(0).astype(int)
    pois["weak_neg"] = pois["weak_neg"].fillna(0).astype(int)
    pois["priority"] = "P2"
    pois.loc[pois["weak_neg"] >= 10, "priority"] = "P1"
    pois["target_en_reviews_to_collect"] = pois["priority"].map({"P1": 15, "P2": 8})
    pois["suggested_platform_1"] = "Google Maps"
    pois["suggested_platform_2"] = "Tripadvisor"
    pois["collection_note"] = "Collect English reviews only; prioritize neg/neu reviews, then add a few pos reviews for balance."
    poi_cols = [
        "priority",
        "target_en_reviews_to_collect",
        "poi_name",
        "poi_ename",
        "district_name",
        "district_ename",
        "address",
        "total_reviews",
        "weak_neg",
        "suggested_platform_1",
        "suggested_platform_2",
        "page_url",
        "collection_note",
    ]
    for c in poi_cols:
        if c not in pois.columns:
            pois[c] = ""
    pois[poi_cols].sort_values(["priority", "weak_neg", "total_reviews"], ascending=[True, False, False]).to_csv(
        OUT / "en_attraction_verified_poi_targets.csv",
        index=False,
        encoding="utf-8-sig",
    )

    intake_rows = []
    for _, row in pois[poi_cols].iterrows():
        n = int(row["target_en_reviews_to_collect"]) if str(row["target_en_reviews_to_collect"]).strip() else 8
        for i in range(1, n + 1):
            intake_rows.append(
                {
                    "collect_id": f"ENA-{len(intake_rows)+1:04d}",
                    "priority": row["priority"],
                    "poi_name": row["poi_name"],
                    "poi_ename": row["poi_ename"],
                    "district_name": row["district_name"],
                    "platform": "",
                    "review_url": "",
                    "review_id": "",
                    "review_date": "",
                    "rating": "",
                    "text": "",
                    "verified_lang": "",
                    "verified_sentiment": "",
                    "verified_complaint_topic": "",
                    "secondary_topic_optional": "",
                    "annotation_confidence": "",
                    "notes": "",
                }
            )
    pd.DataFrame(intake_rows).to_csv(
        OUT / "en_attraction_manual_intake_template.csv",
        index=False,
        encoding="utf-8-sig",
    )

    readme = f"""# Round 4 Critical Expansion Packs

This folder is for the highest-value supplementary annotation after Round 3.

## Why these packs exist

Round 3 is already strong enough for thesis main experiments, but three academic weaknesses remain:

1. `ms_related` is still small for strong multilingual claims.
2. `attraction` is still almost entirely tied to `zh`, so language and domain are still coupled.
3. Round 3 was targeted sampling, not natural-distribution sampling.

## Files

- `ms_related_remaining_exhaustive_pack.csv`
  Exhaustive low-rating / neutral-negative `ms_related` candidates still left in Tier 1 after Round 3.

- `natural_distribution_audit_pack.csv`
  Random low-rating venue audit pack from the main Malaysia-local corpus.
  Use this to support a more honest discussion of natural-distribution behavior.

- `en_attraction_verified_poi_targets.csv`
  Verified Malaysia attraction POIs to guide manual English review collection.

- `en_attraction_manual_intake_template.csv`
  Intake sheet for the English attraction reviews you collect manually.

## Recommended annotation order

1. Finish `ms_related_remaining_exhaustive_pack.csv` first.
2. Then collect and label `en_attraction_manual_intake_template.csv`.
3. Finally, if you still have time, label `natural_distribution_audit_pack.csv`.

## Strict advice

If your goal is thesis-model credibility, the highest-value addition is **English attraction**.
If your goal is multilingual credibility, the highest-value addition is **ms_related exhaustive completion**.
If your goal is publication defensibility, the highest-value addition is **natural-distribution audit**.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    manifest = pd.DataFrame(
        [
            {"file": "ms_related_remaining_exhaustive_pack.csv", "rows": len(ms_pack), "purpose": "exhaust remaining ms_related low-rating pool"},
            {"file": "natural_distribution_audit_pack.csv", "rows": len(natural_pack), "purpose": "natural-distribution audit sample"},
            {"file": "en_attraction_verified_poi_targets.csv", "rows": len(pois), "purpose": "verified attraction target list for manual English collection"},
            {"file": "en_attraction_manual_intake_template.csv", "rows": len(intake_rows), "purpose": "manual English attraction review intake"},
        ]
    )
    manifest.to_csv(OUT / "manifest.csv", index=False, encoding="utf-8-sig")

    print(f"Wrote critical expansion packs to {OUT}")
    print("ms_related_remaining_exhaustive_pack rows:", len(ms_pack))
    print("natural_distribution_audit_pack rows:", len(natural_pack))
    print("en_attraction target POIs:", len(pois))
    print("en_attraction intake rows:", len(intake_rows))


if __name__ == "__main__":
    main()
