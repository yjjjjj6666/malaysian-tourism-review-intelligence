"""
Merge complaint-topic gold round 1 with verified zh attraction round 2.

Round 1 contains manually verified hotel/restaurant complaints.
Round 2 contains manually verified Chinese Malaysia-local attraction rows from
hand-validated Ctrip POIs.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
ROUND1 = ROOT / "data" / "complaint_gold" / "complaint_gold_all_round1.csv"
ROUND2_ZH = (
    ROOT
    / "results"
    / "annotation_packs"
    / "complaint_topic_round2_verified_zh_attractions_2026-04-23"
    / "zh_attraction_complaint_pack_verified.xlsx"
)
OUT = ROOT / "data" / "complaint_gold_round2"
OUT.mkdir(parents=True, exist_ok=True)

VALID_SENTIMENTS = {"neg", "neu", "pos"}
VALID_TOPICS = {
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
}


def clean_str(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip()


def load_round1() -> pd.DataFrame:
    df = pd.read_csv(ROUND1, encoding="utf-8-sig")
    df = df.copy()
    df["source_pack"] = df.get("source_pack", "complaint_topic_round1").fillna("complaint_topic_round1")
    return df


def load_round2() -> pd.DataFrame:
    df = pd.read_excel(ROUND2_ZH)
    for col in ["verified_lang", "verified_sentiment", "verified_complaint_topic", "text"]:
        df[col] = clean_str(df[col])

    missing = {
        "verified_sentiment": sorted(set(df["verified_sentiment"]) - VALID_SENTIMENTS),
        "verified_complaint_topic": sorted(set(df["verified_complaint_topic"]) - VALID_TOPICS),
    }
    bad = {k: v for k, v in missing.items() if v}
    if bad:
        raise SystemExit(f"Invalid labels in round2: {bad}")
    if df[["verified_lang", "verified_sentiment", "verified_complaint_topic", "text"]].eq("").any().any():
        raise SystemExit("Round2 contains blank required fields")

    out = pd.DataFrame()
    out["row_num"] = pd.NA
    out["complaint_lang_group"] = "zh"
    out["detected_lang_v2"] = "zh"
    out["weak_sent"] = df["weak_sentiment"]
    out["verified_lang"] = df["verified_lang"]
    out["verified_sentiment"] = df["verified_sentiment"]
    out["verified_complaint_topic"] = df["verified_complaint_topic"]
    out["notes"] = df.get("notes", "")
    out["text"] = df["text"]
    out["rating"] = df["rating"]
    out["source"] = df["source"]
    out["domain"] = df["domain"]
    out["item_name"] = df["poi_name"]
    out["city"] = df["district_name"]
    out["lang_hint"] = "zh"
    out["country"] = df["country"]
    out["detected_lang"] = "zh"
    out["lang_confidence"] = pd.NA
    out["rating_norm"] = df["rating"]
    out["source_pack"] = "complaint_topic_round2_verified_zh_attractions"
    out["lang_group_final"] = "zh"
    out["verified_theme"] = pd.NA
    out["page_url"] = df["page_url"]
    out["resolved_url"] = df["resolved_url"]
    out["internal_poi_id"] = df["internal_poi_id"]
    out["review_id"] = df["review_id"]
    out["address"] = df["address"]
    return out


def safe_stratified_split(
    df: pd.DataFrame,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lang_counts = df["lang_group_final"].astype(str).value_counts()
    rare_mask = df["lang_group_final"].astype(str).map(lang_counts).lt(2)
    common = df[~rare_mask].copy()
    rare = df[rare_mask].copy()

    strat = common["lang_group_final"].astype(str) + "__" + common["verified_complaint_topic"].astype(str)
    counts = strat.value_counts()
    strat_safe = strat.where(strat.map(counts).ge(2), common["lang_group_final"].astype(str))
    try:
        val, test = train_test_split(
            common,
            test_size=test_size,
            random_state=random_state,
            stratify=strat_safe,
        )
    except ValueError:
        val, test = train_test_split(
            common,
            test_size=test_size,
            random_state=random_state,
            stratify=common["lang_group_final"],
        )
    if len(rare):
        rare = rare.sample(frac=1, random_state=random_state)
        val = pd.concat([val, rare.iloc[::2]], ignore_index=True)
        test = pd.concat([test, rare.iloc[1::2]], ignore_index=True)
    return val.reset_index(drop=True), test.reset_index(drop=True)


def main() -> None:
    r1 = load_round1()
    r2 = load_round2()

    # Align columns without losing provenance-specific fields.
    all_cols = list(dict.fromkeys([*r1.columns.tolist(), *r2.columns.tolist()]))
    r1 = r1.reindex(columns=all_cols)
    r2 = r2.reindex(columns=all_cols)
    all_gold = pd.concat([r1, r2], ignore_index=True)
    all_gold["gold_round"] = all_gold["source_pack"].map(
        lambda x: "round2_zh_attraction" if "round2" in str(x) else "round1"
    )

    # Deduplicate conservatively by exact text + source + item, preserving all
    # manually verified rows from both rounds unless truly identical.
    before = len(all_gold)
    all_gold = all_gold.drop_duplicates(subset=["text", "source", "item_name"]).reset_index(drop=True)
    print(f"[dedup] {before} -> {len(all_gold)}")

    neg_only = all_gold[all_gold["verified_sentiment"].eq("neg")].copy().reset_index(drop=True)
    train, holdout = safe_stratified_split(neg_only, test_size=0.4, random_state=42)
    val, test = safe_stratified_split(holdout, test_size=0.5, random_state=43)

    paths = {
        "all": OUT / "complaint_gold_all_round2.csv",
        "neg": OUT / "complaint_gold_neg_only_round2.csv",
        "train": OUT / "complaint_gold_neg_only_train.csv",
        "val": OUT / "complaint_gold_neg_only_val.csv",
        "test": OUT / "complaint_gold_neg_only_test.csv",
    }
    all_gold.to_csv(paths["all"], index=False, encoding="utf-8-sig")
    neg_only.to_csv(paths["neg"], index=False, encoding="utf-8-sig")
    train.to_csv(paths["train"], index=False, encoding="utf-8-sig")
    val.to_csv(paths["val"], index=False, encoding="utf-8-sig")
    test.to_csv(paths["test"], index=False, encoding="utf-8-sig")

    md = [
        "# Complaint Gold Round 2 Summary",
        "",
        f"- all manually verified rows: {len(all_gold):,}",
        f"- negative complaint rows: {len(neg_only):,}",
        f"- train split: {len(train):,}",
        f"- validation split: {len(val):,}",
        f"- test split: {len(test):,}",
        f"- round1 source: `{ROUND1}`",
        f"- round2 zh source: `{ROUND2_ZH}`",
        "",
        "## All Gold: Sentiment",
        "```",
        all_gold["verified_sentiment"].value_counts().to_string(),
        "```",
        "",
        "## Negative Complaints: Language",
        "```",
        neg_only["lang_group_final"].value_counts().to_string(),
        "```",
        "",
        "## Negative Complaints: Domain",
        "```",
        neg_only["domain"].value_counts().to_string(),
        "```",
        "",
        "## Negative Complaints: Topic",
        "```",
        neg_only["verified_complaint_topic"].value_counts().to_string(),
        "```",
        "",
        "## Negative Complaints: Language x Domain",
        "```",
        pd.crosstab(neg_only["lang_group_final"], neg_only["domain"]).to_string(),
        "```",
        "",
        "## Negative Complaints: Language x Topic",
        "```",
        pd.crosstab(neg_only["lang_group_final"], neg_only["verified_complaint_topic"]).to_string(),
        "```",
        "",
        "## Split x Language",
        "```",
        pd.DataFrame(
            {
                "train": train["lang_group_final"].value_counts(),
                "val": val["lang_group_final"].value_counts(),
                "test": test["lang_group_final"].value_counts(),
            }
        )
        .fillna(0)
        .astype(int)
        .to_string(),
        "```",
    ]
    (OUT / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8-sig")

    for label, path in paths.items():
        print(f"[save:{label}] {path}")
    print(f"[save] {OUT / 'SUMMARY.md'}")
    print("\n=== Neg language distribution ===")
    print(neg_only["lang_group_final"].value_counts().to_string())
    print("\n=== Neg topic distribution ===")
    print(neg_only["verified_complaint_topic"].value_counts().to_string())


if __name__ == "__main__":
    main()
