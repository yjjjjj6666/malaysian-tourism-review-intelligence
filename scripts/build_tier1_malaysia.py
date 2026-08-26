"""
Build Tier 1: Malaysia-local venue reviews only.

Drops all app reviews (google_play platform from original 21k).
Pulls Malaysia slice from Booking.com dataset.
Keeps Malaysia Restaurant / Malaysia TripAdvisor Hotel datasets as-is.
Outputs a unified parquet + a per-source summary.

Run:  python scripts/build_tier1_malaysia.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "external_datasets"
OUT = ROOT / "data" / "tier1"
OUT.mkdir(parents=True, exist_ok=True)

# Unified schema we project everything to
COLS = ["text", "rating", "lang_hint", "source", "domain", "item_name", "city", "country"]


def _norm(df: pd.DataFrame, source: str, domain: str,
          text_col: str, rating_col: str | None = None,
          item_col: str | None = None, city_col: str | None = None,
          lang_hint: str = "") -> pd.DataFrame:
    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str).str.strip()
    out["rating"] = df[rating_col] if rating_col and rating_col in df.columns else pd.NA
    out["lang_hint"] = lang_hint
    out["source"] = source
    out["domain"] = domain
    out["item_name"] = df[item_col] if item_col and item_col in df.columns else ""
    out["city"] = df[city_col] if city_col and city_col in df.columns else ""
    out["country"] = "Malaysia"
    out = out[out["text"].str.len() >= 10]
    return out[COLS]


def load_21k_venue_only() -> pd.DataFrame:
    """Original 21k: drop google_play (app), keep tripadvisor (venue)."""
    df = pd.read_parquet(ROOT / "data/processed/master_final_trainable.parquet")
    ta = df[df["platform"] == "tripadvisor"].copy()
    # item_name hints at domain; TA rows here are mostly restaurants
    return _norm(ta, source="original_21k_ta", domain="restaurant",
                 text_col="text", rating_col="rating",
                 item_col="item_name", city_col="location",
                 lang_hint="en")


def load_malaysia_restaurants() -> pd.DataFrame:
    """Kaggle Malaysia Restaurant Review Datasets: Google + TripAdvisor cleaned."""
    base = EXT / "Malaysia Restaurant Review Datasets" / "data_cleaned"
    frames = []
    g = base / "GoogleReview_data_cleaned.csv"
    t = base / "TripAdvisor_data_cleaned.csv"
    if g.exists():
        gdf = pd.read_csv(g)
        frames.append(_norm(gdf, source="kaggle_my_google_restaurants", domain="restaurant",
                            text_col="Review", rating_col="Rating",
                            item_col="Restaurant", city_col="Location", lang_hint="en"))
    if t.exists():
        tdf = pd.read_csv(t)
        frames.append(_norm(tdf, source="kaggle_my_ta_restaurants", domain="restaurant",
                            text_col="Review", rating_col="Rating",
                            item_col="Restaurant", city_col="Location", lang_hint="en"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)


def load_malaysia_ta_hotels() -> pd.DataFrame:
    """Kaggle Malaysia TripAdvisor hotels (64k)."""
    path = EXT / "tripadvisor-hotelreviewwithID.csv"
    if not path.exists():
        return pd.DataFrame(columns=COLS)
    df = pd.read_csv(path, low_memory=False)
    # Find likely columns
    text_col = next((c for c in df.columns if c.lower() in ("review", "review_text", "reviewbody")), None)
    rating_col = next((c for c in df.columns if c.lower() in ("rating", "overall_rating", "score")), None)
    item_col = next((c for c in df.columns if "hotel" in c.lower() and "name" in c.lower()), None) or \
               next((c for c in df.columns if c.lower() in ("hotel", "name")), None)
    city_col = next((c for c in df.columns if c.lower() in ("location", "city", "area")), None)
    if text_col is None:
        print(f"  [!] could not find text column in TA hotels CSV. Columns: {list(df.columns)}")
        return pd.DataFrame(columns=COLS)
    return _norm(df, source="kaggle_my_ta_hotels", domain="hotel",
                 text_col=text_col, rating_col=rating_col,
                 item_col=item_col, city_col=city_col, lang_hint="en")


def load_booking_malaysia() -> pd.DataFrame:
    """Booking.com HF: filter accommodation_country == Malaysia from both train and val."""
    base = EXT / "booking_accommodation_reviews"
    out = []
    for f in ["train.csv", "val.csv"]:
        p = base / f
        if not p.exists():
            continue
        for chunk in pd.read_csv(p, chunksize=200_000):
            my = chunk[chunk["accommodation_country"] == "Malaysia"].copy()
            if my.empty:
                continue
            # combine positive + negative into a single text field to preserve both sentiments
            my["text_combined"] = (
                my["review_positive"].fillna("").astype(str) + " || " +
                my["review_negative"].fillna("").astype(str)
            ).str.strip(" |")
            out.append(_norm(my, source="booking_hf_malaysia", domain="hotel",
                             text_col="text_combined", rating_col="review_score",
                             item_col="accommodation_type", city_col=None,
                             lang_hint="en"))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=COLS)


def main():
    print("[1/4] Loading original 21k (venue only, app reviews dropped)...")
    d1 = load_21k_venue_only()
    print(f"       -> {len(d1):,} rows")

    print("[2/4] Loading Malaysia Restaurant Reviews (Google + TripAdvisor)...")
    d2 = load_malaysia_restaurants()
    print(f"       -> {len(d2):,} rows")

    print("[3/4] Loading Malaysia TripAdvisor Hotels (64k)...")
    d3 = load_malaysia_ta_hotels()
    print(f"       -> {len(d3):,} rows")

    print("[4/4] Loading Booking.com Malaysia slice (this scans 1.8M rows, ~30s)...")
    d4 = load_booking_malaysia()
    print(f"       -> {len(d4):,} rows")

    tier1 = pd.concat([d1, d2, d3, d4], ignore_index=True)
    # dedupe on text
    before = len(tier1)
    tier1 = tier1.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"\n[dedup] {before:,} -> {len(tier1):,} (removed {before-len(tier1):,} exact duplicates)")

    out_parquet = OUT / "tier1_malaysia_venue.parquet"
    out_csv = OUT / "tier1_malaysia_venue.csv"
    tier1.to_parquet(out_parquet, index=False)
    tier1.to_csv(out_csv, index=False)

    print(f"\n[done] -> {out_parquet}")
    print(f"[done] -> {out_csv}")

    print("\n=== Tier 1 summary ===")
    print(tier1.groupby(["source", "domain"]).size().to_string())
    print(f"\nTotal: {len(tier1):,} rows")


if __name__ == "__main__":
    main()
