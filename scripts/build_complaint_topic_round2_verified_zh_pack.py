"""
Build the verified Chinese attraction complaint-topic annotation pack.

Uses only the cleaned Malaysia-local Ctrip attraction data produced by
process_ctrip_verified_malaysia_attractions.py.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "ctrip_verified" / "ctrip_verified_malaysia_attractions_clean.parquet"
OUT_DIR = ROOT / "results" / "annotation_packs" / "complaint_topic_round2_verified_zh_attractions_2026-04-23"
OLD_UNSAFE_DIR = ROOT / "results" / "annotation_packs" / "complaint_topic_round2_zh_2026-04-23"
CODEBOOK = ROOT / "results" / "annotation_packs" / "complaint_topic_round1" / "CODEBOOK.md"

TOPIC_LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(SRC)

    # Include all weak-negative and weak-neutral rows. Neutral Ctrip ratings
    # often contain real complaints; human annotator decides final sentiment.
    pack = df[df["weak_sentiment"].isin(["neg", "neu"])].copy()
    pack = pack.sort_values(["weak_sentiment", "poi_name", "review_id"], ascending=[True, True, True])
    pack = pack.reset_index(drop=True)

    out = pd.DataFrame(
        {
            "row_num": range(1, len(pack) + 1),
            "weak_sentiment": pack["weak_sentiment"],
            "verified_lang": "zh",
            "verified_sentiment": "",
            "verified_complaint_topic": "",
            "notes": "",
            "text": pack["text"],
            "rating": pack["rating"],
            "poi_name": pack["poi_name"],
            "district_name": pack["district_name"],
            "address": pack["address"],
            "source": pack["source"],
            "domain": pack["domain"],
            "country": pack["country"],
            "page_url": pack["page_url"],
            "resolved_url": pack["resolved_url"],
            "internal_poi_id": pack["internal_poi_id"],
            "review_id": pack["review_id"],
            "user": pack["user"],
            "date": pack["date"],
            "useful": pack["useful"],
        }
    )

    csv_path = OUT_DIR / "zh_attraction_complaint_pack_verified.csv"
    xlsx_path = OUT_DIR / "zh_attraction_complaint_pack_verified.xlsx"
    out.to_csv(csv_path, index=False, encoding="utf-8-sig")
    try:
        out.to_excel(xlsx_path, index=False)
    except Exception as exc:
        print(f"[warn] Excel export failed: {exc}")

    shutil.copyfile(CODEBOOK, OUT_DIR / "CODEBOOK.md")

    dist = [
        "# Round 2 Verified Chinese Attraction Pack",
        "",
        f"- rows to annotate: {len(out)}",
        "- source: verified Ctrip Malaysia-local attraction pages only",
        "- include rule: all weak `neg` and weak `neu` rows",
        "- old auto-discovered 147-row pack: excluded due to non-Malaysia contamination",
        "",
        "## Weak Sentiment",
        "```",
        out["weak_sentiment"].value_counts().to_string(),
        "```",
        "",
        "## POI Distribution",
        "```",
        out.groupby(["poi_name", "district_name"]).size().sort_values(ascending=False).to_string(),
        "```",
    ]
    (OUT_DIR / "distribution.md").write_text("\n".join(dist), encoding="utf-8-sig")

    readme = f"""# Verified zh attraction complaint-topic annotation pack

Use this pack instead of the earlier `complaint_topic_round2_zh_2026-04-23`
pack. The earlier pack came from unsafe automatic Ctrip POI discovery and
contains non-Malaysia attractions.

## Your task

Fill only these two columns:

- `verified_sentiment`: `neg`, `neu`, or `pos`
- `verified_complaint_topic`: one of `{', '.join(TOPIC_LABELS)}`

`verified_lang` is prefilled as `zh`; change it only if a row is clearly not
Chinese.

## Label discipline

- Judge sentiment from the text, not from the star rating.
- If a 3-star row is actually a complaint, mark `verified_sentiment=neg`.
- Use only the 7 topic labels in `CODEBOOK.md`.
- For attraction queue, ticketing, entry, crowding, or transportation/access
  complaints, use `location_access`.
- Do not use AI to label these rows.

## Files

- `zh_attraction_complaint_pack_verified.csv`
- `zh_attraction_complaint_pack_verified.xlsx`
- `CODEBOOK.md`
- `distribution.md`
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8-sig")

    if OLD_UNSAFE_DIR.exists():
        warning = """# DO NOT USE THIS PACK

This 147-row pack was built from the unsafe Ctrip automatic POI discovery
output. Manual inspection found non-Malaysia attractions such as Tokyo, Japan,
Melbourne and China domestic scenic spots.

Do not annotate it and do not merge it into the thesis corpus.

Use instead:

`results/annotation_packs/complaint_topic_round2_verified_zh_attractions_2026-04-23/`
"""
        (OLD_UNSAFE_DIR / "DO_NOT_USE_CONTAMINATED.md").write_text(warning, encoding="utf-8-sig")

    print(f"[done] rows: {len(out)}")
    print(f"[save] {csv_path}")
    if xlsx_path.exists():
        print(f"[save] {xlsx_path}")
    print(f"[save] {OUT_DIR / 'README.md'}")
    print(f"[save] {OUT_DIR / 'distribution.md'}")


if __name__ == "__main__":
    main()
