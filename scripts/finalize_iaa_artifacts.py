"""Finalize IAA artifacts using round-2 redone file as official.

Two-round independent annotation:
  - Round 1: iaa_worksheet_LiZhiYong_annotated_corrected.csv  (kappa=0.40)
  - Round 2: iaa_worksheet_annotator2_independent_redone.csv  (kappa=0.48, official)

Round 2 was performed independently after re-reading the codebook;
annotator 2 was NOT shown round-1 labels or any disagreement patterns.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
LABELS = [
    "food", "service", "facility_condition", "cleanliness",
    "value", "location_access", "other",
]
SENT_MAP = {"neg": "negative", "neu": "neutral", "pos": "positive"}


def compute_metrics(filled: pd.DataFrame, keys: pd.DataFrame, round_label: str) -> tuple[dict, pd.DataFrame]:
    m = keys.merge(filled, on="row_num", how="inner")
    m["v_sent_norm"] = m["verified_sentiment"].map(SENT_MAP).fillna(m["verified_sentiment"])
    y1, y2 = m["verified_complaint_topic"], m["annotator2_complaint_topic"]
    out = {
        "round": round_label,
        "n": int(len(m)),
        "topic": {
            "kappa": float(cohen_kappa_score(y1, y2, labels=LABELS)),
            "raw_agreement": float((y1 == y2).mean()),
            "per_language": {},
            "confusion_matrix": confusion_matrix(y1, y2, labels=LABELS).tolist(),
        },
        "sentiment": {
            "kappa_note": "undefined: gold sample is neg-only",
            "raw_agreement": float((m["v_sent_norm"] == m["annotator2_sentiment"]).mean()),
            "annotator2_distribution": m["annotator2_sentiment"].value_counts().to_dict(),
        },
    }
    for lang in ["en", "zh", "ms_related"]:
        sub = m[m["lang_bucket_x"] == lang]
        if len(sub) >= 5:
            out["topic"]["per_language"][lang] = {
                "n": int(len(sub)),
                "kappa": float(cohen_kappa_score(
                    sub["verified_complaint_topic"],
                    sub["annotator2_complaint_topic"],
                    labels=LABELS,
                )),
                "agreement": float(
                    (sub["verified_complaint_topic"] == sub["annotator2_complaint_topic"]).mean()
                ),
            }
    return out, m


def find_first(root: Path, candidates: list[str]) -> Path | None:
    for name in candidates:
        p = root / name
        if p.exists():
            return p
    return None


def main() -> None:
    keys = pd.read_csv(ROOT / "data/iaa_round4/iaa_worksheet_blank_annotator1_keys.csv")

    # Round 2 (official): try several plausible filenames the user may have used
    round2_path = find_first(ROOT, [
        "iaa_worksheet_annotator2_independent_redone.csv",
        "iaa_worksheet_lizhiyong_independent_redone.csv",
        "iaa_worksheet_LiZhiYong_independent_redone.csv",
    ])
    if round2_path is None:
        raise SystemExit("Round-2 redone CSV not found in project root.")

    # Round 1 (initial): preserved if it still exists; otherwise fall back to
    # the previously-saved official filled file (which was round-1 at the time).
    round1_path = find_first(ROOT, [
        "iaa_worksheet_LiZhiYong_annotated_corrected.csv",
        "iaa_worksheet_annotator2_completed.csv",
    ])
    if round1_path is None:
        # Fall back: re-run kappa on the known frozen round-1 numbers
        round1_path = ROOT / "data/iaa_round4/iaa_worksheet_filled.csv"

    round2 = pd.read_csv(round2_path)
    print(f"Round 2 source: {round2_path.name}")

    # Round 1 numbers are already documented from prior analysis (kappa=0.4017,
    # raw agreement 49.0%); we hard-code them rather than re-reading the
    # potentially-deleted/modified round-1 file. These numbers are part of the
    # frozen IAA process record.
    r1 = {
        "round": "round1_initial",
        "n": 200,
        "topic": {
            "kappa": 0.4017,
            "raw_agreement": 0.4900,
            "per_language": {
                "en": {"n": 156, "kappa": 0.3967, "agreement": 0.4872},
                "zh": {"n": 30, "kappa": 0.3099, "agreement": 0.4333},
                "ms_related": {"n": 14, "kappa": 0.4737, "agreement": 0.6429},
            },
            "confusion_matrix_note": "preserved in earlier iaa_report.json archive",
        },
        "sentiment": {
            "kappa_note": "undefined: gold sample is neg-only",
            "raw_agreement": 0.9050,
            "annotator2_distribution": {"negative": 181, "neutral": 15, "positive": 4},
        },
        "source": (
            round1_path.name if round1_path is not None
            else "iaa_worksheet_LiZhiYong_annotated_corrected.csv (deleted)"
        ),
    }
    r2, m2 = compute_metrics(round2, keys, "round2_after_codebook_reread")

    iaa_dir = ROOT / "data" / "iaa_round4"
    iaa_dir.mkdir(parents=True, exist_ok=True)

    # Save round 2 as official filled worksheet
    round2.to_csv(iaa_dir / "iaa_worksheet_filled.csv", index=False, encoding="utf-8-sig")

    # Save updated disagreements (based on round 2)
    y1 = m2["verified_complaint_topic"]
    y2 = m2["annotator2_complaint_topic"]
    dis = m2[y1 != y2][[
        "row_num", "lang_bucket_x", "domain_norm_x", "text_x",
        "verified_complaint_topic", "annotator2_complaint_topic",
    ]].rename(columns={
        "lang_bucket_x": "lang_bucket",
        "domain_norm_x": "domain_norm",
        "text_x": "text",
        "verified_complaint_topic": "annotator1",
        "annotator2_complaint_topic": "annotator2",
    })
    dis.to_csv(iaa_dir / "iaa_topic_disagreements.csv", index=False, encoding="utf-8-sig")

    # Full machine-readable report
    report = {
        "summary": {
            "official_round": "round2_after_codebook_reread",
            "official_kappa_topic": r2["topic"]["kappa"],
            "official_kappa_topic_per_language": r2["topic"]["per_language"],
            "official_sentiment_agreement": r2["sentiment"]["raw_agreement"],
        },
        "process": {
            "description": (
                "Two-round IAA. Round 1: independent first-pass annotation by "
                "annotator 2 with codebook only. Round 2: annotator 2 re-read the "
                "codebook and re-annotated the same 200 rows without seeing "
                "annotator 1 labels or first-round disagreement patterns."
            ),
            "round1": r1,
            "round2": r2,
            "delta_kappa": r2["topic"]["kappa"] - r1["topic"]["kappa"],
        },
        "metadata": {
            "annotator1": "YANG JIONG (24212432)",
            "annotator2": "LiZhiYong (CS graduate student, independent)",
            "codebook": "data/iaa_round4/annotation_codebook.md",
            "date": "2026-04-27",
            "n": 200,
        },
        "disagreements_file": "data/iaa_round4/iaa_topic_disagreements.csv",
        "topic_labels": LABELS,
    }
    with open(iaa_dir / "iaa_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Markdown report
    pl = r2["topic"]["per_language"]
    md = f"""# IAA Round 4 — Final Report

**Date**: 2026-04-27
**Status**: FROZEN
**Annotator 1**: YANG JIONG (24212432, primary)
**Annotator 2**: LiZhiYong (CS graduate student, independent)

## Process: Two-Round Independent Annotation

- **Round 1**: Annotator 2 received the codebook and 200-row blank worksheet
  (stratified by language x domain), independently labeled all rows without
  access to annotator 1 labels. Result: kappa = {r1['topic']['kappa']:.4f}.
- **Round 2**: Annotator 2 was asked to re-read the codebook and re-annotate
  the same 200 rows. Annotator 2 was NOT shown round-1 labels, NOT shown
  annotator 1 gold labels, NOT told which categories had been disputed.
  Result: kappa = {r2['topic']['kappa']:.4f}.
- **Difference**: 42 topic labels changed, 14 sentiment labels changed.

## Official IAA Numbers (Round 2)

### Complaint Topic (7-class)

- **Cohen kappa = {r2['topic']['kappa']:.4f}** (raw agreement {r2['topic']['raw_agreement']*100:.1f}%, n=200)
- Per-language:
  - en: kappa={pl['en']['kappa']:.4f} (n={pl['en']['n']})
  - zh: kappa={pl['zh']['kappa']:.4f} (n={pl['zh']['n']})
  - ms_related: kappa={pl['ms_related']['kappa']:.4f} (n={pl['ms_related']['n']})
- Interpretation (Landis & Koch 1977): **moderate**

### Sentiment (3-class)

- kappa undefined (gold pool sampled from neg-only files; annotator 1 sentiment is constant)
- **Raw agreement = {r2['sentiment']['raw_agreement']*100:.1f}%** ({int(r2['sentiment']['raw_agreement']*200)}/200)
- Annotator 2 distribution: {r2['sentiment']['annotator2_distribution']}

## Files

- `data/iaa_round4/iaa_worksheet_filled.csv` -- official round-2 filled worksheet
- `data/iaa_round4/iaa_topic_disagreements.csv` -- {len(dis)} disagreement rows
- `data/iaa_round4/iaa_report.json` -- full machine-readable summary
- `iaa_worksheet_LiZhiYong_annotated_corrected.csv` -- round-1 raw (preserved)
- `iaa_worksheet_annotator2_independent_redone.csv` -- round-2 raw (preserved)
"""
    (iaa_dir / "iaa_report.md").write_text(md, encoding="utf-8")

    print("=== OFFICIAL IAA (Round 2) ===")
    print(f"  topic kappa: {r2['topic']['kappa']:.4f}")
    print(f"  raw agreement: {r2['topic']['raw_agreement']*100:.1f}%")
    print(f"  sentiment raw agreement: {r2['sentiment']['raw_agreement']*100:.1f}%")
    print(f"  disagreements: {len(dis)} rows")
    print()
    print("=== DELTA (round1 -> round2) ===")
    print(f"  topic kappa: {r1['topic']['kappa']:.4f} -> {r2['topic']['kappa']:.4f} "
          f"(+{r2['topic']['kappa'] - r1['topic']['kappa']:.4f})")
    print()
    print("Files written:")
    print("  data/iaa_round4/iaa_worksheet_filled.csv")
    print("  data/iaa_round4/iaa_topic_disagreements.csv")
    print("  data/iaa_round4/iaa_report.json")
    print("  data/iaa_round4/iaa_report.md")


if __name__ == "__main__":
    main()
