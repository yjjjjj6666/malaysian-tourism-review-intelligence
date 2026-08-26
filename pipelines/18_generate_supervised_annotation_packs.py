from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV,
    NON_ACTIONABLE_THEMES,
    RESULTS_DIR,
    UPGRADE_REVIEWS_ENRICHED_CSV,
    UPGRADE_REVIEWS_ENRICHED_PARQUET,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table


ANNOTATION_DIR = RESULTS_DIR / "annotation_packs"
COMPLAINT_PACK_CSV = ANNOTATION_DIR / "complaint_state_supervised_annotation_pack.csv"
COMPLAINT_GUIDE_MD = ANNOTATION_DIR / "complaint_state_supervised_annotation_guide.md"
THEME_PACK_CSV = ANNOTATION_DIR / "theme_routing_supervised_annotation_pack.csv"
THEME_GUIDE_MD = ANNOTATION_DIR / "theme_routing_supervised_annotation_guide.md"
MANIFEST_JSON = ANNOTATION_DIR / "supervised_annotation_manifest.json"
SUMMARY_MD = ANNOTATION_DIR / "supervised_annotation_summary.md"
REVIEWED_COMPLAINT_SAMPLE_CSV = RESULTS_DIR / "eval" / "complaint_state_eval_sample_reviewed.csv"

LANGUAGE_ORDER = ["ms", "zh", "mixed", "en"]
LANGUAGE_WEIGHTS = {"ms": 0.30, "zh": 0.30, "mixed": 0.20, "en": 0.20}
COMPLAINT_LABELS = ["general_opinion", "complaint", "unresolved_or_escalated"]

SPEC = PipelineSpec(
    name="18_generate_supervised_annotation_packs",
    description="Build complaint-state and theme-routing supervised annotation packs with multilingual sampling priorities.",
    notebook_sections=(
        "Supervised upgrade prep: build annotation pools for complaint-state and theme-routing",
        "Data operations: multilingual sampling with priority on Malay, Chinese, and code-mixed reviews",
    ),
    inputs=(UPGRADE_REVIEWS_ENRICHED_CSV, NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV),
    outputs=(
        COMPLAINT_PACK_CSV,
        COMPLAINT_GUIDE_MD,
        THEME_PACK_CSV,
        THEME_GUIDE_MD,
        MANIFEST_JSON,
        SUMMARY_MD,
    ),
)


def _source_path() -> Path:
    return UPGRADE_REVIEWS_ENRICHED_PARQUET if UPGRADE_REVIEWS_ENRICHED_PARQUET.exists() else UPGRADE_REVIEWS_ENRICHED_CSV


def _load_reviews() -> pd.DataFrame:
    reviews = read_table(_source_path()).copy()
    reviews["text"] = reviews.get("text", "").fillna("").astype(str)
    reviews["complaint_state"] = reviews.get("complaint_state", "").fillna("").astype(str)
    reviews["broad_theme"] = reviews.get("broad_theme", "").fillna("").astype(str)
    reviews["final_lang"] = reviews.get("final_lang", "").fillna("").astype(str).str.lower()
    reviews["rating"] = pd.to_numeric(reviews.get("rating"), errors="coerce")
    reviews["date"] = pd.to_datetime(reviews.get("date"), errors="coerce", format="mixed")
    reviews["review_uid"] = reviews.get("review_uid", "").fillna("").astype(str)
    reviews["review_id"] = reviews.get("review_id")
    reviews["label"] = reviews.get("label", "").fillna("").astype(str)
    reviews = reviews[reviews["text"].str.strip() != ""].copy()
    reviews = reviews[reviews["review_uid"].str.strip() != ""].copy()
    reviews = reviews[reviews["final_lang"].isin(LANGUAGE_ORDER)].copy()
    return reviews.reset_index(drop=True)


def _load_theme_reviews() -> pd.DataFrame:
    reviews = read_table(NEGATIVE_REVIEWS_WITH_BROAD_THEMES_FIXED_CSV).copy()
    blank_series = pd.Series([""] * len(reviews), index=reviews.index)
    reviews["text"] = reviews.get("text", "").fillna("").astype(str)
    reviews["broad_theme"] = reviews.get("broad_theme", "").fillna("").astype(str).str.strip()
    reviews["final_lang"] = reviews.get("final_lang", "").fillna("").astype(str).str.lower()
    reviews["rating"] = pd.to_numeric(reviews.get("rating"), errors="coerce")
    reviews["date"] = pd.to_datetime(reviews.get("date"), errors="coerce", format="mixed")
    review_uid_series = reviews["review_uid"] if "review_uid" in reviews.columns else pd.Series([""] * len(reviews), index=reviews.index)
    reviews["review_uid"] = review_uid_series.fillna("").astype(str)
    complaint_state_series = reviews["complaint_state"] if "complaint_state" in reviews.columns else blank_series.copy()
    state_reason_series = reviews["state_reason"] if "state_reason" in reviews.columns else blank_series.copy()
    topic_confidence_series = reviews["topic_confidence"] if "topic_confidence" in reviews.columns else pd.Series([None] * len(reviews), index=reviews.index)
    reviews["complaint_state"] = complaint_state_series.fillna("").astype(str)
    reviews["topic_confidence"] = pd.to_numeric(topic_confidence_series, errors="coerce")
    reviews["state_reason"] = state_reason_series.fillna("").astype(str)
    reviews.loc[reviews["review_uid"].str.strip() == "", "review_uid"] = (
        reviews.loc[reviews["review_uid"].str.strip() == "", "text"]
        .fillna("")
        .astype(str)
        .map(lambda x: str(abs(hash(x))))
    )
    reviews["review_id"] = reviews.get("review_id")
    reviews["label"] = reviews.get("label", "").fillna("").astype(str)
    reviews = reviews[reviews["text"].str.strip() != ""].copy()
    reviews = reviews[reviews["broad_theme"] != ""].copy()
    return reviews.reset_index(drop=True)


def _excluded_review_uids() -> set[str]:
    if not REVIEWED_COMPLAINT_SAMPLE_CSV.exists():
        return set()
    reviewed = pd.read_csv(REVIEWED_COMPLAINT_SAMPLE_CSV)
    if "review_uid" not in reviewed.columns:
        return set()
    return set(reviewed["review_uid"].dropna().astype(str))


def _language_priority(value: str) -> str:
    if value in {"ms", "zh", "mixed"}:
        return "high"
    if value == "en":
        return "normal"
    return "observed_only"


def _safe_take(pool: pd.DataFrame, n: int, used_ids: set[str], random_state: int) -> pd.DataFrame:
    available = pool[~pool["review_uid"].astype(str).isin(used_ids)].copy()
    if available.empty or n <= 0:
        return available.iloc[0:0].copy()
    take = min(len(available), n)
    chosen = available.sample(n=take, random_state=random_state).copy()
    used_ids.update(chosen["review_uid"].astype(str).tolist())
    return chosen


def _balanced_sample(
    pool: pd.DataFrame,
    group_col: str,
    target_per_group: int,
    allowed_values: list[str],
    random_seed: int,
) -> pd.DataFrame:
    outputs: list[pd.DataFrame] = []
    for index, value in enumerate(allowed_values):
        subset = pool[pool[group_col].astype(str) == str(value)].copy()
        if subset.empty:
            continue
        used_ids: set[str] = set()
        parts: list[pd.DataFrame] = []
        for lang_index, lang in enumerate(LANGUAGE_ORDER):
            desired = int(round(target_per_group * LANGUAGE_WEIGHTS[lang]))
            lang_pool = subset[subset["final_lang"].astype(str) == lang].copy()
            parts.append(_safe_take(lang_pool, desired, used_ids, random_seed + index * 100 + lang_index))
        selected = pd.concat(parts, ignore_index=True) if parts else subset.iloc[0:0].copy()
        shortfall = max(0, target_per_group - len(selected))
        if shortfall:
            selected = pd.concat(
                [
                    selected,
                    _safe_take(subset, shortfall, used_ids, random_seed + index * 1000 + 99),
                ],
                ignore_index=True,
            )
        outputs.append(selected)
    return pd.concat(outputs, ignore_index=True) if outputs else pool.iloc[0:0].copy()


def _build_complaint_pack(reviews: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    excluded = _excluded_review_uids()
    pool = reviews[~reviews["review_uid"].astype(str).isin(excluded)].copy()
    pool = pool[pool["complaint_state"].isin(COMPLAINT_LABELS)].copy()
    sampled = _balanced_sample(
        pool=pool,
        group_col="complaint_state",
        target_per_group=180,
        allowed_values=COMPLAINT_LABELS,
        random_seed=20260409,
    )
    sampled = sampled.sort_values(["complaint_state", "final_lang", "date"], ascending=[True, True, False]).reset_index(drop=True)
    sampled.insert(0, "annotation_id", [f"cs_{idx + 1:04d}" for idx in range(len(sampled))])
    sampled["labeling_priority"] = sampled["final_lang"].map(_language_priority)
    sampled["gold_complaint_state"] = ""
    sampled["annotation_status"] = ""
    sampled["annotator_id"] = ""
    sampled["annotator_notes"] = ""
    output_columns = [
        "annotation_id",
        "review_uid",
        "review_id",
        "platform",
        "item_name",
        "location",
        "date",
        "rating",
        "final_lang",
        "labeling_priority",
        "label",
        "broad_theme",
        "complaint_state",
        "complaint_score",
        "unresolved_score",
        "escalation_score",
        "state_reason",
        "text",
        "gold_complaint_state",
        "annotation_status",
        "annotator_id",
        "annotator_notes",
    ]
    pack = sampled[output_columns].copy()
    summary = {
        "rows": int(len(pack)),
        "counts_by_label": pack["complaint_state"].value_counts().sort_index().to_dict(),
        "counts_by_language": pack["final_lang"].value_counts().sort_index().to_dict(),
        "excluded_review_uids": int(len(excluded)),
    }
    return pack, summary


def _theme_values(reviews: pd.DataFrame) -> list[str]:
    normalized_non_actionable = {str(item).strip().lower() for item in NON_ACTIONABLE_THEMES}
    actionable = (
        reviews["broad_theme"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    valid = actionable[(actionable != "") & (~actionable.str.lower().isin(normalized_non_actionable))]
    return valid.value_counts().index.astype(str).tolist()


def _build_theme_pack(reviews: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    pool = reviews.copy()
    theme_values = _theme_values(pool)
    sampled = _balanced_sample(
        pool=pool,
        group_col="broad_theme",
        target_per_group=120,
        allowed_values=theme_values,
        random_seed=20260410,
    )
    sampled = sampled.sort_values(["broad_theme", "final_lang", "date"], ascending=[True, True, False]).reset_index(drop=True)
    sampled.insert(0, "annotation_id", [f"th_{idx + 1:04d}" for idx in range(len(sampled))])
    sampled["labeling_priority"] = sampled["final_lang"].map(_language_priority)
    sampled["gold_broad_theme"] = ""
    sampled["needs_new_theme"] = ""
    sampled["annotation_status"] = ""
    sampled["annotator_id"] = ""
    sampled["annotator_notes"] = ""
    output_columns = [
        "annotation_id",
        "review_uid",
        "review_id",
        "platform",
        "item_name",
        "location",
        "date",
        "rating",
        "final_lang",
        "labeling_priority",
        "label",
        "complaint_state",
        "broad_theme",
        "topic_confidence",
        "state_reason",
        "text",
        "gold_broad_theme",
        "needs_new_theme",
        "annotation_status",
        "annotator_id",
        "annotator_notes",
    ]
    pack = sampled[output_columns].copy()
    summary = {
        "rows": int(len(pack)),
        "counts_by_theme": pack["broad_theme"].value_counts().sort_index().to_dict(),
        "counts_by_language": pack["final_lang"].value_counts().sort_index().to_dict(),
    }
    return pack, summary


def _write_guides(complaint_summary: dict[str, object], theme_summary: dict[str, object]) -> None:
    COMPLAINT_GUIDE_MD.write_text(
        "\n".join(
            [
                "# Complaint-State Supervised Annotation Guide",
                "",
                "Use this pack to create a standalone supervised complaint-state model.",
                "",
                "## Allowed Labels",
                "",
                "- `general_opinion`: the review expresses an opinion but not a clear actionable complaint.",
                "- `complaint`: the review contains a concrete complaint or dissatisfaction signal.",
                "- `unresolved_or_escalated`: the complaint is unresolved, escalated, or indicates unresolved risk.",
                "",
                "## Annotation Fields",
                "",
                "- Fill `gold_complaint_state` with one of the three labels.",
                "- Set `annotation_status` to `done` when finished.",
                "- Use `annotator_notes` for borderline cases.",
                "",
                "## Sampling Summary",
                "",
                f"- Rows: {complaint_summary['rows']}",
                f"- Counts by label: {json.dumps(complaint_summary['counts_by_label'], ensure_ascii=False)}",
                f"- Counts by language: {json.dumps(complaint_summary['counts_by_language'], ensure_ascii=False)}",
            ]
        ),
        encoding="utf-8",
    )
    THEME_GUIDE_MD.write_text(
        "\n".join(
            [
                "# Theme Routing Supervised Annotation Guide",
                "",
                "Use this pack to create a standalone supervised broad-theme classifier.",
                "",
                "## Annotation Rules",
                "",
                "- Confirm or replace `broad_theme` with the correct `gold_broad_theme`.",
                "- If none of the existing themes fit, set `needs_new_theme` to `yes` and explain in `annotator_notes`.",
                "- Set `annotation_status` to `done` when finished.",
                "",
                "## Sampling Summary",
                "",
                f"- Rows: {theme_summary['rows']}",
                f"- Counts by theme: {json.dumps(theme_summary['counts_by_theme'], ensure_ascii=False)}",
                f"- Counts by language: {json.dumps(theme_summary['counts_by_language'], ensure_ascii=False)}",
            ]
        ),
        encoding="utf-8",
    )


def _write_summary(complaint_summary: dict[str, object], theme_summary: dict[str, object]) -> None:
    SUMMARY_MD.write_text(
        "\n".join(
            [
                "# Supervised Annotation Pack Summary",
                "",
                "This folder contains two labeling packs for the next-stage supervised upgrades.",
                "",
                "## Complaint-State Pack",
                "",
                f"- Rows: {complaint_summary['rows']}",
                f"- Counts by label: {json.dumps(complaint_summary['counts_by_label'], ensure_ascii=False)}",
                f"- Counts by language: {json.dumps(complaint_summary['counts_by_language'], ensure_ascii=False)}",
                "",
                "## Theme Routing Pack",
                "",
                f"- Rows: {theme_summary['rows']}",
                f"- Counts by theme: {json.dumps(theme_summary['counts_by_theme'], ensure_ascii=False)}",
                f"- Counts by language: {json.dumps(theme_summary['counts_by_language'], ensure_ascii=False)}",
                "",
                "Malay, Chinese, and code-mixed reviews are intentionally over-prioritized in the sampling strategy.",
            ]
        ),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
    parser = build_parser(SPEC)
    args = parser.parse_args(argv)
    print_spec(SPEC)

    if args.describe:
        return 0

    reviews = _load_reviews()
    theme_reviews = _load_theme_reviews()
    complaint_pack, complaint_summary = _build_complaint_pack(reviews)
    theme_pack, theme_summary = _build_theme_pack(theme_reviews)

    complaint_pack.to_csv(COMPLAINT_PACK_CSV, index=False, encoding="utf-8-sig")
    theme_pack.to_csv(THEME_PACK_CSV, index=False, encoding="utf-8-sig")
    _write_guides(complaint_summary, theme_summary)
    _write_summary(complaint_summary, theme_summary)

    manifest = {
        "source_path": str(_source_path()),
        "complaint_state_pack": {
            "path": str(COMPLAINT_PACK_CSV),
            **complaint_summary,
        },
        "theme_routing_pack": {
            "path": str(THEME_PACK_CSV),
            **theme_summary,
        },
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Complaint-state pack: {COMPLAINT_PACK_CSV} ({len(complaint_pack)} rows)")
    print(f"Theme pack: {THEME_PACK_CSV} ({len(theme_pack)} rows)")
    print(f"Manifest: {MANIFEST_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
