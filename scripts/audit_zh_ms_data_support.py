#!/usr/bin/env python3
"""Audit Chinese and Malay support across the current thesis datasets."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SENTIMENT_DIR = ROOT / "data/sentiment_grouped_v1"
TOPIC_DIR = ROOT / "data/path_ab_expanded_benchmark_20260806/topic_model"
TAPT_SUMMARY = ROOT / "data/tapt_corpus_summary.json"
OUT_JSON = ROOT / "analysis/P2_ZH_MS_DATA_SUPPORT_AUDIT_2026-08-06.json"
OUT_MD = ROOT / "analysis/P2_ZH_MS_DATA_SUPPORT_AUDIT_2026-08-06.md"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
ML_COLUMNS = [f"ml_{label}" for label in LABELS]


def sentiment_audit() -> dict[str, object]:
    result: dict[str, object] = {}
    for split_name, file_name in [("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")]:
        frame = pd.read_csv(SENTIMENT_DIR / file_name, low_memory=False)
        table = (
            frame.groupby(["lang_group_simple", "label"], dropna=False)
            .size()
            .unstack(fill_value=0)
            .reindex(columns=["neg", "neu", "pos"], fill_value=0)
            .rename(columns={"neg": "negative", "neu": "neutral", "pos": "positive"})
        )
        table["total"] = table.sum(axis=1)
        result[split_name] = {
            str(language): {str(key): int(value) for key, value in row.items()}
            for language, row in table.to_dict("index").items()
        }
    return result


def topic_table(frame: pd.DataFrame) -> dict[str, object]:
    work = frame.copy()
    for column in ML_COLUMNS:
        work[column] = pd.to_numeric(work[column], errors="coerce").fillna(0).astype(int)
    work["label_count_recomputed"] = work[ML_COLUMNS].sum(axis=1)
    output: dict[str, object] = {}
    for language, group in work.groupby("lang_group_final", dropna=False):
        output[str(language)] = {
            "rows": int(len(group)),
            "multi_label_rows": int(group["label_count_recomputed"].gt(1).sum()),
            "label_support": {
                label: int(group[column].sum()) for label, column in zip(LABELS, ML_COLUMNS)
            },
        }
    return output


def topic_audit() -> dict[str, object]:
    result: dict[str, object] = {}
    for split_name, file_name in [("train", "train.csv"), ("validation", "val.csv"), ("test", "test.csv")]:
        result[split_name] = topic_table(pd.read_csv(TOPIC_DIR / file_name, keep_default_na=False))
    result["natural_audit"] = topic_table(
        pd.read_csv(TOPIC_DIR / "natural_audit.csv", keep_default_na=False)
    )
    return result


def count_tapt() -> dict[str, object]:
    summary = json.loads(TAPT_SUMMARY.read_text(encoding="utf-8"))
    return {
        "train_language_distribution": summary["sampling"]["train_language_distribution"],
        "validation_language_distribution": summary["sampling"]["val_language_distribution"],
        "language_source_breakdown": summary["language_source_breakdown"],
    }


def sentiment_rows(data: dict[str, object], language: str) -> list[str]:
    rows: list[str] = []
    for split in ["train", "validation", "test"]:
        values = data[split].get(language, {})
        rows.append(
            f"| {split} | {language} | {values.get('total', 0)} | "
            f"{values.get('negative', 0)} | {values.get('neutral', 0)} | {values.get('positive', 0)} |"
        )
    return rows


def topic_rows(data: dict[str, object], language: str) -> list[str]:
    rows: list[str] = []
    for split in ["train", "validation", "test", "natural_audit"]:
        values = data[split].get(language, {})
        support = values.get("label_support", {})
        rows.append(
            "| " + " | ".join(
                [
                    split,
                    language,
                    str(values.get("rows", 0)),
                    str(values.get("multi_label_rows", 0)),
                    *[str(support.get(label, 0)) for label in LABELS],
                ]
            ) + " |"
        )
    return rows


def render_markdown(payload: dict[str, object]) -> str:
    sentiment = payload["sentiment"]
    topic = payload["complaint_topic"]
    tapt = payload["tapt"]
    lines = [
        "# P2 Chinese and Malay Data-Support Audit",
        "",
        "Date: 2026-08-06",
        "",
        "## Strict conclusion",
        "",
        "The pooled multilingual sentiment benchmark remains usable, but it does not support strong language-specific three-class claims for Chinese or Malay because the held-out neutral supports are only 12 and 4. The current complaint-topic benchmark does not support a Malay-only claim: only eight Malay-dominant internal rows exist, including one row in validation and one in test. Chinese complaint-topic training has meaningful volume, but its test support is too sparse for a stable seven-label language-specific macro-F1; food has one positive, cleanliness has three, and the Chinese test set has no multi-label row.",
        "",
        "The historical `ms_related` value must not be reported as Malay. It includes English-dominant and code-switched reviews. Report `ms` and `mixed` separately.",
        "",
        "## Sentiment support",
        "",
        "| Split | Language | Rows | Negative | Neutral | Positive |",
        "|---|---:|---:|---:|---:|---:|",
        *sentiment_rows(sentiment, "zh"),
        *sentiment_rows(sentiment, "ms"),
        "",
        "Interpretation: Chinese and Malay may contribute to pooled multilingual training. Language-specific macro-F1 must include support counts and uncertainty. The neutral class is the limiting factor.",
        "",
        "## Complaint-topic support",
        "",
        "| Split | Language | Rows | Multi-label | food | service | facility | cleanliness | value | location | other |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *topic_rows(topic, "zh"),
        *topic_rows(topic, "ms"),
        "",
        "Interpretation: the current Chinese subset is useful for pooled training but insufficient for a stable seven-label Chinese result. The Malay subset is insufficient for training or evaluation.",
        "",
        "## TAPT support",
        "",
        f"- Training lines: English {tapt['train_language_distribution']['en']:,}; Chinese {tapt['train_language_distribution']['zh']:,}; Malay {tapt['train_language_distribution']['ms']:,}.",
        f"- Unique tourism-source candidates before Wikipedia supplementation: Chinese {tapt['language_source_breakdown']['zh_tourism_unique']:,}; Malay {tapt['language_source_breakdown']['ms_tourism_unique']:,}.",
        f"- Wikipedia supplementation: Chinese {tapt['language_source_breakdown']['zh_wiki_unique']:,}; Malay {tapt['language_source_breakdown']['ms_wiki_unique']:,}.",
        "",
        "Interpretation: TAPT is numerically balanced, but Malay is mostly general Wikipedia text. The remaining bottleneck is native tourism-domain supervised data, not general Malay exposure.",
        "",
        "## Reporting targets used for this project",
        "",
        "These are design targets, not universal statistical laws:",
        "",
        "- Descriptive language-level reporting: at least 100 held-out rows and at least 20 positives for every interpreted class or label.",
        "- Stronger per-label claims: preferably 30 to 50 held-out positives per label and bootstrap confidence intervals.",
        "- Malay expansion minimum: 300 authentic Malay complaint rows for training plus 100 to 150 permanently held-out rows.",
        "- Malay expansion preferred: 500 to 800 authentic Malay rows, source/venue grouped before splitting.",
        "- Chinese expansion: add 300 to 500 targeted Malaysian Chinese complaints, prioritising food, cleanliness, and true multi-label cases; use public ASAP only as auxiliary supervision or a separate public benchmark.",
        "",
        "## Verified public resources and allowed roles",
        "",
        "| Resource | Verified content | Allowed role | Prohibited interpretation |",
        "|---|---|---|---|",
        "| [ASAP](https://aclanthology.org/2021.naacl-main.167/) | 46,730 manually annotated Chinese restaurant reviews; 18 aspect categories; Apache-2.0 in the local copy | Chinese aspect-to-topic auxiliary training; separate public cross-dataset robustness test after a documented mapping | Do not merge its test split into the Malaysian test set; do not compare raw F1 across datasets |",
        "| [BRCC and SentiBahasaRojak](https://aclanthology.org/2022.coling-1.389/) | Malaysian English-Malay-Chinese code-mixed corpus and sentiment set; reported kappa 0.77 | Public code-mixed sentiment benchmark or language-adaptation ablation | Not tourism complaint gold |",
        "| [Malaysia AI Malaysian Dataset](https://github.com/malaysia-ai/malaysian-dataset) | Malay sentiment and general corpora with mixed semi-supervised, translated, and generated provenance | Auxiliary sentiment or language adaptation after provenance audit | Not automatically human gold; do not redistribute without checking the repository guidance |",
        "| [Malaysia AI pretraining text](https://huggingface.co/datasets/malaysia-ai/pretrain-text-dataset) | Deduplicated Malay, English, Chinese, and Tamil Malaysian web text; 178 GB hosted | Sampled language-adaptive pretraining; tourism-keyword filtering | Unlabelled and not tourism-specific; cannot replace supervised complaint gold |",
        "| [clapAI MultiLingualSentiment](https://huggingface.co/datasets/clapAI/MultiLingualSentiment) | Aggregated three-class sentiment set; 6,661 Malay rows; Apache-2.0 | Auxiliary Malay sentiment ablation after source-level deduplication | Not a clean independent gold set without source/provenance auditing |",
        "| [Malaysia Restaurant Review Datasets](https://www.kaggle.com/datasets/choonkhonng/malaysia-restaurant-review-datasets) | Local copy: 222,020 Google Review and 139,764 TripAdvisor records, mostly English | Unlabelled tourism TAPT pool and new manually labelled candidates | Does not solve native Malay or Chinese scarcity by itself |",
        "",
        "No verified public dataset was found that simultaneously provides Malaysian tourism reviews, native Malay, and this study's seven multi-label complaint topics. Native collection and manual annotation therefore remain necessary.",
        "",
        "## Claim control before the v2 experiment",
        "",
        "Until the expansion is complete, use `multilingual benchmark with English, Chinese, Malay-related, and code-mixed coverage` rather than `balanced trilingual complaint benchmark`. Do not claim Malay-only effectiveness. Keep the current benchmark frozen as v1 and build a separately versioned v2 after annotation, leakage checks, and five-seed evaluation.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    required = [
        SENTIMENT_DIR / "train.csv",
        SENTIMENT_DIR / "val.csv",
        SENTIMENT_DIR / "test.csv",
        TOPIC_DIR / "train.csv",
        TOPIC_DIR / "val.csv",
        TOPIC_DIR / "test.csv",
        TOPIC_DIR / "natural_audit.csv",
        TAPT_SUMMARY,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing audit inputs:\n" + "\n".join(missing))

    payload = {
        "audit_date": "2026-08-06",
        "sentiment": sentiment_audit(),
        "complaint_topic": topic_audit(),
        "tapt": count_tapt(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    OUT_MD.write_text(render_markdown(payload), encoding="utf-8")
    print(json.dumps({"json": str(OUT_JSON), "markdown": str(OUT_MD)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
