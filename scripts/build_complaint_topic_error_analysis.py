"""
Build a 50-case complaint-topic error-analysis table from the XLM-R baseline test set.

This creates a first-pass analyst table so the thesis can report concrete
misclassification patterns instead of only aggregate scores.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRED = (
    ROOT
    / "results"
    / "complaint_topic_training_round4"
    / "complaint_topic_round4_multiseed_results_20260424_060226"
    / "xlmr_baseline"
    / "seed_42"
    / "test_predictions.csv"
)
OUT_ROOT = ROOT / "results" / "complaint_topic_error_analysis_2026-04-24"

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PRED)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    return parser.parse_args()


def has_code_switch(text: str) -> bool:
    return bool(CJK_RE.search(text or "")) and bool(LATIN_RE.search(text or ""))


def classify_error(row: pd.Series) -> tuple[str, str]:
    predicted = str(row["pred_complaint_topic"])
    gold = str(row["label"])
    text = str(row["text"] or "")
    detected = str(row.get("detected_lang_v2", "") or "")
    verified = str(row.get("verified_lang", "") or "")
    secondary = str(row.get("secondary_topic_optional", "") or "").strip()

    if verified and detected and verified != detected and detected not in {"nan", "None"}:
        return "语言检测错误", f"detected_lang_v2={detected} but verified_lang={verified}"

    if has_code_switch(text) or detected == "code_switched" or verified == "mixed":
        return "code-switching 带来的歧义", "Mixed-language signal likely distorted topic cues."

    if {predicted, gold} == {"food", "service"}:
        return "小类混淆 (food↔service)", "Dining quality and staff/service cues appear together."

    if {predicted, gold} == {"facility_condition", "cleanliness"}:
        return "小类混淆 (facility↔cleanliness)", "Physical environment and hygiene cues overlap."

    lowered = text.lower()
    sarcasm_markers = ["great", "nice", "good", "thanks", "wonderful", "amazing", "fantastic", "but", "\""]
    if any(marker in lowered for marker in sarcasm_markers) and row.get("rating", 5) <= 2:
        return "讽刺 / 隐性投诉", "Surface-positive wording appears inside an overall negative review."

    if secondary or "||" in text or len(text) < 35:
        return "标注本身有争议", "Short or multi-issue review; another human annotator might choose a different primary topic."

    return "标注本身有争议", "Primary complaint is ambiguous even though the review is clearly negative."


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pred_df = pd.read_csv(args.predictions)
    errors = pred_df[pred_df["correct"].astype(str).str.lower() == "false"].copy()
    sampled = errors.sample(n=min(args.sample_size, len(errors)), random_state=args.seed).reset_index(drop=True)
    sampled["case"] = [f"ERR-{i:03d}" for i in range(1, len(sampled) + 1)]

    error_types: list[str] = []
    comments: list[str] = []
    for _, row in sampled.iterrows():
        err_type, comment = classify_error(row)
        error_types.append(err_type)
        comments.append(comment)

    output = pd.DataFrame(
        {
            "case": sampled["case"],
            "review_id": sampled["review_id"],
            "domain": sampled["domain"],
            "verified_lang": sampled["verified_lang"],
            "predicted": sampled["pred_complaint_topic"],
            "true": sampled["label"],
            "error_type": error_types,
            "comment": comments,
            "text": sampled["text"],
        }
    )
    output.to_csv(args.out_dir / "xlmr_baseline_error_analysis_50.csv", index=False, encoding="utf-8-sig")

    summary = output["error_type"].value_counts().to_dict()
    (args.out_dir / "xlmr_baseline_error_analysis_summary.json").write_text(
        json.dumps({"n_cases": len(output), "error_type_counts": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_lines = [
        "# Complaint-Topic Error Analysis",
        "",
        f"- Source predictions: `{args.predictions}`",
        f"- Sampled misclassified cases: `{len(output)}`",
        "",
        "## Error-type counts",
        "",
    ]
    for key, value in summary.items():
        md_lines.append(f"- {key}: {value}")
    (args.out_dir / "README.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("Created error-analysis pack at", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
