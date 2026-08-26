"""Audit the frozen Path B held-out set against all model-development corpora."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FINAL_DIR = ROOT / "data" / "path_b_public_heldout_20260806" / "final_gold_20260806"
GOLD_PATH = FINAL_DIR / "path_b_public_heldout_final_gold_789.csv"
MATRIX_PATH = FINAL_DIR / "path_b_leakage_audit_matrix.csv"
JSON_PATH = FINAL_DIR / "path_b_leakage_audit.json"
REPORT_PATH = FINAL_DIR / "PATH_B_LEAKAGE_AUDIT.md"
MANIFEST_PATH = FINAL_DIR / "path_b_public_heldout_final_manifest.json"


CSV_DATASETS = [
    ("path_a_final_gold", "future_internal_gold", ROOT / "data/path_a_final_20260806/path_a_multilabel_gold_full_2086.csv", "review_text"),
    ("round9_train", "historical_training", ROOT / "data/complaint_multilabel_round9_targeted_eval/train.csv", "text"),
    ("round9_validation", "historical_validation", ROOT / "data/complaint_multilabel_round9_targeted_eval/val.csv", "text"),
    ("round9_test", "historical_controlled_test", ROOT / "data/complaint_multilabel_round9_targeted_eval/test.csv", "text"),
    ("round9_natural_audit", "historical_natural_audit", ROOT / "data/complaint_multilabel_round9_targeted_eval/natural_audit.csv", "text"),
    ("round11_train", "deployment_training", ROOT / "data/complaint_multilabel_round11_train_extension/train.csv", "text"),
    ("round11_validation", "deployment_validation", ROOT / "data/complaint_multilabel_round11_train_extension/val.csv", "text"),
    ("round11_test", "deployment_controlled_test", ROOT / "data/complaint_multilabel_round11_train_extension/test.csv", "text"),
    ("round11_natural_audit", "deployment_natural_audit", ROOT / "data/complaint_multilabel_round11_train_extension/natural_audit.csv", "text"),
    ("round11_gate_train", "gate_training", ROOT / "data/no_complaint_gate_round11/train.csv", "text"),
    ("round11_gate_validation", "gate_validation", ROOT / "data/no_complaint_gate_round11/val.csv", "text"),
    ("round11_gate_test", "gate_test", ROOT / "data/no_complaint_gate_round11/test.csv", "text"),
    ("round11_gate_natural_audit", "gate_natural_audit", ROOT / "data/no_complaint_gate_round11/natural_audit.csv", "text"),
    ("round10_external_eval", "external_evaluation", ROOT / "data/new_audit_like_2026/annotation/round10_new_audit_like_eval_ready.csv", "text"),
    ("round4_all_gold", "historical_gold", ROOT / "data/complaint_gold_round4/complaint_gold_all_round4.csv", "text"),
    ("sentiment_grouped_train", "sentiment_training", ROOT / "data/sentiment_grouped_v1/train.csv", "text"),
    ("sentiment_grouped_validation", "sentiment_validation", ROOT / "data/sentiment_grouped_v1/val.csv", "text"),
    ("sentiment_grouped_test", "sentiment_test", ROOT / "data/sentiment_grouped_v1/test.csv", "text"),
    ("warehouse_master", "source_warehouse", ROOT / "data/processed/master_all_langtagged.csv", "text"),
]


def normalize_text(text: object, *, alnum_only: bool = False) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    if alnum_only:
        value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip()


def digest(text: object, *, alnum_only: bool = False) -> str:
    return hashlib.sha256(normalize_text(text, alnum_only=alnum_only).encode("utf-8")).hexdigest()


def read_csv_texts(path: Path, column: str) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    values: list[str] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        reader = csv.DictReader(handle)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"{path} is missing text column {column!r}")
        for row in reader:
            text = str(row.get(column, "") or "").strip()
            if text:
                values.append(text)
    return values


def main() -> int:
    with GOLD_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        gold_rows = list(csv.DictReader(handle))
    gold_exact = {digest(row["review_text"]): row["public_id"] for row in gold_rows}
    gold_alnum = {digest(row["review_text"], alnum_only=True): row["public_id"] for row in gold_rows}
    if len(gold_exact) != len(gold_rows) or len(gold_alnum) != len(gold_rows):
        raise ValueError("Path B contains an internal normalized-text duplicate")

    results: list[dict[str, object]] = []
    for dataset, role, path, column in CSV_DATASETS:
        texts = read_csv_texts(path, column)
        exact_hashes = {digest(text) for text in texts}
        alnum_hashes = {digest(text, alnum_only=True) for text in texts}
        exact_overlap = sorted(set(gold_exact) & exact_hashes)
        alnum_overlap = sorted(set(gold_alnum) & alnum_hashes)
        results.append(
            {
                "dataset": dataset,
                "role": role,
                "source_path": str(path.relative_to(ROOT)),
                "source_rows_nonempty": len(texts),
                "source_unique_normalized_texts": len(exact_hashes),
                "exact_normalized_overlap_count": len(exact_overlap),
                "alnum_normalized_overlap_count": len(alnum_overlap),
                "overlapping_path_b_ids": ";".join(sorted({gold_alnum[item] for item in alnum_overlap})),
            }
        )

    tapt_path = ROOT / "data/tapt_corpus.txt"
    with tapt_path.open("r", encoding="utf-8", errors="replace") as handle:
        tapt_texts = [line.strip() for line in handle if line.strip()]
    tapt_exact = {digest(text) for text in tapt_texts}
    tapt_alnum = {digest(text, alnum_only=True) for text in tapt_texts}
    exact_overlap = sorted(set(gold_exact) & tapt_exact)
    alnum_overlap = sorted(set(gold_alnum) & tapt_alnum)
    results.append(
        {
            "dataset": "tapt_corpus",
            "role": "continued_pretraining",
            "source_path": str(tapt_path.relative_to(ROOT)),
            "source_rows_nonempty": len(tapt_texts),
            "source_unique_normalized_texts": len(tapt_exact),
            "exact_normalized_overlap_count": len(exact_overlap),
            "alnum_normalized_overlap_count": len(alnum_overlap),
            "overlapping_path_b_ids": ";".join(sorted({gold_alnum[item] for item in alnum_overlap})),
        }
    )

    with MATRIX_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    failing = [
        row for row in results
        if int(row["exact_normalized_overlap_count"]) > 0
        or int(row["alnum_normalized_overlap_count"]) > 0
    ]
    audit = {
        "path_b_rows": len(gold_rows),
        "normalization": "Unicode NFKC + casefold + whitespace collapse; second pass also removes punctuation",
        "datasets_checked": len(results),
        "all_zero_overlap": not failing,
        "failing_datasets": failing,
        "matrix": results,
        "usage_rule": "Path B remains evaluation-only and is excluded from every model-development corpus.",
    }
    JSON_PATH.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Path B Leakage Audit",
        "",
        "Date: 2026-08-06",
        "",
        f"Path B rows checked: {len(gold_rows)}",
        f"Development/evaluation corpora checked: {len(results)}",
        f"All exact and punctuation-insensitive normalized overlaps are zero: **{'yes' if not failing else 'no'}**",
        "",
        "| Dataset | Role | Rows | Exact overlap | Punctuation-insensitive overlap |",
        "|---|---|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['dataset']} | {row['role']} | {row['source_rows_nonempty']:,} | "
            f"{row['exact_normalized_overlap_count']} | {row['alnum_normalized_overlap_count']} |"
        )
    lines.extend(
        [
            "",
            "The audit checks exact normalized text and a stricter punctuation-insensitive form. It does not use",
            "Path B labels for model selection. Path B remains excluded from training, validation, TAPT, threshold",
            "selection, calibration, and error-driven repair.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["leakage_audit_status"] = "passed" if not failing else "failed"
    manifest["leakage_audit"] = {
        "datasets_checked": len(results),
        "exact_normalized_overlap_total": sum(int(row["exact_normalized_overlap_count"]) for row in results),
        "alnum_normalized_overlap_total": sum(int(row["alnum_normalized_overlap_count"]) for row in results),
        "matrix_file": str(MATRIX_PATH.relative_to(ROOT)),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "path_b_rows": len(gold_rows),
        "datasets_checked": len(results),
        "all_zero_overlap": not failing,
        "failing_datasets": failing,
        "matrix": str(MATRIX_PATH),
    }, ensure_ascii=False, indent=2))
    return 0 if not failing else 1


if __name__ == "__main__":
    raise SystemExit(main())
