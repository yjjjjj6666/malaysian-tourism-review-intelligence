from __future__ import annotations

import gc
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "tmp" / "grouped_sentiment_import_20260624_1349"
REPORTS = STAGE / "reports"
DATA = ROOT / "data" / "sentiment_grouped_v1"
OUTPUT_JSON = ROOT / "software_testing" / "grouped_sentiment_colab_import_verification.json"
OUTPUT_MD = ROOT / "software_testing" / "GROUPED_SENTIMENT_COLAB_IMPORT_VERIFICATION.md"
SEEDS = [13, 42, 77, 123, 3407]


def main() -> int:
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool, details: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "details": details})

    summary = pd.read_csv(REPORTS / "per_run_summary.csv")
    test_gold = pd.read_csv(DATA / "test.csv", low_memory=False).sort_values("normalized_text_hash").reset_index(drop=True)
    check("per-run summary rows", len(summary) == 12, f"observed={len(summary)}, expected=12")

    for model in ("mbert", "xlmr"):
        model_rows = summary[summary["model"].eq(model)]
        check(f"{model} five seeds", sorted(model_rows["seed"].tolist()) == SEEDS, str(sorted(model_rows["seed"].tolist())))
        for seed in SEEDS:
            prediction_path = REPORTS / model / f"seed_{seed}" / "test_predictions.csv"
            predictions = pd.read_csv(prediction_path, low_memory=False).sort_values("normalized_text_hash").reset_index(drop=True)
            aligned = predictions["normalized_text_hash"].equals(test_gold["normalized_text_hash"])
            labels_match = predictions["true_label"].equals(test_gold["label"])
            macro_f1 = f1_score(predictions["true_label"], predictions["pred_label"], average="macro", zero_division=0)
            accuracy = accuracy_score(predictions["true_label"], predictions["pred_label"])
            row = model_rows[model_rows["seed"].eq(seed)].iloc[0]
            metrics_match = abs(macro_f1 - row["test_macro_f1"]) < 1e-12 and abs(accuracy - row["test_accuracy"]) < 1e-12
            check(
                f"{model} seed {seed} predictions",
                len(predictions) == 2254 and aligned and labels_match and metrics_match,
                f"rows={len(predictions)}, aligned={aligned}, labels={labels_match}, macro_f1={macro_f1:.12f}",
            )

    for model in ("mbert", "xlmr"):
        model_dir = STAGE / model
        report_predictions = pd.read_csv(REPORTS / model / "seed_42" / "test_predictions.csv", low_memory=False)
        sample = report_predictions.head(8)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        network = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        network.eval()
        encoded = tokenizer(
            sample["text"].astype(str).tolist(),
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        with torch.no_grad():
            predicted_ids = network(**encoded).logits.argmax(dim=-1).tolist()
        id2label = {int(key): value for key, value in network.config.id2label.items()}
        predicted_labels = [id2label[index] for index in predicted_ids]
        expected_labels = sample["pred_label"].astype(str).tolist()
        check(
            f"{model} seed 42 local model smoke test",
            predicted_labels == expected_labels,
            f"predicted={predicted_labels}, expected={expected_labels}",
        )
        del network, tokenizer, encoded
        gc.collect()

    bootstrap = json.loads((REPORTS / "paired_bootstrap_mbert_minus_xlmr.json").read_text(encoding="utf-8"))
    check(
        "bootstrap direction and bounds",
        bootstrap["comparison"] == "model_b minus model_a"
        and bootstrap["point_delta"] < 0
        and bootstrap["ci_low"] < 0 < bootstrap["ci_high"],
        json.dumps(bootstrap),
    )

    passed = sum(int(item["passed"]) for item in checks)
    payload = {"total": len(checks), "passed": passed, "failed": len(checks) - passed, "checks": checks}
    OUTPUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Grouped Sentiment Colab Import Verification",
        "",
        f"- Total checks: {len(checks)}",
        f"- Passed: {passed}",
        f"- Failed: {len(checks) - passed}",
        "",
        "| Check | Status | Details |",
        "|---|---:|---|",
    ]
    for item in checks:
        status = "PASS" if item["passed"] else "FAIL"
        details = str(item["details"]).replace("|", "/")
        lines.append(f"| {item['name']} | {status} | {details} |")
    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
