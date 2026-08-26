from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "sentiment_grouped_v1"
REPORT_JSON = ROOT / "software_testing" / "grouped_sentiment_split_test_results.json"
REPORT_MD = ROOT / "software_testing" / "GROUPED_SENTIMENT_SPLIT_TEST_REPORT.md"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    master = pd.read_csv(DATA_DIR / "master_deduplicated.csv", low_memory=False)
    splits = {
        "train": pd.read_csv(DATA_DIR / "train.csv", low_memory=False),
        "validation": pd.read_csv(DATA_DIR / "val.csv", low_memory=False),
        "test": pd.read_csv(DATA_DIR / "test.csv", low_memory=False),
    }
    conflicts = pd.read_csv(DATA_DIR / "label_conflict_rows.csv", low_memory=False)
    checks: list[dict[str, object]] = []

    def check(name: str, condition: bool, details: str) -> None:
        checks.append({"name": name, "passed": bool(condition), "details": details})

    check("master row count", len(master) == 15025, f"observed={len(master)}, expected=15025")
    expected_rows = {"train": 10517, "validation": 2254, "test": 2254}
    for name, expected in expected_rows.items():
        check(f"{name} row count", len(splits[name]) == expected, f"observed={len(splits[name])}, expected={expected}")
        check(
            f"{name} unique hashes",
            not splits[name]["normalized_text_hash"].duplicated().any(),
            f"duplicate_hashes={int(splits[name]['normalized_text_hash'].duplicated().sum())}",
        )
        check(
            f"{name} complete text and labels",
            not splits[name][["text", "label", "normalized_text_hash"]].isna().any().any(),
            "required columns contain no missing values",
        )

    hashes = {name: set(frame["normalized_text_hash"]) for name, frame in splits.items()}
    overlap = {
        "train_validation": len(hashes["train"] & hashes["validation"]),
        "train_test": len(hashes["train"] & hashes["test"]),
        "validation_test": len(hashes["validation"] & hashes["test"]),
    }
    check("zero cross-split overlap", not any(overlap.values()), json.dumps(overlap))
    split_union = hashes["train"] | hashes["validation"] | hashes["test"]
    check(
        "split union equals master",
        split_union == set(master["normalized_text_hash"]),
        f"union={len(split_union)}, master={master['normalized_text_hash'].nunique()}",
    )
    check(
        "valid labels",
        set(master["label"]) == {"neg", "neu", "pos"},
        f"labels={sorted(set(master['label']))}",
    )
    check(
        "valid languages",
        set(master["final_lang"]) == {"en", "zh", "ms", "mixed"},
        f"languages={sorted(set(master['final_lang']))}",
    )
    conflict_group_counts = conflicts.groupby("normalized_text_hash")["label"].nunique()
    check(
        "conflict audit row and group counts",
        len(conflicts) == 3669 and len(conflict_group_counts) == 58,
        f"rows={len(conflicts)}, groups={len(conflict_group_counts)}",
    )
    check(
        "every excluded conflict group has multiple labels",
        conflict_group_counts.gt(1).all(),
        f"minimum_label_count={int(conflict_group_counts.min())}",
    )
    old_overlap = manifest["old_split_normalized_text_overlap"]
    check(
        "historical overlap reproduced",
        old_overlap == {"train_validation": 442, "train_test": 423, "validation_test": 142},
        json.dumps(old_overlap),
    )
    for name, file_info in manifest["files"].items():
        path = DATA_DIR / file_info["path"]
        check(
            f"checksum {name}",
            path.exists() and sha256(path) == file_info["sha256"],
            str(path),
        )

    passed = sum(int(item["passed"]) for item in checks)
    payload = {"total": len(checks), "passed": passed, "failed": len(checks) - passed, "checks": checks}
    REPORT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Grouped Sentiment Split Test Report",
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
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
