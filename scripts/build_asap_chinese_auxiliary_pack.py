#!/usr/bin/env python3
"""Map ASAP negative aspects into a leakage-audited six-label public pack."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASAP_ROOT = ROOT / "data/external_sources/asap/asap-master"
ASAP_DATA = ASAP_ROOT / "data"
INTERNAL = ROOT / "data/path_ab_expanded_benchmark_20260806/internal_master_gold_with_split.csv"
PATH_B = ROOT / "data/path_ab_expanded_benchmark_20260806/topic_model/path_b_full_for_end_to_end.csv"
OUT_DIR = ROOT / "data/chinese_public_asap_20260806"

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

ASPECT_MAP = {
    "Location#Transportation": "location_access",
    "Location#Downtown": "location_access",
    "Location#Easy_to_find": "location_access",
    "Service#Queue": "service",
    "Service#Hospitality": "service",
    "Service#Parking": "location_access",
    "Service#Timely": "service",
    "Price#Level": "value",
    "Price#Cost_effective": "value",
    "Price#Discount": "value",
    "Ambience#Decoration": "facility_condition",
    "Ambience#Noise": "facility_condition",
    "Ambience#Space": "facility_condition",
    "Ambience#Sanitary": "cleanliness",
    "Food#Portion": "food",
    "Food#Taste": "food",
    "Food#Appearance": "food",
    "Food#Recommend": "food",
}


def normalize_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def text_hash(value: object) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def load_exclusion_hashes() -> set[str]:
    hashes: set[str] = set()
    for path in [INTERNAL, PATH_B]:
        frame = pd.read_csv(path, keep_default_na=False, low_memory=False)
        if "normalized_text_sha256" in frame.columns:
            hashes.update(value for value in frame["normalized_text_sha256"].astype(str) if value)
        else:
            hashes.update(frame["text"].map(text_hash))
    return hashes


def map_split(source_split: str, exclusion_hashes: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    input_name = {"train": "train.csv", "validation": "dev.csv", "test": "test.csv"}[source_split]
    frame = pd.read_csv(ASAP_DATA / input_name, keep_default_na=False)
    missing = sorted(set(ASPECT_MAP) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing ASAP aspect columns: {missing}")

    output = pd.DataFrame(
        {
            "public_id": [f"asap_{source_split}_{value}" for value in frame["id"]],
            "source_record_id": frame["id"].astype(str),
            "text": frame["review"].astype(str),
            "rating": pd.to_numeric(frame["star"], errors="coerce"),
            "language_verified": "zh",
            "country": "China",
            "domain": "restaurant",
            "source_dataset": "ASAP",
            "source_split": source_split,
            "split_role": f"public_asap_{source_split}",
        }
    )
    output["normalized_text_sha256"] = output["text"].map(text_hash)
    output["overlaps_current_malaysian_benchmark"] = output["normalized_text_sha256"].isin(exclusion_hashes)

    for label in LABELS:
        matching_aspects = [aspect for aspect, mapped in ASPECT_MAP.items() if mapped == label]
        if matching_aspects:
            output[f"ml_{label}"] = frame[matching_aspects].eq(-1).any(axis=1).astype(int)
        else:
            output[f"ml_{label}"] = 0
    output["label_count"] = output[ML_COLUMNS].sum(axis=1)
    output["is_complaint"] = output["label_count"].gt(0).astype(int)
    output["multi_label_set"] = output.apply(
        lambda row: ";".join(label for label in LABELS if int(row[f"ml_{label}"]) == 1),
        axis=1,
    )
    output["mapping_status"] = "deterministic_from_negative_aspect_labels"
    output["mapping_limit"] = "other_unsupported; evaluate six supported labels only"

    aspect_audit = frame[["id", *ASPECT_MAP]].copy()
    aspect_audit.insert(0, "source_split", source_split)
    return output, aspect_audit


def main() -> int:
    required = [ASAP_DATA / name for name in ["train.csv", "dev.csv", "test.csv"]]
    required.extend([ASAP_ROOT / "LICENSE", INTERNAL, PATH_B])
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing ASAP pack inputs:\n" + "\n".join(missing))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exclusion_hashes = load_exclusion_hashes()
    summary: dict[str, object] = {
        "source": "ASAP (Bu et al., 2021)",
        "source_url": "https://aclanthology.org/2021.naacl-main.167/",
        "license": "Apache-2.0 in local source copy",
        "mapping": ASPECT_MAP,
        "supported_target_labels": [label for label in LABELS if label != "other"],
        "unsupported_target_labels": ["other"],
        "usage": {
            "train": "optional Chinese auxiliary-training ablation only",
            "validation": "public-source development split; never tune the Malaysian benchmark on it",
            "test": "separate public cross-dataset robustness check",
        },
        "cross_dataset_f1_warning": "Do not rank raw F1 against the Malaysian benchmark.",
        "splits": {},
    }
    mapping_rows = []
    for aspect, target in ASPECT_MAP.items():
        mapping_rows.append(
            {
                "asap_aspect": aspect,
                "target_topic": target,
                "source_negative_value": -1,
                "mapping_status": "approved_for_auxiliary_v1",
            }
        )
    pd.DataFrame(mapping_rows).to_csv(OUT_DIR / "asap_to_seven_topic_mapping_v1.csv", index=False, encoding="utf-8-sig")

    mapped_by_split: dict[str, pd.DataFrame] = {}
    aspect_audit_by_split: dict[str, pd.DataFrame] = {}
    quality_counts: dict[str, dict[str, int]] = {}
    for split in ["train", "validation", "test"]:
        mapped, aspect_audit = map_split(split, exclusion_hashes)
        overlap_count = int(mapped["overlaps_current_malaysian_benchmark"].sum())
        mapped = mapped[~mapped["overlaps_current_malaysian_benchmark"]].copy()
        duplicate_mask = mapped.duplicated("normalized_text_sha256", keep=False)
        within_count = int(duplicate_mask.sum())
        mapped = mapped[~duplicate_mask].copy()
        mapped_by_split[split] = mapped
        aspect_audit_by_split[split] = aspect_audit
        quality_counts[split] = {
            "current_benchmark_overlap_removed": overlap_count,
            "within_split_duplicate_rows_removed": within_count,
            "cross_split_duplicate_rows_removed": 0,
        }

    # Preserve held-out material when official ASAP splits contain repeated text.
    test_hashes = set(mapped_by_split["test"]["normalized_text_sha256"])
    validation_cross = mapped_by_split["validation"]["normalized_text_sha256"].isin(test_hashes)
    quality_counts["validation"]["cross_split_duplicate_rows_removed"] = int(validation_cross.sum())
    mapped_by_split["validation"] = mapped_by_split["validation"][~validation_cross].copy()
    heldout_hashes = test_hashes | set(mapped_by_split["validation"]["normalized_text_sha256"])
    train_cross = mapped_by_split["train"]["normalized_text_sha256"].isin(heldout_hashes)
    quality_counts["train"]["cross_split_duplicate_rows_removed"] = int(train_cross.sum())
    mapped_by_split["train"] = mapped_by_split["train"][~train_cross].copy()

    for split in ["train", "validation", "test"]:
        mapped = mapped_by_split[split]
        complaint = mapped[mapped["is_complaint"].eq(1)].copy()
        mapped.to_csv(OUT_DIR / f"asap_{split}_end_to_end_mapped.csv", index=False, encoding="utf-8-sig")
        complaint.to_csv(OUT_DIR / f"asap_{split}_complaint_only_mapped.csv", index=False, encoding="utf-8-sig")
        aspect_audit_by_split[split].to_csv(
            OUT_DIR / f"asap_{split}_source_aspects.csv", index=False, encoding="utf-8-sig"
        )
        summary["splits"][split] = {
            "all_rows": int(len(mapped)),
            "complaint_rows": int(len(complaint)),
            "multi_label_complaint_rows": int(complaint["label_count"].gt(1).sum()),
            **quality_counts[split],
            "label_support": {label: int(complaint[f"ml_{label}"].sum()) for label in LABELS},
        }

    (OUT_DIR / "asap_public_pack_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    readme = f"""# ASAP Chinese Public Auxiliary Pack

This pack maps negative ASAP aspect labels into six supported complaint topics.
The source is the Apache-2.0 local copy of [ASAP](https://aclanthology.org/2021.naacl-main.167/).

Rules:

- Use the mapped training split only in a separately reported auxiliary-training ablation.
- Keep the mapped public test split separate from the Malaysian controlled test.
- Report `other` as unsupported and calculate public-set macro-F1 over the six supported labels only.
- Do not compare raw F1 across the two datasets as if they were the same benchmark.
- Preserve source split boundaries and the mapping table in every experiment archive.

Generated split summary:

```json
{json.dumps(summary['splits'], ensure_ascii=False, indent=2)}
```
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
