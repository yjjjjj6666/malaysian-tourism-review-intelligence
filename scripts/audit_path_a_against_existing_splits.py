#!/usr/bin/env python3
"""Audit frozen Path A hashes against the current Round 9 benchmark splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path-a",
        type=Path,
        default=ROOT / "data/path_a_final_20260806/path_a_multilabel_gold_full_2086.csv",
    )
    parser.add_argument(
        "--round9-dir",
        type=Path,
        default=ROOT / "data/complaint_multilabel_round9_targeted_eval",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "data/path_a_final_20260806"
    )
    return parser.parse_args()


def normalized_hash(value: object) -> str:
    text = " ".join(str(value or "").split()).strip().lower()
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()


def main() -> int:
    args = parse_args()
    path_a = pd.read_csv(args.path_a, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if len(path_a) != 2086 or path_a["review_text_hash"].nunique() != 2086:
        raise ValueError("Frozen Path A must contain 2,086 unique normalized texts")
    path_a_hashes = set(path_a["review_text_hash"])
    complaint_hashes = set(
        path_a.loc[path_a["final_is_complaint"].eq("yes"), "review_text_hash"]
    )

    split_hashes: dict[str, set[str]] = {}
    split_details: dict[str, dict[str, int]] = {}
    overlaps: list[pd.DataFrame] = []
    for split in ["train", "val", "test", "natural_audit"]:
        frame = pd.read_csv(
            args.round9_dir / f"{split}.csv",
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
        frame["normalized_text_hash"] = frame["text"].map(normalized_hash)
        hashes = set(frame["normalized_text_hash"])
        split_hashes[split] = hashes
        overlap_hashes = path_a_hashes & hashes
        complaint_overlap_hashes = complaint_hashes & hashes
        split_details[split] = {
            "round9_rows": int(len(frame)),
            "round9_unique_normalized_texts": int(frame["normalized_text_hash"].nunique()),
            "path_a_overlap_rows": int(len(overlap_hashes)),
            "path_a_complaint_overlap_rows": int(len(complaint_overlap_hashes)),
        }
        if overlap_hashes:
            detail = path_a.loc[path_a["review_text_hash"].isin(overlap_hashes)].copy()
            detail["round9_split"] = split
            overlaps.append(detail)

    pairwise_split_overlap: dict[str, int] = {}
    split_names = list(split_hashes)
    for index, first in enumerate(split_names):
        for second in split_names[index + 1 :]:
            pairwise_split_overlap[f"{first}__{second}"] = int(
                len(split_hashes[first] & split_hashes[second])
            )

    overlap_frame = pd.concat(overlaps, ignore_index=True) if overlaps else pd.DataFrame()
    if not overlap_frame.empty:
        overlap_frame.to_csv(
            args.out_dir / "path_a_overlap_with_round9_splits.csv",
            index=False,
            encoding="utf-8-sig",
        )
    summary = {
        "path_a_rows": int(len(path_a)),
        "path_a_complaint_rows": int(path_a["final_is_complaint"].eq("yes").sum()),
        "path_a_no_complaint_rows": int(path_a["final_is_complaint"].eq("no").sum()),
        "overlap_by_round9_split": split_details,
        "round9_cross_split_duplicate_hashes": pairwise_split_overlap,
        "safe_interpretation": (
            "Any Path A row overlapping Round 9 validation, test, or natural_audit must not be "
            "appended to training under the current split. Either retain it in its existing held-out "
            "role with updated gold or rebuild all internal splits by normalized-text groups."
        ),
    }
    (args.out_dir / "path_a_vs_round9_overlap_audit.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
