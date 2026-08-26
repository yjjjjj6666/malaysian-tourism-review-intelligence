from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "processed" / "master_final_trainable.csv"
DEFAULT_OUTPUT = ROOT / "data" / "sentiment_grouped_v1"
LABEL_ORDER = ("neg", "neu", "pos")
LANGUAGE_ORDER = ("en", "zh", "ms", "mixed")


def standardized_text(value: object) -> str:
    """Return the exact grouping key used by the grouped sentiment benchmark."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", text).strip()


def text_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distribution(df: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": int(len(df)),
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().items()},
        "language_counts": {str(k): int(v) for k, v in df["final_lang"].value_counts().items()},
        "label_language_counts": {
            f"{label}__{language}": int(count)
            for (label, language), count in df.groupby(["label", "final_lang"]).size().items()
        },
    }


def _overlap_counts(splits: dict[str, pd.DataFrame]) -> dict[str, int]:
    hashes = {name: set(frame["normalized_text_hash"]) for name, frame in splits.items()}
    return {
        "train_validation": len(hashes["train"] & hashes["validation"]),
        "train_test": len(hashes["train"] & hashes["test"]),
        "validation_test": len(hashes["validation"] & hashes["test"]),
    }


def _old_split_overlap(data_dir: Path) -> dict[str, int] | None:
    paths = {
        "train": data_dir / "train.csv",
        "validation": data_dir / "val.csv",
        "test": data_dir / "test.csv",
    }
    if not all(path.exists() for path in paths.values()):
        return None
    keys: dict[str, set[str]] = {}
    for name, path in paths.items():
        frame = pd.read_csv(path, usecols=["text"], low_memory=False)
        keys[name] = set(frame["text"].dropna().map(standardized_text))
    return {
        "train_validation": len(keys["train"] & keys["validation"]),
        "train_test": len(keys["train"] & keys["test"]),
        "validation_test": len(keys["validation"] & keys["test"]),
    }


def _representative_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped = frame.groupby("standardized_text", sort=True, dropna=False)
    group_summary = grouped.agg(
        group_size=("text", "size"),
        label_count=("label", "nunique"),
        rating_count=("rating", "nunique"),
        language_count=("final_lang", "nunique"),
        platform_count=("platform", "nunique"),
    )

    conflict_keys = group_summary.index[group_summary["label_count"].gt(1)]
    conflicts = frame[frame["standardized_text"].isin(conflict_keys)].copy()
    if not conflicts.empty:
        conflicts["normalized_text_hash"] = conflicts["standardized_text"].map(text_hash)
        conflicts = conflicts.sort_values(["normalized_text_hash", "label", "review_id"], kind="stable")

    safe = frame[~frame["standardized_text"].isin(conflict_keys)].copy()
    safe["_source_order"] = range(len(safe))
    representatives = safe.sort_values("_source_order", kind="stable").drop_duplicates(
        "standardized_text", keep="first"
    )
    representatives = representatives.set_index("standardized_text", drop=False)

    safe_grouped = safe.groupby("standardized_text", sort=True, dropna=False)
    representatives["duplicate_group_size"] = safe_grouped.size()
    representatives["group_language_count"] = safe_grouped["final_lang"].nunique()
    representatives["group_platform_count"] = safe_grouped["platform"].nunique()
    language_modes = (
        safe.groupby(["standardized_text", "final_lang"], sort=True)
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["standardized_text", "count", "final_lang"], ascending=[True, False, True])
        .drop_duplicates("standardized_text", keep="first")
        .set_index("standardized_text")["final_lang"]
    )
    representatives["final_lang"] = language_modes
    representatives["normalized_text_hash"] = representatives["standardized_text"].map(text_hash)
    representatives = representatives.drop(columns=["_source_order"], errors="ignore").reset_index(drop=True)
    return representatives, conflicts.reset_index(drop=True)


def build_grouped_benchmark(input_path: Path, output_dir: Path, seed: int) -> dict[str, object]:
    raw = pd.read_csv(input_path, low_memory=False)
    required = {"text", "label", "final_lang", "rating", "platform"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")

    initial_rows = len(raw)
    missing_text_rows = int(raw["text"].isna().sum())
    frame = raw[raw["text"].notna()].copy()
    frame["standardized_text"] = frame["text"].map(standardized_text)
    blank_text_rows = int(frame["standardized_text"].eq("").sum())
    frame = frame[frame["standardized_text"].ne("")].copy()
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    frame["final_lang"] = frame["final_lang"].astype(str).str.strip().str.lower()
    frame = frame[frame["label"].isin(LABEL_ORDER) & frame["final_lang"].isin(LANGUAGE_ORDER)].copy()

    unique_nonempty_texts = int(frame["standardized_text"].nunique())
    deduplicated, conflicts = _representative_rows(frame)
    if deduplicated["normalized_text_hash"].duplicated().any():
        raise AssertionError("Deduplication failed: normalized text hashes are not unique.")

    deduplicated["stratify_tag"] = deduplicated["label"] + "__" + deduplicated["final_lang"]
    tag_counts = deduplicated["stratify_tag"].value_counts()
    if tag_counts.min() < 3:
        raise ValueError(f"A label-language stratum is too small for a three-way split: {tag_counts.to_dict()}")

    train_validation, test = train_test_split(
        deduplicated,
        test_size=0.15,
        random_state=seed,
        stratify=deduplicated["stratify_tag"],
    )
    train, validation = train_test_split(
        train_validation,
        test_size=0.17647058823529413,
        random_state=seed,
        stratify=train_validation["stratify_tag"],
    )
    master = deduplicated.drop(columns=["stratify_tag"]).reset_index(drop=True)
    splits = {
        "train": train.drop(columns=["stratify_tag"]).reset_index(drop=True),
        "validation": validation.drop(columns=["stratify_tag"]).reset_index(drop=True),
        "test": test.drop(columns=["stratify_tag"]).reset_index(drop=True),
    }
    overlaps = _overlap_counts(splits)
    if any(overlaps.values()):
        raise AssertionError(f"Grouped split leakage detected: {overlaps}")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "master": output_dir / "master_deduplicated.csv",
        "train": output_dir / "train.csv",
        "validation": output_dir / "val.csv",
        "test": output_dir / "test.csv",
        "conflicts": output_dir / "label_conflict_rows.csv",
    }
    master.to_csv(paths["master"], index=False)
    splits["train"].to_csv(paths["train"], index=False)
    splits["validation"].to_csv(paths["validation"], index=False)
    splits["test"].to_csv(paths["test"], index=False)
    conflicts.to_csv(paths["conflicts"], index=False)
    for name, table in {"master": master, **splits}.items():
        table.to_parquet(output_dir / f"{name}.parquet", index=False)

    manifest: dict[str, object] = {
        "benchmark_name": "sentiment_grouped_v1",
        "random_seed": seed,
        "split_ratio": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "normalization": "Unicode NFKC, Unicode casefold, whitespace collapse, trim",
        "input_path": str(input_path.resolve()),
        "input_rows": int(initial_rows),
        "removed_missing_text_rows": missing_text_rows,
        "removed_blank_after_normalization_rows": blank_text_rows,
        "nonempty_rows_before_deduplication": int(len(frame)),
        "unique_nonempty_normalized_texts": unique_nonempty_texts,
        "label_conflict_groups_removed": int(conflicts["standardized_text"].nunique()),
        "label_conflict_rows_removed": int(len(conflicts)),
        "deduplicated_rows": int(len(master)),
        "duplicate_rows_removed_including_conflict_duplicates": int(len(frame) - len(master)),
        "old_split_normalized_text_overlap": _old_split_overlap(input_path.parent),
        "new_split_normalized_text_overlap": overlaps,
        "distributions": {"master": _distribution(master), **{k: _distribution(v) for k, v in splits.items()}},
        "files": {},
    }
    manifest["files"] = {
        name: {"path": path.name, "sha256": _sha256_file(path), "bytes": path.stat().st_size}
        for name, path in paths.items()
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    report = [
        "# Grouped Sentiment Benchmark Audit",
        "",
        f"- Input rows: {initial_rows:,}",
        f"- Missing text rows removed: {missing_text_rows:,}",
        f"- Unique nonempty standardized texts: {unique_nonempty_texts:,}",
        f"- Conflicting label groups removed: {manifest['label_conflict_groups_removed']:,}",
        f"- Rows contained in conflicting groups: {len(conflicts):,}",
        f"- Final deduplicated benchmark rows: {len(master):,}",
        f"- Train / validation / test: {len(splits['train']):,} / {len(splits['validation']):,} / {len(splits['test']):,}",
        "",
        "## Leakage check",
        "",
        f"- Old train-validation overlap: {manifest['old_split_normalized_text_overlap']['train_validation']:,}",
        f"- Old train-test overlap: {manifest['old_split_normalized_text_overlap']['train_test']:,}",
        f"- Old validation-test overlap: {manifest['old_split_normalized_text_overlap']['validation_test']:,}",
        f"- New train-validation overlap: {overlaps['train_validation']}",
        f"- New train-test overlap: {overlaps['train_test']}",
        f"- New validation-test overlap: {overlaps['validation_test']}",
        "",
        "## Interpretation",
        "",
        "The historical row-level split is retained only for reproducibility. The grouped benchmark is the replacement sentiment evaluation protocol. Exact standardized texts are unique across all new splits, and groups with inconsistent sentiment labels are excluded rather than resolved by majority vote.",
    ]
    (output_dir / "AUDIT_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a leakage-safe, deduplicated sentiment benchmark.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = build_grouped_benchmark(args.input, args.output_dir, args.seed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
