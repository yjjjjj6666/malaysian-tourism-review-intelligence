from __future__ import annotations

import argparse
import bz2
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SOURCE_FILES = [
    ROOT / "data" / "tier1" / "tier1_malaysia_venue.csv",
    ROOT / "data" / "processed" / "kaggle_google_review_training_pool.csv",
    ROOT / "data" / "processed" / "master_all_langtagged.csv",
    ROOT / "data" / "raw" / "master_all_raw.csv",
    ROOT / "scrapers" / "output" / "ctrip_verified_malaysia_attractions_raw.csv",
]

DEFAULT_EXCLUDE_FILES = [
    ROOT / "data" / "complaint_gold_round4" / "complaint_gold_neg_only_val.csv",
    ROOT / "data" / "complaint_gold_round4" / "complaint_gold_neg_only_test.csv",
    ROOT / "data" / "complaint_gold_round4" / "complaint_gold_natural_audit_all.csv",
    ROOT / "data" / "final" / "tier1_eval_val.csv",
    ROOT / "data" / "final" / "tier1_eval_test.csv",
    ROOT / "data" / "processed" / "val.csv",
    ROOT / "data" / "processed" / "test.csv",
]

TEXT_COLUMNS = ["text", "review_text", "content", "comment", "review"]
LANG_COLUMNS = [
    "verified_lang",
    "final_lang",
    "lang_group_final",
    "lang_group_simple",
    "lang_group",
    "detected_lang_v2",
    "detected_lang",
    "review_language",
    "lang_raw",
    "lang_hint",
]

MALAY_WORDS = {
    "ada",
    "akan",
    "apa",
    "baik",
    "banyak",
    "bersih",
    "bilik",
    "boleh",
    "buruk",
    "dan",
    "dengan",
    "di",
    "ini",
    "itu",
    "kami",
    "kerana",
    "kurang",
    "lagi",
    "layanan",
    "mahal",
    "makanan",
    "masih",
    "mereka",
    "murah",
    "sangat",
    "saya",
    "sedap",
    "semua",
    "servis",
    "sini",
    "tak",
    "tempat",
    "tetapi",
    "tidak",
    "untuk",
    "yang",
}

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
WORD_RE = re.compile(r"[A-Za-z]+")
SPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")
REF_RE = re.compile(r"<ref[^>]*>.*?</ref>", flags=re.IGNORECASE | re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
FILE_LINK_RE = re.compile(r"\[\[(?:File|Image|Berkas|Fail):[^\]]+\]\]", flags=re.IGNORECASE)
WIKI_LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
EXTERNAL_LINK_RE = re.compile(r"\[https?://[^\s\]]+\s*([^\]]*)\]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a language-balanced, leakage-excluded TAPT corpus for MY-TourXLM-R."
    )
    parser.add_argument("--source", nargs="*", type=Path, default=DEFAULT_SOURCE_FILES)
    parser.add_argument("--exclude", nargs="*", type=Path, default=DEFAULT_EXCLUDE_FILES)
    parser.add_argument("--target-per-lang", type=int, default=50_000)
    parser.add_argument("--val-per-lang", type=int, default=2_000)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--min-chars", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=1500)
    parser.add_argument("--chunksize", type=int, default=50_000)
    parser.add_argument(
        "--add-wiki-ms",
        action="store_true",
        help="Add Malay Wikipedia text through HuggingFace datasets streaming.",
    )
    parser.add_argument(
        "--wiki-ms-dump",
        type=Path,
        default=None,
        help="Optional local Malay Wikipedia XML dump (.xml or .xml.bz2). Implies --add-wiki-ms.",
    )
    parser.add_argument("--wiki-ms-dataset", default="wikimedia/wikipedia")
    parser.add_argument("--wiki-ms-config", default="20231101.ms")
    parser.add_argument(
        "--wiki-ms-max-unique",
        type=int,
        default=80_000,
        help="Maximum unique Malay Wikipedia sentences to add before sampling.",
    )
    parser.add_argument(
        "--add-wiki-zh",
        action="store_true",
        help="Add Chinese Wikipedia text through HuggingFace datasets streaming.",
    )
    parser.add_argument(
        "--wiki-zh-dump",
        type=Path,
        default=None,
        help="Optional Chinese Wikipedia XML dump (.xml or .xml.bz2). Implies --add-wiki-zh.",
    )
    parser.add_argument("--wiki-zh-dataset", default="wikimedia/wikipedia")
    parser.add_argument("--wiki-zh-config", default="20231101.zh")
    parser.add_argument(
        "--wiki-zh-max-unique",
        type=int,
        default=80_000,
        help="Maximum unique Chinese Wikipedia sentences to add before sampling.",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "tapt_corpus.txt")
    parser.add_argument("--val-out", type=Path, default=ROOT / "data" / "tapt_corpus_val.txt")
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=ROOT / "data" / "tapt_corpus_summary.json",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return SPACE_RE.sub(" ", text).strip()


def text_hash(text: str) -> str:
    return hashlib.sha1(text.lower().encode("utf-8")).hexdigest()


def choose_text(row: pd.Series) -> str:
    for column in TEXT_COLUMNS:
        if column in row.index:
            text = normalize_text(row[column])
            if text:
                return text
    return ""


def normalize_lang_hint(value: object) -> str | None:
    text = normalize_text(value).lower()
    if not text:
        return None
    if text in {"mixed", "unknown", "other", "nan", "none", "null"}:
        return None
    if text in {"zh", "zho", "chi", "chinese", "cn", "zh-cn", "zh-hans", "zh-hant", "mandarin"}:
        return "zh"
    if text in {"ms", "msa", "malay", "bm", "bahasa", "bahasa malaysia", "malaysian"}:
        return "ms"
    if text in {"en", "eng", "english"}:
        return "en"
    if "chinese" in text or text.startswith("zh"):
        return "zh"
    if "malay" in text or text.startswith("ms"):
        return "ms"
    if "english" in text or text.startswith("en"):
        return "en"
    return None


def malay_hit_count(text: str) -> int:
    tokens = {token.lower() for token in WORD_RE.findall(text)}
    return len(tokens & MALAY_WORDS)


def infer_language(text: str, row: pd.Series) -> tuple[str, str]:
    if CJK_RE.search(text):
        return "zh", "cjk"

    for column in LANG_COLUMNS:
        if column not in row.index:
            continue
        hint = normalize_lang_hint(row[column])
        if hint in {"zh", "en", "ms"}:
            return hint, f"hint:{hint}"

    hits = malay_hit_count(text)
    if hits >= 2:
        return "ms", "malay_keyword"

    return "en", "default_en"


def strip_wiki_markup(text: str) -> str:
    text = REF_RE.sub(" ", text)
    text = FILE_LINK_RE.sub(" ", text)
    for _ in range(3):
        text = TEMPLATE_RE.sub(" ", text)
    text = WIKI_LINK_RE.sub(r"\1", text)
    text = EXTERNAL_LINK_RE.sub(r"\1", text)
    text = TAG_RE.sub(" ", text)
    text = text.replace("'''", "").replace("''", "")
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(("|", "{|", "|}", "!", "=", "__")):
            continue
        cleaned_lines.append(line)
    return normalize_text(" ".join(cleaned_lines))


def iter_text_segments(text: str) -> Iterable[str]:
    clean = strip_wiki_markup(text)
    for segment in SENTENCE_SPLIT_RE.split(clean):
        segment = normalize_text(segment)
        if segment:
            yield segment


def xml_local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def open_text_dump(path: Path):
    if path.suffix.lower() == ".bz2":
        return bz2.open(path, "rb")
    return path.open("rb")


def iter_wiki_dump_articles(path: Path) -> Iterable[str]:
    with open_text_dump(path) as handle:
        context = ET.iterparse(handle, events=("end",))
        for _, elem in context:
            if xml_local_name(elem.tag) != "page":
                continue

            namespace = None
            article_text = None
            for child in elem.iter():
                local = xml_local_name(child.tag)
                if local == "ns" and namespace is None:
                    namespace = child.text or ""
                elif local == "text":
                    article_text = child.text or ""

            if namespace == "0" and article_text:
                yield article_text
            elem.clear()


def iter_hf_wiki_articles(dataset_name: str, config_name: str, option_name: str) -> Iterable[str]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            f"The {option_name} option requires the 'datasets' package. "
            "Install it or pass a local Wikipedia XML dump."
        ) from exc

    dataset = load_dataset(dataset_name, config_name, split="train", streaming=True)
    for record in dataset:
        text = record.get("text", "")
        if text:
            yield str(text)


def csv_chunks(path: Path, chunksize: int) -> Iterable[pd.DataFrame]:
    yield from pd.read_csv(
        path,
        chunksize=chunksize,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        on_bad_lines="skip",
    )


def collect_exclusion_hashes(paths: list[Path], chunksize: int) -> tuple[set[str], dict[str, dict[str, int]]]:
    hashes: set[str] = set()
    stats: dict[str, dict[str, int]] = {}

    for path in paths:
        resolved = resolve_path(path)
        key = str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)
        stats[key] = {"exists": int(resolved.exists()), "rows": 0, "texts": 0, "hashes_added": 0}
        if not resolved.exists():
            continue
        before = len(hashes)
        for chunk in csv_chunks(resolved, chunksize):
            stats[key]["rows"] += len(chunk)
            for _, row in chunk.iterrows():
                text = choose_text(row)
                if not text:
                    continue
                stats[key]["texts"] += 1
                hashes.add(text_hash(text))
        stats[key]["hashes_added"] = len(hashes) - before
    return hashes, stats


def init_source_stats(exists: bool) -> dict[str, object]:
    return {
        "exists": exists,
        "rows": 0,
        "missing_text": 0,
        "extracted_text": 0,
        "filtered_too_short": 0,
        "filtered_too_long": 0,
        "leakage_removed": 0,
        "duplicates_removed": 0,
        "kept": 0,
        "kept_by_language": {"en": 0, "zh": 0, "ms": 0},
    }


def collect_candidates(
    paths: list[Path],
    exclusion_hashes: set[str],
    min_chars: int,
    max_chars: int,
    chunksize: int,
) -> tuple[dict[str, list[str]], dict[str, object]]:
    candidates: dict[str, list[str]] = {"en": [], "zh": [], "ms": []}
    seen: set[str] = set()
    source_stats: dict[str, dict[str, object]] = {}
    raw_language_distribution: Counter[str] = Counter()
    language_reason_distribution: Counter[str] = Counter()
    text_lengths: dict[str, list[int]] = {"en": [], "zh": [], "ms": []}

    for path in paths:
        resolved = resolve_path(path)
        key = str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)
        stats = init_source_stats(resolved.exists())
        source_stats[key] = stats
        if not resolved.exists():
            continue

        for chunk in csv_chunks(resolved, chunksize):
            stats["rows"] = int(stats["rows"]) + len(chunk)
            for _, row in chunk.iterrows():
                text = choose_text(row)
                if not text:
                    stats["missing_text"] = int(stats["missing_text"]) + 1
                    continue
                stats["extracted_text"] = int(stats["extracted_text"]) + 1
                if len(text) < min_chars:
                    stats["filtered_too_short"] = int(stats["filtered_too_short"]) + 1
                    continue
                if len(text) > max_chars:
                    stats["filtered_too_long"] = int(stats["filtered_too_long"]) + 1
                    continue

                lang, reason = infer_language(text, row)
                raw_language_distribution[lang] += 1
                language_reason_distribution[reason] += 1

                h = text_hash(text)
                if h in exclusion_hashes:
                    stats["leakage_removed"] = int(stats["leakage_removed"]) + 1
                    continue
                if h in seen:
                    stats["duplicates_removed"] = int(stats["duplicates_removed"]) + 1
                    continue

                seen.add(h)
                candidates[lang].append(text)
                text_lengths[lang].append(len(text))
                stats["kept"] = int(stats["kept"]) + 1
                kept_by_language = stats["kept_by_language"]
                assert isinstance(kept_by_language, dict)
                kept_by_language[lang] = int(kept_by_language[lang]) + 1

    total_keys = [
        "rows",
        "missing_text",
        "extracted_text",
        "filtered_too_short",
        "filtered_too_long",
        "leakage_removed",
        "duplicates_removed",
        "kept",
    ]
    aggregate_totals = {
        key: sum(int(stats[key]) for stats in source_stats.values())
        for key in total_keys
    }

    aggregate_stats = {
        "sources": source_stats,
        "totals": aggregate_totals,
        "raw_language_distribution_after_filter_before_dedup": dict(raw_language_distribution),
        "language_reason_distribution": dict(language_reason_distribution),
        "unique_candidate_distribution": {lang: len(items) for lang, items in candidates.items()},
        "average_text_length_by_language": {
            lang: (sum(lengths) / len(lengths) if lengths else 0.0)
            for lang, lengths in text_lengths.items()
        },
        "total_unique_candidates": sum(len(items) for items in candidates.values()),
    }
    return candidates, aggregate_stats


def rebuild_seen_hashes(candidates: dict[str, list[str]]) -> set[str]:
    return {text_hash(text) for items in candidates.values() for text in items}


def recalculate_collection_summary(
    candidates: dict[str, list[str]],
    aggregate_stats: dict[str, object],
) -> None:
    aggregate_stats["unique_candidate_distribution"] = {
        lang: len(items) for lang, items in candidates.items()
    }
    aggregate_stats["average_text_length_by_language"] = {
        lang: (sum(len(text) for text in items) / len(items) if items else 0.0)
        for lang, items in candidates.items()
    }
    aggregate_stats["total_unique_candidates"] = sum(len(items) for items in candidates.values())


def add_wiki_candidates(
    candidates: dict[str, list[str]],
    aggregate_stats: dict[str, object],
    exclusion_hashes: set[str],
    *,
    lang: str,
    label: str,
    option_name: str,
    min_chars: int,
    max_chars: int,
    max_unique: int,
    dump_path: Path | None,
    dataset_name: str,
    config_name: str,
) -> dict[str, object]:
    if max_unique <= 0:
        raise ValueError(f"--wiki-{lang}-max-unique must be positive")
    if lang not in candidates:
        raise ValueError(f"Unsupported wiki supplement language: {lang}")

    seen = rebuild_seen_hashes(candidates)
    stats = init_source_stats(True)
    stats.update(
        {
            "source_type": f"wiki_{lang}_dump" if dump_path else f"wiki_{lang}_hf",
            "language": lang,
            "dataset": dataset_name,
            "config": config_name,
            "dump_path": str(dump_path.relative_to(ROOT) if dump_path and dump_path.is_relative_to(ROOT) else dump_path)
            if dump_path
            else None,
            "max_unique": max_unique,
            "raw_after_filter_before_dedup": 0,
            "stopped_at_max_unique": False,
        }
    )

    if dump_path:
        resolved = resolve_path(dump_path)
        if not resolved.exists():
            raise FileNotFoundError(f"{label} Wikipedia dump not found: {resolved}")
        stats["dump_path"] = str(resolved.relative_to(ROOT) if resolved.is_relative_to(ROOT) else resolved)
        article_iter = iter_wiki_dump_articles(resolved)
        source_key = f"wiki_{lang}_dump:{stats['dump_path']}"
    else:
        article_iter = iter_hf_wiki_articles(dataset_name, config_name, option_name)
        source_key = f"wiki_{lang}_hf:{dataset_name}:{config_name}"

    for article in article_iter:
        stats["rows"] = int(stats["rows"]) + 1
        for text in iter_text_segments(article):
            stats["extracted_text"] = int(stats["extracted_text"]) + 1
            if len(text) < min_chars:
                stats["filtered_too_short"] = int(stats["filtered_too_short"]) + 1
                continue
            if len(text) > max_chars:
                stats["filtered_too_long"] = int(stats["filtered_too_long"]) + 1
                continue

            stats["raw_after_filter_before_dedup"] = int(stats["raw_after_filter_before_dedup"]) + 1
            h = text_hash(text)
            if h in exclusion_hashes:
                stats["leakage_removed"] = int(stats["leakage_removed"]) + 1
                continue
            if h in seen:
                stats["duplicates_removed"] = int(stats["duplicates_removed"]) + 1
                continue

            seen.add(h)
            candidates[lang].append(text)
            stats["kept"] = int(stats["kept"]) + 1
            kept_by_language = stats["kept_by_language"]
            assert isinstance(kept_by_language, dict)
            kept_by_language[lang] = int(kept_by_language[lang]) + 1

            if int(stats["kept"]) >= max_unique:
                stats["stopped_at_max_unique"] = True
                break
        if int(stats["kept"]) >= max_unique:
            break

    sources = aggregate_stats["sources"]
    assert isinstance(sources, dict)
    sources[source_key] = stats

    totals = aggregate_stats["totals"]
    assert isinstance(totals, dict)
    for key in [
        "rows",
        "missing_text",
        "extracted_text",
        "filtered_too_short",
        "filtered_too_long",
        "leakage_removed",
        "duplicates_removed",
        "kept",
    ]:
        totals[key] = int(totals[key]) + int(stats[key])

    raw_distribution = aggregate_stats["raw_language_distribution_after_filter_before_dedup"]
    assert isinstance(raw_distribution, dict)
    raw_distribution[lang] = int(raw_distribution.get(lang, 0)) + int(stats["raw_after_filter_before_dedup"])

    reason_distribution = aggregate_stats["language_reason_distribution"]
    assert isinstance(reason_distribution, dict)
    reason_key = f"wiki_{lang}"
    reason_distribution[reason_key] = int(reason_distribution.get(reason_key, 0)) + int(
        stats["raw_after_filter_before_dedup"]
    )

    recalculate_collection_summary(candidates, aggregate_stats)
    return stats


def sample_language_items(
    items: list[str],
    target_count: int,
    rng: random.Random,
) -> tuple[list[str], int]:
    if not items:
        return [], 0
    if len(items) >= target_count:
        return rng.sample(items, target_count), 0
    repeated = target_count - len(items)
    sampled = list(items) + [rng.choice(items) for _ in range(repeated)]
    rng.shuffle(sampled)
    return sampled, repeated


def split_and_balance(
    candidates: dict[str, list[str]],
    target_per_lang: int,
    val_per_lang: int,
    val_fraction: float,
    seed: int,
) -> tuple[list[str], list[str], dict[str, object]]:
    rng = random.Random(seed)
    train_all: list[str] = []
    val_all: list[str] = []
    split_summary: dict[str, object] = {
        "train_language_distribution": {},
        "val_language_distribution": {},
        "train_repeat_sampling_count_by_language": {},
        "validation_repeat_sampling_count_by_language": {},
        "repeat_sampling_count_by_language": {},
        "unique_train_pool_by_language": {},
        "unique_val_pool_by_language": {},
    }

    for lang in ["en", "zh", "ms"]:
        items = list(candidates[lang])
        if not items:
            raise RuntimeError(f"No valid TAPT candidates for language {lang}.")
        rng.shuffle(items)

        val_count = min(val_per_lang, max(1, int(round(len(items) * val_fraction))))
        if len(items) > 1:
            val_count = min(val_count, len(items) - 1)
        val_pool = items[:val_count]
        train_pool = items[val_count:]
        if not train_pool:
            train_pool = items

        train_items, train_repeats = sample_language_items(train_pool, target_per_lang, rng)
        val_items, val_repeats = sample_language_items(val_pool, val_per_lang, rng)
        train_all.extend(train_items)
        val_all.extend(val_items)

        split_summary["train_language_distribution"][lang] = len(train_items)
        split_summary["val_language_distribution"][lang] = len(val_items)
        split_summary["train_repeat_sampling_count_by_language"][lang] = train_repeats
        split_summary["validation_repeat_sampling_count_by_language"][lang] = val_repeats
        split_summary["repeat_sampling_count_by_language"][lang] = train_repeats + val_repeats
        split_summary["unique_train_pool_by_language"][lang] = len(train_pool)
        split_summary["unique_val_pool_by_language"][lang] = len(val_pool)

    rng.shuffle(train_all)
    rng.shuffle(val_all)
    return train_all, val_all, split_summary


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_text_file(path: Path) -> dict[str, object]:
    line_count = 0
    char_count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.rstrip("\n")
            line_count += 1
            char_count += len(text)
    return {
        "path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "line_count": line_count,
        "average_chars": char_count / line_count if line_count else 0.0,
    }


def main() -> int:
    args = parse_args()
    if args.target_per_lang <= 0:
        raise ValueError("--target-per-lang must be positive")
    if args.val_per_lang <= 0:
        raise ValueError("--val-per-lang must be positive")
    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1")

    source_paths = [resolve_path(path) for path in args.source]
    exclude_paths = [resolve_path(path) for path in args.exclude]
    out_path = resolve_path(args.out)
    val_out_path = resolve_path(args.val_out)
    summary_out_path = resolve_path(args.summary_out)

    print("Collecting eval leakage hashes...")
    exclusion_hashes, exclusion_stats = collect_exclusion_hashes(exclude_paths, args.chunksize)
    print(f"Collected {len(exclusion_hashes):,} eval hashes.")

    print("Collecting source candidates...")
    candidates, aggregate_stats = collect_candidates(
        source_paths,
        exclusion_hashes,
        args.min_chars,
        args.max_chars,
        args.chunksize,
    )
    ms_tourism_unique = len(candidates["ms"])
    zh_tourism_unique = len(candidates["zh"])
    use_wiki_ms = args.add_wiki_ms or args.wiki_ms_dump is not None
    use_wiki_zh = args.add_wiki_zh or args.wiki_zh_dump is not None
    wiki_ms_stats = None
    wiki_zh_stats = None
    if use_wiki_ms:
        print("Adding Malay Wikipedia candidates...")
        wiki_ms_stats = add_wiki_candidates(
            candidates,
            aggregate_stats,
            exclusion_hashes,
            lang="ms",
            label="Malay",
            option_name="--add-wiki-ms",
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            max_unique=args.wiki_ms_max_unique,
            dump_path=resolve_path(args.wiki_ms_dump) if args.wiki_ms_dump else None,
            dataset_name=args.wiki_ms_dataset,
            config_name=args.wiki_ms_config,
        )
        print(
            "Malay Wikipedia added:",
            {
                "kept": wiki_ms_stats["kept"],
                "duplicates_removed": wiki_ms_stats["duplicates_removed"],
                "filtered_too_short": wiki_ms_stats["filtered_too_short"],
                "filtered_too_long": wiki_ms_stats["filtered_too_long"],
            },
        )
    if use_wiki_zh:
        print("Adding Chinese Wikipedia candidates...")
        wiki_zh_stats = add_wiki_candidates(
            candidates,
            aggregate_stats,
            exclusion_hashes,
            lang="zh",
            label="Chinese",
            option_name="--add-wiki-zh",
            min_chars=args.min_chars,
            max_chars=args.max_chars,
            max_unique=args.wiki_zh_max_unique,
            dump_path=resolve_path(args.wiki_zh_dump) if args.wiki_zh_dump else None,
            dataset_name=args.wiki_zh_dataset,
            config_name=args.wiki_zh_config,
        )
        print(
            "Chinese Wikipedia added:",
            {
                "kept": wiki_zh_stats["kept"],
                "duplicates_removed": wiki_zh_stats["duplicates_removed"],
                "filtered_too_short": wiki_zh_stats["filtered_too_short"],
                "filtered_too_long": wiki_zh_stats["filtered_too_long"],
            },
        )

    print("Unique candidates:", {lang: len(items) for lang, items in candidates.items()})
    ms_wiki_unique = int(wiki_ms_stats["kept"]) if wiki_ms_stats else 0
    ms_total_unique = len(candidates["ms"])
    zh_wiki_unique = int(wiki_zh_stats["kept"]) if wiki_zh_stats else 0
    zh_total_unique = len(candidates["zh"])
    train_lines, val_lines, split_summary = split_and_balance(
        candidates,
        args.target_per_lang,
        args.val_per_lang,
        args.val_fraction,
        args.seed,
    )

    write_lines(out_path, train_lines)
    write_lines(val_out_path, val_lines)

    summary = {
        "config": {
            "target_per_lang": args.target_per_lang,
            "val_per_lang": args.val_per_lang,
            "val_fraction": args.val_fraction,
            "seed": args.seed,
            "min_chars": args.min_chars,
            "max_chars": args.max_chars,
            "chunksize": args.chunksize,
            "add_wiki_ms": use_wiki_ms,
            "wiki_ms_dataset": args.wiki_ms_dataset,
            "wiki_ms_config": args.wiki_ms_config,
            "wiki_ms_dump": str(resolve_path(args.wiki_ms_dump)) if args.wiki_ms_dump else None,
            "wiki_ms_max_unique": args.wiki_ms_max_unique,
            "add_wiki_zh": use_wiki_zh,
            "wiki_zh_dataset": args.wiki_zh_dataset,
            "wiki_zh_config": args.wiki_zh_config,
            "wiki_zh_dump": str(resolve_path(args.wiki_zh_dump)) if args.wiki_zh_dump else None,
            "wiki_zh_max_unique": args.wiki_zh_max_unique,
            "text_columns_priority": TEXT_COLUMNS,
            "language_columns_priority": LANG_COLUMNS,
            "malay_keyword_min_hits": 2,
            "source_files": [
                str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path) for path in source_paths
            ],
            "exclude_files": [
                str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path) for path in exclude_paths
            ],
        },
        "exclusion": {
            "total_eval_hashes": len(exclusion_hashes),
            "files": exclusion_stats,
        },
        "collection": aggregate_stats,
        "language_source_breakdown": {
            "ms_tourism_unique": ms_tourism_unique,
            "ms_wiki_unique": ms_wiki_unique,
            "ms_total_unique": ms_total_unique,
            "zh_tourism_unique": zh_tourism_unique,
            "zh_wiki_unique": zh_wiki_unique,
            "zh_total_unique": zh_total_unique,
        },
        "wiki_ms_supplement": wiki_ms_stats,
        "wiki_zh_supplement": wiki_zh_stats,
        "sampling": split_summary,
        "outputs": {
            "train": summarize_text_file(out_path),
            "validation": summarize_text_file(val_out_path),
        },
    }
    summary_out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote train corpus: {out_path}")
    print(f"Wrote validation corpus: {val_out_path}")
    print(f"Wrote summary: {summary_out_path}")
    print("Final train distribution:", split_summary["train_language_distribution"])
    print("Final val distribution:", split_summary["val_language_distribution"])
    print("Repeat counts:", split_summary["repeat_sampling_count_by_language"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
