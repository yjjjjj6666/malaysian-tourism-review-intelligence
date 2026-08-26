from __future__ import annotations

import json
import re
import sys
import zipfile
from html import unescape
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CTRIP_MALAYSIA_INTAKE_SUMMARY_JSON,
    CTRIP_MALAYSIA_PLACE_COUNTS_CSV,
    PROCESSED_CTRIP_MALAYSIA_TRAINING_POOL_CSV,
    PROCESSED_CTRIP_MALAYSIA_TRAINING_POOL_PARQUET,
    RAW_CTRIP_MALAYSIA_CLEAN_CSV,
    RAW_CTRIP_MALAYSIA_CLEAN_PARQUET,
    RAW_DATA_DIR,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import (
    assign_lang_group,
    detect_lang,
    normalize_text,
    rating_to_label,
    save_table,
    simplify_lang_group,
)


SPEC = PipelineSpec(
    name="13_import_ctrip_malaysia_subset",
    description="Import a Ctrip tourism review dataset, retain Malaysia-related rows, and export a supplemental Chinese-focused training pool.",
    notebook_sections=(
        "Supplemental multilingual data intake",
        "Offline Chinese tourism review support via filtered Ctrip Malaysia subset",
    ),
    inputs=(),
    outputs=(
        RAW_CTRIP_MALAYSIA_CLEAN_CSV,
        PROCESSED_CTRIP_MALAYSIA_TRAINING_POOL_CSV,
        CTRIP_MALAYSIA_INTAKE_SUMMARY_JSON,
        CTRIP_MALAYSIA_PLACE_COUNTS_CSV,
    ),
)


DEFAULT_TEMPLATE_PATH = RAW_DATA_DIR / "ctrip_malaysia_subset_intake_template.csv"

MALAYSIA_KEYWORDS = [
    "malaysia",
    "kuala lumpur",
    "penang",
    "langkawi",
    "melaka",
    "malacca",
    "johor bahru",
    "semporna",
    "kota kinabalu",
    "sabah",
    "sarawak",
    "ipoh",
    "genting",
    "cameron highlands",
    "george town",
    "georgetown",
    "putrajaya",
    "selangor",
    "perak",
    "melaka river",
]


CITY_KEYWORDS = {
    "Kuala Lumpur": ["kuala lumpur", "klcc", "bukit bintang", "petronas"],
    "Penang": ["penang", "georgetown", "george town"],
    "Langkawi": ["langkawi"],
    "Melaka": ["melaka", "malacca"],
    "Johor Bahru": ["johor bahru", "jb"],
    "Semporna": ["semporna"],
    "Kota Kinabalu": ["kota kinabalu"],
    "Ipoh": ["ipoh"],
    "Genting Highlands": ["genting", "genting highlands"],
    "Cameron Highlands": ["cameron highlands"],
}


COLUMN_ALIASES = {
    "place_name": ["sceneryName", "scenery_name", "place_name", "spot", "poi_name", "景点", "景点名", "目的地"],
    "text": ["content", "review", "comment", "text", "评论", "评论内容", "内容"],
    "rating": ["score", "rating", "stars", "评分", "分数"],
    "reply_text": ["reply", "response", "merchant_reply", "回复", "商家回复"],
}


def _resolve_template_input(template_path: Path) -> tuple[Path | None, list[str]]:
    if not template_path.exists():
        return None, MALAYSIA_KEYWORDS
    template = pd.read_csv(template_path)
    included = template[template.get("include", False).astype(str).str.lower().isin({"true", "1", "yes"})].copy()
    if included.empty:
        return None, MALAYSIA_KEYWORDS
    source_file = Path(str(included.iloc[0].get("source_file") or "").strip()) if str(included.iloc[0].get("source_file") or "").strip() else None
    custom_keywords: list[str] = []
    for value in included.get("malaysia_place_keyword", pd.Series(dtype=str)).dropna().astype(str):
        parts = [item.strip() for item in re.split(r"[|,/;]+", value) if item.strip()]
        custom_keywords.extend(parts)
    keywords = custom_keywords or MALAYSIA_KEYWORDS
    return source_file, keywords


def _read_text_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
            try:
                return pd.read_csv(path, encoding=encoding)
            except Exception:
                continue
        return pd.read_csv(path, engine="python", sep=None)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        try:
            return pd.read_json(path)
        except ValueError:
            records: list[dict[str, object]] = []
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))
            return pd.DataFrame(records)
    if suffix in {".tsv", ".txt"}:
        for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
            try:
                return pd.read_csv(path, encoding=encoding, sep=None, engine="python")
            except Exception:
                continue
        raise ValueError(f"Unsupported text encoding for {path}")
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _load_input_table(path: Path) -> tuple[pd.DataFrame, str]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            members = [name for name in zf.namelist() if not name.endswith("/") and Path(name).suffix.lower() in {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json"}]
            if not members:
                raise ValueError(f"No readable table file found inside {path}")
            members.sort()
            target = members[0]
            extracted = RAW_DATA_DIR / "_tmp_ctrip_extract" / Path(target).name
            extracted.parent.mkdir(parents=True, exist_ok=True)
            extracted.write_bytes(zf.read(target))
        return _read_text_table(extracted), target
    return _read_text_table(path), path.name


def _choose_column(df: pd.DataFrame, aliases: list[str]) -> str | None:
    lower_map = {str(column).strip().lower(): column for column in df.columns}
    for alias in aliases:
        hit = lower_map.get(alias.strip().lower())
        if hit is not None:
            return str(hit)
    return None


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    column_map: dict[str, str] = {}
    for target, aliases in COLUMN_ALIASES.items():
        source = _choose_column(df, aliases)
        if source is not None:
            column_map[source] = target
    output = df.rename(columns=column_map).copy()
    for required in ("place_name", "text", "rating", "reply_text"):
        if required not in output.columns:
            output[required] = ""
    return output


def _normalize_rating(value: object) -> float | None:
    numeric = pd.to_numeric(value, errors="coerce")
    if pd.isna(numeric):
        return None
    value = float(numeric)
    if 1 <= value <= 5:
        return value
    if 0 < value <= 10:
        return round(value / 2, 2)
    if 0 < value <= 100:
        return round(value / 20, 2)
    return None


def _match_keyword(text: str, keywords: list[str]) -> str:
    lowered = normalize_text(text).lower()
    for keyword in keywords:
        normalized_keyword = keyword.lower().strip()
        if not normalized_keyword:
            continue
        if re.search(r"[a-zA-Z]", normalized_keyword):
            pattern = rf"(?<![a-z]){re.escape(normalized_keyword)}(?![a-z])"
            if re.search(pattern, lowered):
                return keyword
        elif normalized_keyword in lowered:
            return keyword
    return ""


def _city_cluster(text: str) -> str:
    lowered = normalize_text(text).lower()
    for city, tokens in CITY_KEYWORDS.items():
        if any(token in lowered for token in tokens):
            return city
    return "Malaysia"


def _build_clean_subset(df: pd.DataFrame, source_name: str, keywords: list[str]) -> pd.DataFrame:
    standardized = _standardize_columns(df)
    standardized["place_name"] = standardized["place_name"].map(lambda value: normalize_text(unescape(str(value))))
    standardized["text"] = standardized["text"].map(lambda value: normalize_text(unescape(str(value))))
    standardized["reply_text"] = standardized["reply_text"].map(lambda value: normalize_text(unescape(str(value))))
    standardized["rating"] = standardized["rating"].map(_normalize_rating)
    standardized = standardized.dropna(subset=["text", "rating"])
    standardized = standardized[standardized["text"].str.len() >= 2].copy()
    standardized["match_keyword"] = standardized.apply(
        lambda row: _match_keyword(f"{row['place_name']} {row['text']}", keywords),
        axis=1,
    )
    standardized = standardized[standardized["match_keyword"] != ""].copy()
    standardized["source_review_id"] = [f"ctrip_row_{index+1}" for index in range(len(standardized))]
    standardized["source_file"] = source_name
    standardized["platform"] = "ctrip"
    standardized["country"] = "Malaysia"
    standardized["item_name"] = standardized["place_name"]
    standardized["location"] = standardized["place_name"]
    standardized["label"] = standardized["rating"].map(rating_to_label)
    standardized["city_cluster"] = standardized["place_name"].map(_city_cluster)
    detected = standardized["text"].map(lambda value: detect_lang(value, None))
    standardized["lang_raw"] = detected.map(lambda item: item[0])
    standardized["lang_prob"] = detected.map(lambda item: item[1])
    assigned = standardized.apply(lambda row: assign_lang_group(row["text"], row["lang_raw"]), axis=1)
    standardized["lang_group"] = assigned.map(lambda item: item[0])
    standardized["is_mixed"] = assigned.map(lambda item: item[1])
    standardized["lang_group_simple"] = standardized["lang_group"].map(simplify_lang_group)
    standardized["final_lang"] = standardized["lang_group_simple"]
    standardized["supplemental_role"] = "ctrip_offline_training_only"
    standardized["eligible_for_dashboard"] = 0
    standardized["eligible_for_experiment"] = 1
    standardized["has_timestamp_metadata"] = 0
    standardized = standardized.drop_duplicates(subset=["platform", "text", "item_name"]).reset_index(drop=True)
    return standardized


def _training_pool(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "source_review_id",
        "text",
        "rating",
        "label",
        "platform",
        "source_file",
        "item_name",
        "location",
        "country",
        "reply_text",
        "match_keyword",
        "city_cluster",
        "lang_raw",
        "lang_prob",
        "lang_group",
        "lang_group_simple",
        "final_lang",
        "supplemental_role",
        "eligible_for_dashboard",
        "eligible_for_experiment",
        "has_timestamp_metadata",
    ]
    return df[columns].copy()


def _summary_payload(raw_rows: int, included_df: pd.DataFrame, source_name: str, keywords: list[str]) -> dict[str, object]:
    lang_counts = included_df["final_lang"].value_counts(dropna=False).to_dict() if not included_df.empty else {}
    place_counts = included_df["item_name"].value_counts().head(20).to_dict() if not included_df.empty else {}
    return {
        "source_file": source_name,
        "input_rows": int(raw_rows),
        "included_rows": int(len(included_df)),
        "excluded_rows": int(raw_rows - len(included_df)),
        "unique_places": int(included_df["item_name"].nunique()) if not included_df.empty else 0,
        "keywords_used": keywords,
        "language_counts": lang_counts,
        "place_top_counts": place_counts,
        "dashboard_merge_recommended": False,
        "notes": "This Ctrip subset is exported as a supplemental training pool because the public schema does not guarantee stable timestamp metadata for dashboard time intelligence.",
    }


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument("--input-path", type=Path, help="Path to a Ctrip dataset file (.csv/.xlsx/.json/.txt/.zip).")
    parser.add_argument(
        "--template-path",
        type=Path,
        default=DEFAULT_TEMPLATE_PATH,
        help="Template CSV used to resolve source_file and Malaysia keyword hints when --input-path is omitted.",
    )
    parser.add_argument(
        "--output-clean-path",
        type=Path,
        default=RAW_CTRIP_MALAYSIA_CLEAN_CSV,
        help="Filtered clean subset output path.",
    )
    parser.add_argument(
        "--output-training-path",
        type=Path,
        default=PROCESSED_CTRIP_MALAYSIA_TRAINING_POOL_CSV,
        help="Supplemental training pool output path.",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=CTRIP_MALAYSIA_INTAKE_SUMMARY_JSON,
        help="JSON summary path.",
    )
    parser.add_argument(
        "--place-counts-path",
        type=Path,
        default=CTRIP_MALAYSIA_PLACE_COUNTS_CSV,
        help="Per-place count CSV path.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    template_input, template_keywords = _resolve_template_input(args.template_path)
    input_path = args.input_path or template_input
    if input_path is None:
        raise FileNotFoundError(
            "No Ctrip input file was provided. Pass --input-path or fill source_file in data/raw/ctrip_malaysia_subset_intake_template.csv."
        )
    if not input_path.exists():
        raise FileNotFoundError(f"Missing Ctrip input file: {input_path}")

    input_df, source_name = _load_input_table(input_path)
    clean_df = _build_clean_subset(input_df, source_name=source_name, keywords=template_keywords)
    training_pool = _training_pool(clean_df)

    save_table(clean_df, args.output_clean_path, RAW_CTRIP_MALAYSIA_CLEAN_PARQUET if args.output_clean_path == RAW_CTRIP_MALAYSIA_CLEAN_CSV else None)
    save_table(
        training_pool,
        args.output_training_path,
        PROCESSED_CTRIP_MALAYSIA_TRAINING_POOL_PARQUET if args.output_training_path == PROCESSED_CTRIP_MALAYSIA_TRAINING_POOL_CSV else None,
    )

    place_counts = clean_df["item_name"].value_counts().rename_axis("item_name").reset_index(name="row_count") if not clean_df.empty else pd.DataFrame(columns=["item_name", "row_count"])
    place_counts.to_csv(args.place_counts_path, index=False)

    summary = _summary_payload(len(input_df), clean_df, source_name, template_keywords)
    args.summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Input rows: {len(input_df)}")
    print(f"Included Malaysia rows: {len(clean_df)}")
    print(f"Unique places: {summary['unique_places']}")
    if not clean_df.empty:
        print(clean_df["final_lang"].value_counts(dropna=False).to_string())
    print(f"Clean subset CSV: {args.output_clean_path}")
    print(f"Training pool CSV: {args.output_training_path}")
    print(f"Summary JSON: {args.summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
