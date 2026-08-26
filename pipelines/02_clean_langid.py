from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    PROCESSED_MASTER_LANGTAGGED_CSV,
    PROCESSED_MASTER_LANGTAGGED_PARQUET,
    PROCESSED_MASTER_LANG_CSV,
    PROCESSED_MASTER_LANG_PARQUET,
    RAW_MASTER_ALL_CSV,
    RAW_MASTER_ALL_PARQUET,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import read_table, save_table, tag_languages


SPEC = PipelineSpec(
    name="02_clean_langid",
    description="Clean reviews, normalize text, and assign language groups.",
    notebook_sections=(
        "Cell 7: fastText language detection and language-group assignment",
    ),
    inputs=(
        RAW_MASTER_ALL_CSV,
    ),
    outputs=(
        PROCESSED_MASTER_LANG_CSV,
        PROCESSED_MASTER_LANG_PARQUET,
    ),
)


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--input-path",
        type=Path,
        default=RAW_MASTER_ALL_PARQUET if RAW_MASTER_ALL_PARQUET.exists() else RAW_MASTER_ALL_CSV,
        help="Path to master_all_raw csv/parquet.",
    )
    parser.add_argument(
        "--fasttext-model-path",
        type=Path,
        help="Optional lid.176.bin path. If omitted, the script uses existing annotations or heuristics.",
    )
    parser.add_argument(
        "--retag",
        action="store_true",
        help="Force fresh language tagging instead of reusing existing annotations.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    if not args.input_path.exists():
        raise FileNotFoundError(f"Missing input file: {args.input_path}")

    master_all_raw = read_table(args.input_path)
    master_lang = tag_languages(
        master_all_raw,
        fasttext_model_path=args.fasttext_model_path,
        prefer_existing=not args.retag,
    )

    save_table(master_lang, PROCESSED_MASTER_LANG_CSV, PROCESSED_MASTER_LANG_PARQUET)
    save_table(master_lang, PROCESSED_MASTER_LANGTAGGED_CSV, PROCESSED_MASTER_LANGTAGGED_PARQUET)

    print(f"Saved master_lang rows: {len(master_lang)}")
    print(master_lang["lang_group_simple"].value_counts(dropna=False).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
