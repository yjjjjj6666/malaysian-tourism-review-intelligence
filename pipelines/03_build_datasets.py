from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DEFAULT_EXPERIMENT_END_DATE,
    DEFAULT_EXPERIMENT_PLATFORMS,
    DEFAULT_EXPERIMENT_START_DATE,
    PROCESSED_DATASET_MASTER_CSV,
    PROCESSED_DATASET_MASTER_PARQUET,
    PROCESSED_DASHBOARD_DATASET_CSV,
    PROCESSED_DASHBOARD_DATASET_PARQUET,
    PROCESSED_MASTER_FINAL_TRAINABLE_CSV,
    PROCESSED_MASTER_FINAL_TRAINABLE_PARQUET,
    PROCESSED_MASTER_LANG_CSV,
    PROCESSED_MASTER_LANG_PARQUET,
    PROCESSED_TEST_CSV,
    PROCESSED_TEST_PARQUET,
    PROCESSED_TRAIN_CSV,
    PROCESSED_TRAIN_PARQUET,
    PROCESSED_VAL_CSV,
    PROCESSED_VAL_PARQUET,
    ensure_phase1_dirs,
)
from pipelines.common import PipelineSpec, build_parser, print_spec
from pipelines.review_data import build_train_val_test, read_table, save_table
from time_intelligence import build_dashboard_dataset, build_experiment_dataset


SPEC = PipelineSpec(
    name="03_build_datasets",
    description="Build the thesis datasets and create train/validation/test splits.",
    notebook_sections=(
        "Cell 8: final dataset filtering and stratified train/val/test split",
    ),
    inputs=(
        PROCESSED_MASTER_LANG_CSV,
    ),
    outputs=(
        PROCESSED_DATASET_MASTER_CSV,
        PROCESSED_TRAIN_CSV,
        PROCESSED_VAL_CSV,
        PROCESSED_TEST_CSV,
        PROCESSED_DASHBOARD_DATASET_CSV,
    ),
)


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--input-path",
        type=Path,
        default=PROCESSED_MASTER_LANG_PARQUET if PROCESSED_MASTER_LANG_PARQUET.exists() else PROCESSED_MASTER_LANG_CSV,
        help="Path to master_lang csv/parquet.",
    )
    parser.add_argument(
        "--allowed-langs",
        default="en,zh,ms,mixed",
        help="Comma-separated final language groups to keep.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/val/test splitting.",
    )
    parser.add_argument(
        "--experiment-start-date",
        default=DEFAULT_EXPERIMENT_START_DATE,
        help="Inclusive experiment start date for thesis reproducibility.",
    )
    parser.add_argument(
        "--experiment-end-date",
        default=DEFAULT_EXPERIMENT_END_DATE,
        help="Exclusive experiment end date for thesis reproducibility.",
    )
    parser.add_argument(
        "--experiment-platforms",
        default=DEFAULT_EXPERIMENT_PLATFORMS,
        help="Comma-separated platforms kept in the reproducible thesis split. Use 'all' to include every platform.",
    )
    parser.add_argument(
        "--dashboard-history-mode",
        default="all",
        help="History mode for dashboard dataset: 30d, 90d, 180d, 1y, 5y, all, custom.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)

    if not args.input_path.exists():
        raise FileNotFoundError(f"Missing input file: {args.input_path}")

    master_lang = read_table(args.input_path)
    dashboard_dataset = build_dashboard_dataset(master_lang, history_mode=args.dashboard_history_mode)
    experiment_platforms = None
    if args.experiment_platforms.strip().lower() != "all":
        experiment_platforms = [item.strip() for item in args.experiment_platforms.split(",") if item.strip()]
    experiment_dataset = build_experiment_dataset(
        dashboard_dataset,
        start_date=args.experiment_start_date,
        end_date=args.experiment_end_date,
        sources=experiment_platforms,
    )
    dashboard_dataset = dashboard_dataset.copy()
    dashboard_dataset["date"] = pd.to_datetime(dashboard_dataset.get("date"), errors="coerce")
    in_window = (
        (dashboard_dataset["date"] >= pd.Timestamp(args.experiment_start_date))
        & (dashboard_dataset["date"] <= pd.Timestamp(args.experiment_end_date))
    )
    dashboard_dataset["dashboard_included"] = 1
    if experiment_platforms is None:
        dashboard_dataset["experiment_included"] = in_window.astype(int)
    else:
        dashboard_dataset["experiment_included"] = (
            in_window & dashboard_dataset["platform"].astype(str).isin(experiment_platforms)
        ).astype(int)
    dashboard_dataset["experiment_window_start"] = args.experiment_start_date
    dashboard_dataset["experiment_window_end"] = args.experiment_end_date
    allowed_langs = tuple(item.strip() for item in args.allowed_langs.split(",") if item.strip())
    dataset_master, train_df, val_df, test_df = build_train_val_test(
        master_lang_df=experiment_dataset,
        allowed_langs=allowed_langs,
        random_state=args.seed,
    )

    save_table(dataset_master, PROCESSED_DATASET_MASTER_CSV, PROCESSED_DATASET_MASTER_PARQUET)
    save_table(
        dataset_master,
        PROCESSED_MASTER_FINAL_TRAINABLE_CSV,
        PROCESSED_MASTER_FINAL_TRAINABLE_PARQUET,
    )
    save_table(dashboard_dataset, PROCESSED_DASHBOARD_DATASET_CSV, PROCESSED_DASHBOARD_DATASET_PARQUET)
    save_table(train_df, PROCESSED_TRAIN_CSV, PROCESSED_TRAIN_PARQUET)
    save_table(val_df, PROCESSED_VAL_CSV, PROCESSED_VAL_PARQUET)
    save_table(test_df, PROCESSED_TEST_CSV, PROCESSED_TEST_PARQUET)

    print(f"Dashboard dataset rows: {len(dashboard_dataset)}")
    print(f"Experiment dataset rows: {len(experiment_dataset)}")
    print(f"Dataset rows: {len(dataset_master)}")
    print(f"Train rows: {len(train_df)}")
    print(f"Val rows: {len(val_df)}")
    print(f"Test rows: {len(test_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
