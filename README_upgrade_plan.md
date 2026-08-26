# Phase 0 Freeze Plan

## Goal

Freeze the current runnable thesis demo before any structural upgrade work starts.

## Branch Purpose

All upgrade work should continue on `upgrade/time-intelligence-complaint-state`.

## Rollback Rule

Never delete or overwrite the legacy baseline until the upgraded version passes its acceptance checks.

## Phase 0 Baseline Assets

- Live demo entry: `app.py`
- Legacy code backup: `app_legacy_backup.py`
- Notebook backups: `notebooks/thesis_experiments_backup.ipynb` and `notebooks/thesis_experiments_backup.py`
- Dated archive: `phase0_freeze/2026-04-05_baseline/results/`
- Dated archive: `phase0_freeze/2026-04-05_baseline/xlmr_main_v1/`
- Extra full snapshot: `phase0_freeze/current_demo/`

## Working Rules

1. Treat `app.py` as the current demo until a replacement has been validated.
2. Keep `results/` and `xlmr_main_v1/` untouched unless a new output path is created first.
3. Prefer new files, new folders, or modular scripts for upgrade work instead of rewriting the baseline in place.
4. Use the backup notebook as the rollback reference for Colab and experiment logic.

## Immediate Next Step

After Phase 0 is committed, move into the Phase 1 refactor: reusable project structure, pipeline scripts, and centralized configuration.

## Current Upgrade Flow

1. `python pipelines/01_ingest_reviews.py`
2. `python pipelines/02_clean_langid.py`
3. `python pipelines/03_build_datasets.py`
4. `python pipelines/04_train_baselines.py`
5. `python pipelines/05_finetune_transformers.py`
6. `python pipelines/06_theme_mining.py`
7. `python pipelines/07_complaint_state.py`
8. `python pipelines/08_time_intelligence.py`
9. `python pipelines/09_export_app_assets.py`
10. `python pipelines/10_generate_defense_assets.py`
11. `python pipelines/11_operational_refresh.py --dry-run`
12. `python pipelines/12_prepare_multilingual_sources.py`
13. Optional: `python pipelines/13_import_ctrip_malaysia_subset.py --input-path <ctrip_file>`
14. `python pipelines/14_audit_kaggle_sources.py`
15. Optional: `python pipelines/15_build_language_balanced_train.py`
16. Optional: `python pipelines/16_compare_language_balanced_baselines.py`
17. Optional: `python pipelines/17_probe_google_play_travel_apps.py`
18. `streamlit run app_upgrade.py`

## Phase 5 Transformer Note

- `pipelines/05_finetune_transformers.py` defaults to a safe local mode:
  - smoke-validates the existing `xlmr_main_v1` checkpoint on CPU
  - rebuilds thesis comparison tables from the validated legacy transformer summaries
  - avoids full CPU reruns that are too slow for day-to-day branch work
- If you later want a real local XLM-R validation/test rerun, use:
  - `python pipelines/05_finetune_transformers.py --run-local-xlmr-eval`
- If you also want probability columns on the full dashboard dataset, use:
  - `python pipelines/05_finetune_transformers.py --run-local-xlmr-eval --predict-dashboard`

## Colab / GPU Flow

- Install the GPU stack in Colab with:
  - `pip install -r requirements_colab_gpu.txt`
- For the current multilingual state, prefer the language-balanced training split:
  - `python pipelines/15_build_language_balanced_train.py`
- If Colab says `can't open file '/content/drive/MyDrive/.../pipelines/05_finetune_transformers.py'`, it means the Drive path is wrong, not that the pipeline is broken.
- First mount Drive, then auto-locate the repo root:
  - `from google.colab import drive`
  - `drive.mount('/content/drive')`
  - `!python /content/drive/MyDrive/<your-actual-project-folder>/pipelines/00_colab_bootstrap.py`
- After it prints `Detected repo root`, run the `%cd ...` line it gives you before running any pipeline command.
- Real XLM-R training:
  - `python pipelines/05_finetune_transformers.py --use-language-balanced-train --train-xlmr --predict-dashboard`
- Real mBERT training:
  - `python pipelines/05_finetune_transformers.py --use-language-balanced-train --train-mbert`
- Train both transformers in one run:
  - `python pipelines/05_finetune_transformers.py --use-language-balanced-train --train-xlmr --train-mbert --predict-dashboard`
- Optional BERTopic rebuild after transformer training:
  - `python pipelines/06_theme_mining.py --use-bertopic`
- Recommended Colab continuation after training / BERTopic:
  - `python pipelines/07_complaint_state.py`
  - `python pipelines/08_time_intelligence.py`
  - `python pipelines/09_export_app_assets.py`
  - `python pipelines/10_generate_defense_assets.py`

## GPU Notes

- `05` now has dual-mode behavior:
  - local default: safe bootstrap + smoke validation
  - Colab/GPU mode: real transformer fine-tuning with saved checkpoints and prediction exports
  - new GPU recommendation: `--use-language-balanced-train` so retraining does not rely only on the original English-heavy train split
- `06` now has dual-mode behavior:
  - local default: legacy-seeded deterministic theme rebuild
  - Colab/GPU mode: BERTopic rebuild with sentence-transformer embeddings and rule fallback for unmapped topics
- DataForSEO credentials should be provided as environment variables in Colab, not written into code:
  - `import os`
  - `os.environ["DATAFORSEO_LOGIN"] = "your_login_here"`
  - `os.environ["DATAFORSEO_PASSWORD"] = "your_password_here"`

## Current Upgrade Outputs

- Raw review storage: `data/raw/master_all_raw.csv`
- Baseline prediction exports: `results/svm_test_predictions.csv`, `results/nb_test_predictions.csv`
- Transformer comparison assets: `results/final_model_summary.csv`, `results/model_comparison_by_language.csv`
- Theme mining assets: `results/negative_reviews_with_broad_themes_fixed.csv`, `results/final_case_examples.csv`
- Dashboard dataset: `data/processed/dashboard_dataset.csv`
- Complaint-state predictions: `data/processed/complaint_state_predictions.csv`
- Complaint-state refresh behavior:
  - `pipelines/07_complaint_state.py` now reuses cached predictions when `input_signature` is unchanged
  - only new or changed reviews need fresh complaint-state inference
- SQLite review store: `data/db/reviews.db`
- PostgreSQL-ready database abstraction:
  - set `DATABASE_URL` to switch the same export pipeline onto PostgreSQL
  - keep `DB_PATH` empty or unchanged to stay on the default SQLite path
- Upgraded app asset: `results/upgrade_app_reviews_enriched.csv`
- Theme watchlists: `results/upgrade_theme_recent_summary.csv`
- Governance summary: `results/upgrade_governance_theme_summary.csv`
- Export manifest: `results/upgrade_export_manifest.json`
- Operational refresh automation:
  - scheduler-ready runner: `pipelines/11_operational_refresh.py`
  - Windows wrapper: `ops/run_operational_refresh.ps1`
  - refresh logs: `results/automation/refresh_runs.jsonl`
  - latest refresh summary: `results/automation/latest_refresh_summary.json`
- Database sync behavior:
  - `pipelines/09_export_app_assets.py` now upserts only new or changed rows into SQLite instead of wiping the tables first
  - per-table changed-row counts are recorded in `results/upgrade_export_manifest.json` and `refresh_metadata`
- Defense packaging assets:
  - `results/complaint_state_eval_summary.csv`
  - `results/complaint_state_confusion_matrix.csv`
  - `results/eval/complaint_state_eval_sample.csv`
  - `results/eval/complaint_state_eval_manual_review_template.csv`
  - `results/figures/system_architecture.png`
  - `results/figures/complaint_state_confusion_matrix.png`
  - `results/figures/theme_shift_early_vs_recent.png`
  - `results/figures/code_mixed_model_comparison.png`
  - `results/neutral_error_analysis_summary.csv`
  - `results/neutral_error_by_language.csv`
  - `results/neutral_error_analysis.md`
  - `results/figures/neutral_class_performance.png`
  - `results/screenshots/`
  - `results/final_page_manifest.json`
  - `results/defense_demo_script.md`
  - `results/limitations_future_work.md`
- Multilingual source-planning assets:
  - `results/language_balance_audit.csv`
  - `results/platform_language_balance.csv`
  - `results/multilingual_source_inventory.csv`
  - `results/multilingual_source_strategy.md`
  - `results/data_source_expansion_report_en.md`
  - `data/raw/google_reviews_dataforseo_watchlist_multilingual_priority.csv`
  - `data/raw/tripadvisor_dataforseo_watchlist_multilingual_priority.csv`
- Ctrip supplemental intake assets:
  - `pipelines/13_import_ctrip_malaysia_subset.py`
  - `data/raw/ctrip_malaysia_subset_intake_template.csv`
  - `CTRIP_MALAYSIA_INTAKE_GUIDE.md`
  - `results/ctrip_malaysia_intake_summary.json`
  - `results/ctrip_malaysia_place_counts.csv`
- Kaggle historical-source audit assets:
  - `pipelines/14_audit_kaggle_sources.py`
  - `results/kaggle_source_schema_audit.csv`
  - `results/kaggle_source_overlap_audit.csv`
  - `results/kaggle_source_audit_summary.json`
  - `results/kaggle_source_audit_report.md`
  - `data/processed/kaggle_google_review_training_pool.csv`
- Language-balanced training assets:
  - `pipelines/15_build_language_balanced_train.py`
  - `data/processed/train_language_balanced.csv`
  - `results/language_balanced_train_audit.csv`
  - `results/language_balanced_train_manifest.json`
- Balanced-baseline comparison assets:
  - `pipelines/16_compare_language_balanced_baselines.py`
  - `results/language_balanced_baseline_comparison.csv`
  - `results/language_balanced_baseline_by_language.csv`
  - `results/language_balanced_baseline_report.md`
- Google Play multilingual source-probe assets:
  - `pipelines/17_probe_google_play_travel_apps.py`
  - `data/raw/google_play_travel_app_targets.csv`
  - `results/google_play_travel_app_probe.csv`
  - `results/google_play_travel_app_probe_ranked.csv`
  - `results/chinese_malay_source_catalog.md`

## Final Scope Notes

- `app_upgrade.py` now hides non-actionable theme buckets such as `Outlier / Mixed`, `Unassigned`, blank values, and `nan` from user-facing priority views by default.
- The upgraded system now has production-leaning database support:
  - default backend: SQLite
  - optional backend: PostgreSQL via `DATABASE_URL`
- The upgraded system now has scheduler-ready refresh support:
  - safe default plan: `02,03,07,08,09`
  - `10_generate_defense_assets.py` remains available for manual packaging before supervisor review or defense
  - dry run supported for preflight checks
- Place Intelligence is intentionally limited to place-based sources with reliable place metadata:
  - `tripadvisor`
  - `google_reviews`
- The upgraded dashboard now supports a full global time window:
  - preset mode: `30d`, `90d`, `1y`, `5y`, `all`
  - custom mode: start date + end date
- The active time scope is displayed on upgraded pages so exported screenshots remain interpretable.
- `Review Intelligence Lab` now uses clause-level weighted sentiment aggregation so long and code-mixed reviews are not judged only at whole-review level.
- The clause-level layer is intended for Chinese + English + Malay mixed input, which is the main multilingual demo target for this project.
- The multilingual support strategy is now explicitly English-majority:
  - keep English as the backbone
  - use DataForSEO live place reviews plus selected Google Play travel apps to strengthen Malay, Chinese, and mixed reviews
  - current verified Google Play expansion targets include Agoda, Trip.com, Ctrip, AirAsia MOVE, Klook, Traveloka, tiket.com, and Skyscanner
- Theme routing in `Review Intelligence Lab` now uses:
  - rule-based candidate recall
  - lightweight semantic reranking against historical theme examples
- Complaint-state evaluation currently supports two modes:
  - active final mode: manually reviewed sample at `results/eval/complaint_state_eval_sample_reviewed.csv`
  - fallback mode: reproducible seed benchmark generated automatically into `results/eval/complaint_state_eval_sample.csv`
- `results/eval/complaint_state_eval_manual_review_template.csv` and `results/eval/complaint_state_eval_review_guide.md` remain the reusable review workflow for future refreshes.
- Neutral-class error analysis is now exported so thesis discussion can explain why tri-class sentiment alone is not sufficient for governance-oriented review intelligence.

## DataForSEO Notes

- The repository now includes a secure `dataforseo_client.py`.
- Credentials must be provided through `DATAFORSEO_LOGIN` and `DATAFORSEO_PASSWORD`.
- `pipelines/01_ingest_reviews.py` now supports real Google Reviews fetching:
  - auto-generates a candidate watchlist template at `data/raw/google_reviews_dataforseo_watchlist_template.csv`
  - posts Google Reviews tasks to DataForSEO
  - optionally waits for ready tasks, downloads the results, and saves them to `data/raw/google_reviews_dataforseo_raw.csv`
- `pipelines/01_ingest_reviews.py` now also supports live Tripadvisor search -> reviews fetching:
  - uses `data/raw/tripadvisor_dataforseo_watchlist_multilingual_priority.csv`
  - resolves search results to Tripadvisor `url_path`
  - posts reviews tasks and saves them to `data/raw/tripadvisor_reviews_dataforseo_raw.csv`
- Recommended pilot run for a single place:
  - `python pipelines/01_ingest_reviews.py --fetch-dataforseo --dataforseo-keyword "Chambers Grill" --dataforseo-location "Kuala Lumpur, Malaysia" --dataforseo-language "English" --dataforseo-depth 20 --dataforseo-sort-by newest --dataforseo-wait`
- If a task was already posted and is still processing, resume it without paying twice:
  - `python pipelines/01_ingest_reviews.py --fetch-dataforseo --dataforseo-existing-task-id "<task_id>" --dataforseo-wait`
- Recommended pilot run from the watchlist template:
  - `python pipelines/01_ingest_reviews.py --fetch-dataforseo --dataforseo-watchlist-path data/raw/google_reviews_dataforseo_watchlist_template.csv --dataforseo-wait --dataforseo-max-watchlist-rows 3`
- Recommended Tripadvisor live run from the multilingual watchlist:
  - `python pipelines/01_ingest_reviews.py --fetch-dataforseo-tripadvisor --dataforseo-tripadvisor-watchlist-path data/raw/tripadvisor_dataforseo_watchlist_multilingual_priority.csv --dataforseo-tripadvisor-max-watchlist-rows 5 --dataforseo-tripadvisor-depth 10 --dataforseo-tripadvisor-sort-by most_recent --dataforseo-wait`
- Recommended Ctrip Malaysia supplemental intake:
  - `python pipelines/13_import_ctrip_malaysia_subset.py --input-path <path_to_ctrip_csv_or_zip>`
- Ctrip intake boundary:
  - pipeline `13` exports a filtered Malaysia subset and a supplemental training pool
  - it does **not** merge the Ctrip rows into the live dashboard warehouse by default
  - this guardrail exists because public Ctrip schemas do not reliably guarantee timestamp metadata compatible with the dashboard time-intelligence layer
- Recommended Kaggle historical-source audit:
  - `python pipelines/14_audit_kaggle_sources.py`
- Kaggle audit boundary:
  - `TripAdvisor_data_cleaned.csv` is treated as a historical-backbone reference and should not be re-merged once overlap has been confirmed
  - `GoogleReview_data_cleaned.csv` is exported as a supplemental training pool because it does not provide timestamp metadata for the dashboard time layer
  - `restaurants_ori.csv` is treated only as place metadata
- Recommended language-balanced train build:
  - `python pipelines/15_build_language_balanced_train.py`
- Language-balanced train boundary:
  - this mode changes only the **training** split
  - validation and test remain unchanged
  - it is designed to supplement underrepresented languages without changing the live dashboard warehouse
  - the current Kaggle Google pool helps `mixed` most, and only slightly improves `ms` and `zh`
- After a successful live fetch, rerun:
  - `python pipelines/02_clean_langid.py`
  - `python pipelines/03_build_datasets.py`
  - `python pipelines/04_train_baselines.py`
  - `python pipelines/05_finetune_transformers.py`
  - `python pipelines/06_theme_mining.py`
  - `python pipelines/07_complaint_state.py`
  - `python pipelines/08_time_intelligence.py`
  - `python pipelines/09_export_app_assets.py`
- Thesis reproducibility guardrail:
  - `03_build_datasets.py` now keeps `tripadvisor,google_play` as the default experiment split platforms
  - new live `google_reviews` rows still flow into the dashboard dataset and database by default
