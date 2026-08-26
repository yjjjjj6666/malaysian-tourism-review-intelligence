# Data and Model Access

## Data provenance

The project warehouse contains 21,532 multilingual Malaysian tourism-related reviews. English is the majority language. The research process used public or operationally collected sources including Tripadvisor, Google Reviews, Google Play travel applications, Ctrip-derived Malaysia material, and public restaurant-review resources.

Public-source resources considered in the study include:

- Kaggle Malaysia Restaurant Review Datasets: 222,020 Google Review records and 139,764 parsed TripAdvisor records in the locally audited copies.
- ASAP (Bu et al., 2021): Chinese aspect-based sentiment data with train/dev/test sizes of 36,850/4,940/4,940, used as an auxiliary public reference rather than as a directly comparable tourism benchmark.
- Native Malay collection: 697 Google Play travel-app reviews collected for annotation and evaluation work.

The final topic benchmark contains 3,534 rows and the final complaint-gate benchmark contains 4,060 rows. Path B is a locked public-source held-out set of 789 rows. The final report gives the exact source composition, split rules, annotation stages, overlap audits, and limitations.

## Why full review text is not committed

The Git repository excludes:

- raw API responses and scraper outputs;
- private annotator worksheets and names;
- adjudication workbooks containing reviewer notes;
- the local SQLite database;
- third-party datasets whose redistribution terms require separate review;
- intermediate training, validation, and prediction dumps.

This boundary prevents accidental disclosure and avoids implying redistribution rights that the repository owner may not hold. The codebook, aggregate audit evidence, test specifications, and thesis description remain available for verification.

The repository includes a small `data/db/reviews.db` database only as a public software-test fixture. It contains schema, relative deployment metadata, and no raw review records. It is not the research database used to produce the thesis results.

The dashboard data files under `results/upgrade_*` are regenerated from hand-written synthetic English, Chinese, Malay, and code-mixed examples. They are software demonstration fixtures, not research observations and not inputs to the reported model metrics.

## Model distribution

The final application requires three large model packages:

1. `my_tourxlm_r_ml_path_ab_native_malay_v2_seed42`
2. `my_tourxlm_r_gate_path_ab_native_malay_v2_seed42`
3. `xlmr_sentiment_grouped_v1_seed42`

Each archive is distributed as a GitHub Release asset rather than a normal Git object. This keeps the repository clone small while preserving an exact, hash-verified deployment path. Run:

```powershell
python scripts/download_release_models.py --tag v2-models-2026-08
python scripts/validate_release_repository.py --require-models
```

Expected internal weight hashes and paths are recorded in `MODEL_MANIFEST.json`.

## Rebuilding instead of downloading

GPU training is intentionally not triggered by local setup. Colab/GPU scripts and bundle builders are retained under `scripts/` and `pipelines/`. Users who have the governed source data may rebuild the models with `requirements_colab_gpu.txt`, the locked split manifests, five seeds (`13`, `42`, `77`, `123`, `3407`), and validation-selected thresholds. Held-out sets must not be used for threshold tuning or training.

## Publication boundary

This repository is a thesis software snapshot, not a claim that every derived dataset is cleared as a standalone public benchmark. A journal or conference data release should receive a separate licensing, de-identification, dataset-card, and permanent split audit.
