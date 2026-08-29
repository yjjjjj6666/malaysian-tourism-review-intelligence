# MY-TourXLM-R: Malaysian Tourism Review Intelligence

This repository is the reproducible software snapshot for a Master of Artificial Intelligence research project on multilingual Malaysian tourism reviews. It combines sentiment analysis, a binary complaint gate, seven-label multi-label complaint-topic classification, review aggregation, governance-oriented recommendations, and a Streamlit prototype.

The operational entry point is `app_upgrade.py`. The deployed pipeline uses the complete v2 gate and v2 topic checkpoints. The older `app.py` implementation is retained under `legacy/` for development-history reference only.

## Research scope and claim boundary

The final controlled five-seed comparison reports:

| Model | Controlled test macro-F1 |
|---|---:|
| XLM-R-ML | 0.6924 |
| MY-TourXLM-R-ML v2 | 0.7122 |
| Difference | +0.0198 |

The row-aligned sample-level paired bootstrap 95% confidence interval is `[0.0074, 0.0322]`, conditional on the five trained seeds, and all five seed-level directions favour MY-TourXLM-R-ML. Post-hoc exposure checks retain positive differences of `+0.0167` on 413 unmatched test rows and `+0.0153` after thresholds are reselected on unmatched validation rows.

This is a controlled, exposure-qualified result, not a universal external-superiority claim. On the zero-match Path B and native Malay held-out comparisons, the point estimates favour XLM-R-ML and both confidence intervals cross zero. External transfer is therefore reported as uneven.

Annotation reliability is also reported by stage rather than summarized with one optimistic number. The blind pilot reached MASI alpha `0.7553`; raw scale-up agreement was `0.2397` for Path A, `0.5965` for Path B, and `0.2808` for the native Malay collection. Final gold labels rely on documented validation, additional review, majority resolution, and adjudication.

## System architecture

```text
Multilingual review
       |
       v
v2 complaint gate ----> no complaint
       |
       v
v2 seven-label topic classifier
       |
       +--> food
       +--> service
       +--> facility_condition
       +--> cleanliness
       +--> value
       +--> location_access
       +--> other
       |
       v
Sentiment, evidence, trend and governance layers
       |
       v
Streamlit dashboard and exportable evidence
```

Topic labels are produced from checkpoint probabilities and validation-selected thresholds. Lexical cues are shown only as human-review evidence and do not override model predictions.

## Repository layout

| Path | Purpose |
|---|---|
| `app_upgrade.py` | Final Streamlit application |
| `complaint_state.py`, `review_lab_analysis.py` | Review-level inference helpers |
| `governance_engine.py`, `time_intelligence.py` | Operational analytics and recommendations |
| `pipelines/` | Deterministic data, training, export, and refresh pipelines |
| `scripts/` | Experiment, adjudication, evaluation, reporting, and audit scripts |
| `analysis/` | IAA and domain-shift analysis code and summaries |
| `software_testing/` | Automated tests and frozen final evidence |
| `results/` | Lightweight runtime assets required by the dashboard |
| `docs/thesis/` | Complete P2 report submitted for supervisor review |
| `docs/defense/` | Synchronized defense deck, script, and Q&A bank |
| `MODEL_MANIFEST.json` | Release asset names, required paths, and SHA-256 hashes |

Current defense materials are
`YANG_JIONG_P2_FINAL_DEFENSE_PRESENTATION_2026-08-29.pptx`,
`YANG_JIONG_P2_FINAL_10_TO_15_MIN_SCRIPT_AND_DEMO_2026-08-29.docx`, and
`YANG_JIONG_P2_FINAL_DEFENSE_QA_BANK_2026-08-09.docx`.

## Quick start

The verified local environment uses Python 3.13. Create an isolated environment and install the pinned CPU stack:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-lock-cpu.txt
```

Download and verify the three model archives from the `v2-models-2026-08` GitHub Release:

```powershell
python scripts/download_release_models.py --tag v2-models-2026-08
python scripts/validate_release_repository.py --require-models
```

The public release assets do not require a token. For a private fork, set `GH_TOKEN` or `GITHUB_TOKEN` to a token with read access. The downloader infers `owner/repository` from the `origin` remote; `--repo OWNER/REPOSITORY` can be supplied explicitly.

Start the final dashboard:

```powershell
streamlit run app_upgrade.py
```

On the original Windows deployment layout, `RUN_DEMO_FROM_D_DRIVE.cmd` starts the same local application with offline transformer caches under the repository directory.

## Verification

Model-free repository checks:

```powershell
python -m compileall app_upgrade.py complaint_state.py config.py dataforseo_client.py emotion_layer.py governance_engine.py review_lab_analysis.py review_store.py supervised_model_support.py time_intelligence.py pipelines scripts software_testing
python scripts/validate_release_repository.py
```

Full local verification after model download:

```powershell
python scripts/validate_release_repository.py --require-models
python software_testing/run_v2_final_integration_tests.py
python software_testing/run_v2_demo_stress_tests.py
python software_testing/run_v2_final_synchronization_tests.py
```

The committed `data/db/reviews.db` is a metadata-only public test fixture. It contains the application schema, relative model paths, frozen evidence values, and zero raw review rows. The original private research database is not distributed. The bundled dashboard Parquet/CSV files contain 88 explicitly synthetic multilingual examples generated by `scripts/build_release_demo_assets.py`; they reproduce the UI workflow without redistributing platform reviews. Local human-feedback writes remain available.

The frozen final evidence records:

- 44/44 integration checks passed.
- 12/12 stress checks passed.
- 35/35 browser end-to-end checks passed.
- 26/26 custom-input checks passed.
- 44/44 model/report/application synchronization checks passed.

These counts measure software readiness and synchronization. They are not model accuracy estimates.

## Data and model availability

Raw scraped reviews, private annotator workbooks, API responses, local databases, intermediate checkpoints, and historical experiment folders are intentionally excluded. Their inclusion would create privacy, licensing, repository-size, and research-governance risks. Public-source provenance, benchmark composition, exclusion rules, and model distribution are documented in [DATA_AND_MODEL_ACCESS.md](DATA_AND_MODEL_ACCESS.md).

## Thesis artifacts

The complete report and synchronized defense materials are provided for academic review under `docs/`. The filename `FOR_SUPERVISOR_REVIEW` denotes review status and must not be interpreted as formal supervisor approval.

## Security

No credentials are required for offline demo use. DataForSEO and database credentials must be provided only through environment variables. See `env.example` and [SECURITY.md](SECURITY.md).

## Citation

Citation metadata is available in `CITATION.cff`. This snapshot is an academic submission artifact; no claim is made that the derived benchmark is a finalized public journal data release.
