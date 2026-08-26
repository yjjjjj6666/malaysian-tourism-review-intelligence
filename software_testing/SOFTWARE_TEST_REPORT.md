# Software Test Report

## Scope

This package applies software-engineering-style testing to the current thesis system.
It includes black-box testing, white-box testing, and integration/smoke testing.

## Summary

- Total tests: 40
- Passed: 40
- Failed: 0

## Category Breakdown

- `black_box`: 7/7 passed
- `white_box`: 6/6 passed
- `integration`: 4/4 passed
- `regression`: 6/6 passed
- `data_quality`: 6/6 passed
- `performance`: 4/4 passed
- `compatibility`: 4/4 passed
- `supervised_models`: 3/3 passed

## Detailed Results

### BB-01 - Positive review sentiment

- Category: `black_box`
- Objective: Check that a clearly positive English review is predicted as positive.
- Input Summary: Excellent service, very clean room, friendly staff, will come again.
- Expected Result: Sentiment should be pos.
- Status: **PASS**
- Duration: `8.299s`
- Details: sentiment=pos probs=(0.0006,0.0014,0.998) model=D:\下载软件\谷歌\malaysia_tourism_demo\models\mbert_main_v1

### BB-02 - Code-mixed complaint sentiment

- Category: `black_box`
- Objective: Check clause-level aggregation on long mixed Chinese-English-Malay complaint text.
- Input Summary: Positive opening clause + dirty bathroom + mahu tukar hotel.
- Expected Result: Sentiment should be neg after clause aggregation.
- Status: **PASS**
- Duration: `0.738s`
- Details: sentiment=neg clauses=5

### BB-03 - Complaint-state complaint case

- Category: `black_box`
- Objective: Check that a direct hygiene complaint is classified as complaint.
- Input Summary: The bathroom was dirty and I want to change hotel.
- Expected Result: Complaint state should be complaint.
- Status: **PASS**
- Duration: `0.037s`
- Details: state=complaint complaint_score=0.72

### BB-04 - Complaint-state unresolved case

- Category: `black_box`
- Objective: Check that refund/support/no-response text is classified as unresolved_or_escalated.
- Input Summary: Refund still pending, support gave no response, still waiting.
- Expected Result: Complaint state should be unresolved_or_escalated.
- Status: **PASS**
- Duration: `0.003s`
- Details: state=unresolved_or_escalated unresolved_score=0.81 escalation_score=0.39

### BB-05 - Theme routing cleanliness

- Category: `black_box`
- Objective: Check that a hygiene-focused complaint routes to the cleanliness broad theme.
- Input Summary: Dirty bathroom, kotor room, poor hygiene complaint.
- Expected Result: Top theme should be Cleanliness / Environment / Facility problems.
- Status: **PASS**
- Duration: `0.1s`
- Details: theme=Cleanliness / Environment / Facility problems hybrid_score=0.7057

### BB-06 - Empty review robustness

- Category: `black_box`
- Objective: Check that empty or whitespace-only input does not crash the clause sentiment layer.
- Input Summary: Whitespace-only review text.
- Expected Result: System should return a safe neutral fallback instead of raising an exception.
- Status: **PASS**
- Duration: `0.002s`
- Details: sentiment=neu source=fallback_empty_text

### BB-07 - Emoji and noisy complaint robustness

- Category: `black_box`
- Objective: Check that noisy emoji-heavy complaint text still returns a valid sentiment result.
- Input Summary: Emoji-heavy short complaint with refund wording.
- Expected Result: System should return a valid label and clause breakdown without crashing.
- Status: **PASS**
- Duration: `0.301s`
- Details: sentiment=neg clauses=1

### WB-01 - Clause splitter weighting

- Category: `white_box`
- Objective: Verify contrastive connectors raise the weight of the following clause.
- Input Summary: good room but dirty bathroom
- Expected Result: Second clause weight should be higher than the first.
- Status: **PASS**
- Duration: `0.0s`
- Details: clauses=[('The room is good', 1.0), ('the bathroom is dirty', 1.8)]

### WB-02 - Stable UID determinism

- Category: `white_box`
- Objective: Verify stable_review_uid returns the same hash for identical rows.
- Input Summary: Two identical review dictionaries
- Expected Result: UID hashes should match.
- Status: **PASS**
- Duration: `0.0s`
- Details: uid=9a2cc54a560a3765d62b6267f952b42018e00064

### WB-03 - Input signature sensitivity

- Category: `white_box`
- Objective: Verify complaint_input_signature changes when review text changes.
- Input Summary: Same review metadata but different text
- Expected Result: Input signatures should differ.
- Status: **PASS**
- Duration: `0.0s`
- Details: signature_1=f7352d659d93ff52f9e25ac8ee6a3051222eb874 signature_2=224f4303c8e63f31fa1f1b9ceb5baa6207744908

### WB-04 - Time window filtering

- Category: `white_box`
- Objective: Verify apply_time_window keeps only rows inside the chosen 90-day window.
- Input Summary: Sample dates across 2025-12 to 2026-04 with reference 2026-04-08
- Expected Result: Only rows in the recent 90-day range should remain.
- Status: **PASS**
- Duration: `0.024s`
- Details: remaining_dates=['2026-03-01', '2026-04-05']

### WB-05 - Non-actionable theme exclusion

- Category: `white_box`
- Objective: Verify compute_recent_theme_summary excludes Outlier / Mixed buckets.
- Input Summary: Sample rows containing actionable theme and Outlier / Mixed
- Expected Result: Summary should not contain Outlier / Mixed.
- Status: **PASS**
- Duration: `0.027s`
- Details: themes=['Cleanliness / Environment / Facility problems']

### WB-06 - SQLite upsert and deletion

- Category: `white_box`
- Objective: Verify upsert_dataframe updates rows and delete_missing_keys removes stale rows.
- Input Summary: Temporary SQLite table with two rows then one retained row
- Expected Result: Database should end with one updated row.
- Status: **PASS**
- Duration: `0.936s`
- Details: {'review_uid': 'uid-1', 'sentiment_label': 'neu', 'neg_prob': 0.2, 'neu_prob': 0.7, 'pos_prob': 0.1, 'prediction_source': 'updated', 'predicted_at': '2026-04-10 16:47:31'}

### IT-01 - Production database availability

- Category: `integration`
- Objective: Verify the configured production database exists and key tables contain data.
- Input Summary: Configured DB target
- Expected Result: Database should exist and core tables should be non-empty.
- Status: **PASS**
- Duration: `0.026s`
- Details: db_backend=sqlite db_target=D:\下载软件\谷歌\malaysia_tourism_demo\data\db\reviews.db core_tables_ok=['raw_reviews', 'processed_reviews', 'sentiment_predictions', 'theme_predictions', 'complaint_state_predictions']

### IT-02 - Dashboard source coverage

- Category: `integration`
- Objective: Verify the processed dashboard dataset contains the three active platform sources.
- Input Summary: dashboard_dataset.csv platform distribution
- Expected Result: tripadvisor, google_play, and google_reviews should all be present.
- Status: **PASS**
- Duration: `1.284s`
- Details: platform_counts={'google_play': 16327, 'tripadvisor': 4994, 'google_reviews': 211}

### IT-03 - Streamlit smoke test

- Category: `integration`
- Objective: Verify the upgraded app starts and responds with HTTP 200 in headless mode.
- Input Summary: app_upgrade.py via streamlit run
- Expected Result: Local smoke test should return HTTP 200.
- Status: **PASS**
- Duration: `6.183s`
- Details: streamlit_ok http://127.0.0.1:58312 startup_seconds=6.125

### IT-04 - End-to-end export and database consistency

- Category: `integration`
- Objective: Verify dashboard rows, enriched export rows, and database core table counts stay aligned in the frozen package.
- Input Summary: dashboard_dataset.csv + upgrade_app_reviews_enriched.csv + SQLite tables
- Expected Result: Core export and database row counts should stay aligned with the dashboard snapshot.
- Status: **PASS**
- Duration: `3.767s`
- Details: dashboard_rows=21532 table_counts={'raw_reviews': 21532, 'processed_reviews': 21532, 'sentiment_predictions': 21532, 'theme_predictions': 21532, 'complaint_state_predictions': 21532}

### RG-01 - Complaint-state evaluation threshold

- Category: `regression`
- Objective: Verify the manually reviewed complaint-state evaluation still stays above the target threshold.
- Input Summary: results/complaint_state_eval_summary.csv
- Expected Result: Accuracy and Macro-F1 should both be at least 0.90.
- Status: **PASS**
- Duration: `0.005s`
- Details: accuracy=0.9222 macro_f1=0.9211

### RG-02 - Actionable theme outputs stay clean

- Category: `regression`
- Objective: Verify exported user-facing theme tables do not reintroduce Outlier / Mixed or similar non-actionable buckets.
- Input Summary: upgrade_theme_recent_summary.csv + upgrade_governance_theme_summary.csv
- Expected Result: No non-actionable theme bucket should appear.
- Status: **PASS**
- Duration: `0.037s`
- Details: checked={'upgrade_theme_recent_summary.csv': 8, 'upgrade_governance_theme_summary.csv': 8}

### RG-03 - Page manifest coverage

- Category: `regression`
- Objective: Verify the final page manifest still declares the four upgraded pages and custom date support.
- Input Summary: results/final_page_manifest.json
- Expected Result: Manifest should list four pages and support custom dates.
- Status: **PASS**
- Duration: `0.028s`
- Details: pages=['Home / Research Overview', 'Place Intelligence', 'Review Intelligence Lab', 'Governance & Action Center']

### RG-04 - Place-based platform support

- Category: `regression`
- Objective: Verify place-based scope still includes both Tripadvisor and Google Reviews after prior bug fixes.
- Input Summary: dashboard_dataset.csv filtered to place-based sources
- Expected Result: tripadvisor and google_reviews should both remain available.
- Status: **PASS**
- Duration: `1.107s`
- Details: place_platform_counts={'tripadvisor': 4994, 'google_reviews': 211}

### RG-05 - Chinese/Malay source assets exist

- Category: `regression`
- Objective: Verify the new source-expansion catalog and Google Play target list were generated after the multilingual source upgrade.
- Input Summary: results/chinese_malay_source_catalog.md + data/raw/google_play_travel_app_targets.csv
- Expected Result: Both source-expansion artifacts should exist and be non-empty.
- Status: **PASS**
- Duration: `0.105s`
- Details: source_catalog_ok targets=15

### RG-06 - Theme-routing review pack exists

- Category: `regression`
- Objective: Verify the formal theme-routing evaluation sample and manual review template are present for supervisor review.
- Input Summary: results/eval/theme_routing_eval_sample.csv + guide + manual review template
- Expected Result: Evaluation pack should exist, be non-empty, and cover multiple themes.
- Status: **PASS**
- Duration: `0.098s`
- Details: sample_rows=48 unique_themes=8

### DQ-01 - Dashboard row consistency

- Category: `data_quality`
- Objective: Verify dashboard dataset and enriched export row counts remain aligned.
- Input Summary: dashboard_dataset.csv + upgrade_app_reviews_enriched.csv
- Expected Result: Both row counts should match.
- Status: **PASS**
- Duration: `2.88s`
- Details: rows=21532

### DQ-02 - Required column presence

- Category: `data_quality`
- Objective: Verify key analytical columns exist in the dashboard dataset.
- Input Summary: platform, date, text, rating, final_lang, label
- Expected Result: All required columns should exist.
- Status: **PASS**
- Duration: `1.673s`
- Details: required_columns_present=['date', 'final_lang', 'label', 'platform', 'rating', 'text']

### DQ-03 - Date parse integrity

- Category: `data_quality`
- Objective: Verify dashboard date parsing success rate remains effectively complete.
- Input Summary: dashboard_dataset.csv date column
- Expected Result: Date parse rate should be at least 0.99.
- Status: **PASS**
- Duration: `1.549s`
- Details: date_parse_rate=1.0

### DQ-04 - Language coverage

- Category: `data_quality`
- Objective: Verify multilingual coverage still includes English, Malay, Chinese, and mixed-language rows.
- Input Summary: dashboard_dataset.csv final_lang
- Expected Result: en, ms, zh, and mixed should all be present.
- Status: **PASS**
- Duration: `1.017s`
- Details: language_counts={'en': 16769, 'zh': 2430, 'ms': 1305, 'mixed': 936, 'unk': 92}

### DQ-05 - Platform coverage

- Category: `data_quality`
- Objective: Verify the active sources still include the three expected platforms.
- Input Summary: dashboard_dataset.csv platform
- Expected Result: google_play, tripadvisor, and google_reviews should all be present.
- Status: **PASS**
- Duration: `0.939s`
- Details: platform_counts={'google_play': 16327, 'tripadvisor': 4994, 'google_reviews': 211}

### DQ-06 - Google Play source diversity

- Category: `data_quality`
- Objective: Verify the expanded Google Play travel-app source set is no longer limited to Agoda only.
- Input Summary: dashboard_dataset.csv google_play item_name distribution
- Expected Result: At least three distinct Google Play app ids should be present, including one non-Agoda travel app.
- Status: **PASS**
- Duration: `1.493s`
- Details: google_play_item_counts={'com.agoda.mobile.consumer': 9783, 'com.airasia.mobile': 1944, 'ctrip.english': 1924, 'in.redbus.android': 1130, 'com.traveloka.android': 410, 'com.atnetwork.airpazdev': 240, 'com.klook': 237, 'easiphone.easibookbustickets': 227, 'ctrip.android.view': 143, 'aero.sita.lab.resmobileweb.android.mh': 121, 'net.skyscanner.android.main': 118, 'com.tiket.gits': 22, 'mpay.apps.kits.superapp': 16, 'com.goquo.ig.app': 12}

### PF-01 - Warm clause sentiment latency

- Category: `performance`
- Objective: Measure the latency of one warm clause-level sentiment inference.
- Input Summary: One code-mixed review after model load
- Expected Result: Warm inference should finish within 10 seconds.
- Status: **PASS**
- Duration: `1.023s`
- Details: latency_seconds=0.504 sentiment=neg

### PF-02 - Theme router build latency

- Category: `performance`
- Objective: Measure the latency of building the lightweight semantic theme router.
- Input Summary: Historical negative theme examples
- Expected Result: Theme router build should finish within 30 seconds.
- Status: **PASS**
- Duration: `3.92s`
- Details: latency_seconds=3.909

### PF-03 - Production database read latency

- Category: `performance`
- Objective: Measure the latency of loading a key production table from the active database backend.
- Input Summary: raw_reviews from configured DB target
- Expected Result: Table read should finish within 5 seconds.
- Status: **PASS**
- Duration: `0.123s`
- Details: backend=sqlite latency_seconds=0.118 rows=5000

### PF-04 - Streamlit startup latency

- Category: `performance`
- Objective: Measure time-to-HTTP-200 for the upgraded app in headless mode.
- Input Summary: app_upgrade.py via streamlit run
- Expected Result: Startup should succeed within 60 seconds.
- Status: **PASS**
- Duration: `3.512s`
- Details: startup_seconds=3.491

### CP-01 - Core Python compile check

- Category: `compatibility`
- Objective: Verify the main upgraded Python files compile successfully.
- Input Summary: app_upgrade.py + key logic modules + pipeline 09/10
- Expected Result: All selected files should compile without syntax errors.
- Status: **PASS**
- Duration: `0.418s`
- Details: compiled_files=9

### CP-02 - Environment template presence

- Category: `compatibility`
- Objective: Verify env.example exists and includes DataForSEO and database placeholder keys.
- Input Summary: env.example
- Expected Result: Template should contain DataForSEO and database placeholders.
- Status: **PASS**
- Duration: `0.032s`
- Details: env_example_keys_ok

### CP-03 - No hardcoded DataForSEO secret in repo files

- Category: `compatibility`
- Objective: Scan text files for obvious DataForSEO credential assignment patterns.
- Input Summary: project text files
- Expected Result: No hardcoded login/password literal should be found.
- Status: **PASS**
- Duration: `506.215s`
- Details: no_hardcoded_dataforseo_assignments_found

### CP-04 - Operational refresh runner presence

- Category: `compatibility`
- Objective: Verify the scheduler-ready refresh runner exists and compiles.
- Input Summary: pipelines/11_operational_refresh.py + ops/run_operational_refresh.ps1
- Expected Result: Runner should compile and wrapper script should exist.
- Status: **PASS**
- Duration: `0.02s`
- Details: operational_refresh_runner_ok

### SM-01 - Complaint-state supervised artifact quality

- Category: `supervised_models`
- Objective: Verify the reviewed complaint-state supervised model artifacts exist and remain above the agreed sanity threshold.
- Input Summary: models/complaint_state_supervised_linear_svc.joblib + results/complaint_state_supervised_metrics.json
- Expected Result: Artifacts should exist and complaint-state Macro-F1 should be at least 0.68.
- Status: **PASS**
- Duration: `1.109s`
- Details: accuracy=0.6944444444444444 macro_f1=0.6948498555579431

### SM-02 - Theme-routing supervised artifact quality

- Category: `supervised_models`
- Objective: Verify the reviewed supervised theme-routing model artifacts exist and remain above the agreed sanity threshold.
- Input Summary: models/theme_routing_supervised_linear_svc.joblib + results/theme_routing_supervised_metrics.json
- Expected Result: Artifacts should exist and theme-routing Macro-F1 should be at least 0.68.
- Status: **PASS**
- Duration: `0.405s`
- Details: accuracy=0.7005649717514124 macro_f1=0.6868800306753764

### SM-03 - Supervised inference sanity check

- Category: `supervised_models`
- Objective: Verify the supervised heads produce a plausible cleanliness complaint result on a mixed-language hygiene complaint.
- Input Summary: dirty bathroom + kotor room + mahu tukar hotel
- Expected Result: Theme should route to cleanliness and complaint-state should be complaint or unresolved_or_escalated.
- Status: **PASS**
- Duration: `0.533s`
- Details: complaint_state=unresolved_or_escalated theme=Cleanliness / Environment / Facility problems

## Notes

- Black-box tests focus on externally observable system behavior for review analysis scenarios.
- White-box tests focus on internal logic such as hashing, clause weighting, time filtering, and SQLite upsert behavior.
- Integration tests verify the production database, the processed dataset, and Streamlit startup behavior.
- Regression tests protect the key thesis-facing outputs from accidental rollback.
- Data-quality tests verify source coverage, language coverage, dates, and required columns.
- Performance tests provide a lightweight latency check rather than a full load test.
- Supervised-model tests verify the newly trained complaint-state and theme-routing heads remain available and above the current sanity threshold.
- Manual acceptance testing checklist: `MANUAL_UAT_CHECKLIST.md`