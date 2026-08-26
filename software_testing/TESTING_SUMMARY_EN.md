# Testing Summary

## Project

Malaysian Tourism Review Intelligence System

## Purpose

To support thesis delivery and final demonstration, the system was tested using a software-engineering-style test package rather than only model evaluation metrics.

The testing focused on:

- correctness of user-facing functions
- internal logic validation
- integration between app, database, and exported assets
- regression protection for thesis-critical outputs
- data quality
- lightweight performance checks
- compatibility and configuration checks

## Test Coverage

The testing package covered eight categories:

1. **Black-box testing**
   - verifies externally observable behavior from the user perspective
   - examples: sentiment output, complaint-state output, theme routing output

2. **White-box testing**
   - verifies internal logic and code behavior
   - examples: clause weighting, stable review UID generation, input signature changes, time filtering, SQLite upsert behavior

3. **Integration and smoke testing**
   - verifies system-level interaction between modules
   - examples: production database availability, dashboard dataset platform coverage, Streamlit startup, end-to-end export/database/dashboard consistency

4. **Regression testing**
   - protects key thesis-facing outputs from accidental rollback
   - examples: complaint-state evaluation threshold, actionable theme filtering, page manifest completeness, place-based platform coverage, theme-routing review-pack availability

5. **Data-quality testing**
   - verifies core dataset integrity
   - examples: row consistency, required columns, date parse rate, language coverage, platform coverage

6. **Performance testing**
   - lightweight latency-oriented checks
   - examples: warm clause-level sentiment inference, theme-router build time, SQLite read latency, Streamlit startup time

7. **Compatibility and configuration testing**
   - verifies code compilation, environment template integrity, PostgreSQL-ready configuration, operational refresh runner presence, and absence of suspicious hardcoded secret assignment

8. **Supervised-model testing**
   - verifies the newly trained supervised complaint-state and theme-routing heads
   - examples: artifact availability, sanity-threshold metrics, supervised inference on multilingual complaint text

## Overall Result

- **Total tests:** 40
- **Passed:** 40
- **Failed:** 0

## Key Results

- The upgraded app passed headless Streamlit smoke testing successfully.
- The upgraded app now exposes a switchable `Supervised experimental heads` mode inside `Review Intelligence Lab`.
- The active database backend was verified as present and populated.
- The codebase now passes compatibility checks for:
  - SQLite default runtime
  - PostgreSQL-ready environment configuration
  - scheduler-ready operational refresh scripts
- The upgraded database layer has now been validated on a live PostgreSQL instance, not only on the default SQLite backend.
- The dashboard dataset was confirmed to contain the three active source platforms:
  - Google Play
  - Tripadvisor
  - Google Reviews
- The expanded multilingual source upgrade was verified through regression and data-quality checks:
  - Chinese/Malay source catalog generated successfully
  - Google Play target list generated successfully
  - Google Play source diversity now extends beyond Agoda
- The upgraded testing package now also verifies:
  - safe fallback behavior on empty review input
  - stable inference on noisy emoji-heavy complaint text
  - end-to-end consistency between dashboard rows, enriched export rows, and database core-table rows
  - presence of the theme-routing manual review pack for supervisor/appendix use
- Multilingual data coverage was confirmed for:
  - English
  - Malay
  - Chinese
  - code-mixed reviews
- Clause-level sentiment aggregation passed code-mixed complaint testing.
- Complaint-state logic passed direct complaint and unresolved/escalated scenario testing.
- Theme routing passed a cleanliness-focused complaint routing test.
- The new supervised heads also passed dedicated artifact and inference sanity checks.
- Regression tests confirmed that:
  - complaint-state evaluation remains above the target threshold
  - non-actionable theme buckets do not reappear in key user-facing outputs
  - the final page manifest still matches the upgraded dashboard structure
  - place-based support still includes both Tripadvisor and Google Reviews
  - Chinese/Malay source-expansion artifacts remain present after the data-source upgrade

## Selected Measured Values

- Warm clause-level sentiment inference: approximately **0.25 seconds**
- Theme-router build time: approximately **3.77 seconds**
- Production database read latency (5,000-row query sample on the current SQLite-compatible active backend): approximately **0.09 seconds**
- Streamlit startup latency: approximately **3.10 seconds**

## Current Dataset Snapshot Used In Testing

- Dashboard rows: **21,532**
- Active platform coverage:
  - Google Play: **16,327**
  - Tripadvisor: **4,994**
  - Google Reviews: **211**
- Language coverage:
  - English: **16,769**
  - Chinese: **2,430**
  - Malay: **1,305**
- Mixed: **936**
- Unk: **92**

## Testing Artifacts

Detailed testing outputs are stored in:

- `software_testing/SOFTWARE_TEST_REPORT.md`
- `software_testing/test_execution_results.json`
- `software_testing/black_box_test_cases.csv`
- `software_testing/white_box_test_cases.csv`
- `software_testing/integration_test_cases.csv`
- `software_testing/regression_test_cases.csv`
- `software_testing/supervised_model_test_cases.csv`
- `software_testing/data_quality_test_cases.csv`
- `software_testing/performance_test_cases.csv`
- `software_testing/compatibility_test_cases.csv`
- `software_testing/MANUAL_UAT_CHECKLIST.md`

## Conclusion

The current system has passed a broad software testing package covering functional behavior, internal logic, integration, regression, data quality, performance, and compatibility.

Therefore, the system is not only supported by model evaluation results, but also by a structured software testing process suitable for thesis presentation and final demonstration. The testing package was re-run after the multilingual data-source expansion, so the reported platform coverage, language coverage, and source-diversity checks now reflect the latest upgraded system state.
