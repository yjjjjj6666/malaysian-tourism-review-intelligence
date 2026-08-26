# Final Demo Runtime Closeout

Date: 2026-08-14

## Resolved issue

Selecting a multilingual example now updates the review input automatically. The analysis button is disabled only for blank input, displays visible progress during inference, and reports model-loading errors instead of leaving the page without a result. The v2 gate and topic checkpoints use memory-efficient local loading to avoid duplicate-weight memory peaks on the 8 GB demonstration computer.

The deployment output remains checkpoint-only: saved gate and per-label thresholds determine the operational result. Multilingual lexical cues are explanation and human-review evidence only; they do not override model predictions.

## Current runtime

- Application: `app_upgrade.py`
- Launcher: `RUN_DEMO_FROM_D_DRIVE.cmd`
- Runtime and model cache: `.runtime_cache` on the D drive
- Topic checkpoint: `models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42`
- Gate checkpoint: `models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42`
- Topic SHA-256: `F3C3319FC87682B5B00E76C13D1056F55D488C585BD53CEE9003CF7B1D5379A7`
- Gate SHA-256: `7B0980BFDD86BDFB917889EE10F6B72B784F187B8645B076E717756F901D2F14`

## Verification results

| Suite | Result | Scope |
|---|---:|---|
| Final v2 integration | 44/44 | Files, model outputs, multilingual regressions, database operations, and Streamlit startup |
| Model stress | 12/12 | Long input, Unicode, code mixing, punctuation, probability bounds, legal labels, and deterministic repeat inference |
| Browser end-to-end | 35/35 | Desktop/mobile navigation, example selection, Run Analysis, complete v2 inference, and result downloads |
| Custom-input browser regression | 26/26 | Blank, English, Chinese, Malay, mixed Unicode, positive, and 5,849-character user inputs |
| Cross-artifact synchronization | 44/44 | App, checkpoint thresholds and hashes, database, experiment evidence, P2 claims, and software reports |

The thesis cites the official final integration report and both active checkpoint paths. The additional browser and custom-input suites are deployment robustness evidence, not held-out accuracy estimates.

## Live demonstration procedure

1. Run `RUN_DEMO_FROM_D_DRIVE.cmd`.
2. Open `http://127.0.0.1:8501`.
3. Run one multilingual example before recording to warm the local models.
4. During the recording, use the Review Intelligence Lab tabs to show Prediction, Two-Stage Pipeline, Reasoning and Evidence, Governance Action, and Human Review.

The first inference is slower because it loads three local transformer checkpoints. Later inference reuses the loaded resources. Close unnecessary memory-heavy applications before a live demonstration.

## Interpretation boundary

Passing software checks demonstrates that the tested functions execute correctly under the covered conditions. It is not a claim of perfect model accuracy or a guarantee for every possible future input. Model effectiveness remains represented by the held-out experimental metrics and reporting qualifications in the P2 thesis.
