# Final v2 Integration Test Report

Date: 2026-08-26

Final result: **44/44 checks passed; 0 failed**.

The test uses the default application paths with no model-path environment overrides. The multilingual cases contain valid UTF-8 English, Chinese, Malay, bilingual, and trilingual text.

## Check Summary

| Check | Result | Detail |
|---|---|---|
| Application source | PASS | app_upgrade.py |
| Backbone config | PASS | models\my_tourxlm_r\config.json |
| v2 topic metrics | PASS | models\my_tourxlm_r_ml_path_ab_native_malay_v2_seed42\seed_42\metrics.json |
| v2 topic weights | PASS | models\my_tourxlm_r_ml_path_ab_native_malay_v2_seed42\seed_42\model_state.pt |
| v2 topic tokenizer | PASS | models\my_tourxlm_r_ml_path_ab_native_malay_v2_seed42\seed_42\tokenizer\tokenizer.json |
| v2 gate metrics | PASS | models\my_tourxlm_r_gate_path_ab_native_malay_v2_seed42\seed_42\metrics.json |
| v2 gate weights | PASS | models\my_tourxlm_r_gate_path_ab_native_malay_v2_seed42\seed_42\model_state.pt |
| v2 gate tokenizer | PASS | models\my_tourxlm_r_gate_path_ab_native_malay_v2_seed42\seed_42\tokenizer\tokenizer.json |
| SQLite database | PASS | data\db\reviews.db |
| Default v2 topic path | PASS | app_upgrade.py |
| Default v2 gate path | PASS | app_upgrade.py |
| Topic path override retained | PASS | app_upgrade.py |
| Gate path override retained | PASS | app_upgrade.py |
| v2 claim and checkpoint-only output | PASS | app_upgrade.py |
| Python compile | PASS | ok |
| Application label set | PASS | food;service;facility_condition;cleanliness;value;location_access;other |
| Valid Chinese deployment cues | PASS | UTF-8 Chinese cues found |
| Valid Malay deployment cues | PASS | Malay cues found |
| UTF-8 multilingual case EN_01 | PASS | gate=complaint; labels=service;cleanliness;location_access |
| UTF-8 multilingual case ZH_01 | PASS | gate=complaint; labels=service;cleanliness |
| UTF-8 multilingual case MS_01 | PASS | gate=complaint; labels=service;cleanliness |
| UTF-8 multilingual case EN_ZH_01 | PASS | gate=complaint; labels=service;cleanliness |
| UTF-8 multilingual case EN_MS_01 | PASS | gate=complaint; labels=service;location_access |
| UTF-8 multilingual case ZH_MS_01 | PASS | gate=complaint; labels=service;cleanliness |
| UTF-8 multilingual case EN_ZH_MS_01 | PASS | gate=complaint; labels=service;cleanliness |
| UTF-8 multilingual case POS_EN_01 | PASS | gate=no_complaint; labels= |
| UTF-8 multilingual case POS_ZH_01 | PASS | gate=no_complaint; labels= |
| UTF-8 multilingual case POS_MS_01 | PASS | gate=no_complaint; labels= |
| UTF-8 multilingual case CONTRAST_01 | PASS | gate=complaint; labels=food;service;location_access |
| UTF-8 multilingual case RECOVERY_01 | PASS | gate=complaint; labels=service;cleanliness |
| UTF-8 multilingual case FACILITY_01 | PASS | gate=complaint; labels=facility_condition |
| UTF-8 multilingual case VALUE_01 | PASS | gate=complaint; labels=value |
| UTF-8 multilingual case OTHER_01 | PASS | gate=complaint; labels=other |
| UTF-8 multilingual case POS_LOCATION_01 | PASS | gate=no_complaint; labels= |
| Database table: complaint_state_predictions | PASS | 0 rows |
| Database table: governance_signals | PASS | 0 rows |
| Database table: human_feedback | PASS | 0 rows |
| Database table: raw_reviews | PASS | 0 rows |
| Database table: theme_predictions | PASS | 0 rows |
| Database table: thesis_v2_deployment_status | PASS | 13 rows |
| Database deployed topic path | PASS | deployment=models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42; p2=models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42 |
| Database deployed gate path | PASS | deployment=models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42; p2=models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42 |
| Human feedback insert/read/delete | PASS | temporary row removed |
| Streamlit default-path HTTP 200 | PASS | HTTP 200 on port 65365 |

## Interpretation Boundary

These cases are deterministic deployment regression checks. They verify valid model outputs, multilingual routing, application integration, and database behaviour. They are not an accuracy estimate and do not replace the held-out controlled, Path B, native Malay, or Round 10 evaluations.
