# Final v2 Synchronization Report

Result: **44/44 checks passed; 0 failed**.

This report verifies that the deployed files, database records, application labels and metrics, source experiment outputs, current P2 report, integration suite, stress suite, and browser suite refer to the same v2 system.

- Topic model SHA-256: `F3C3319FC87682B5B00E76C13D1056F55D488C585BD53CEE9003CF7B1D5379A7`
- Gate model SHA-256: `7B0980BFDD86BDFB917889EE10F6B72B784F187B8645B076E717756F901D2F14`

| Check | Result | Detail |
|---|---|---|
| Required artifact: app_upgrade.py | PASS | app_upgrade.py |
| Required artifact: reviews.db | PASS | data\db\reviews.db |
| Required artifact: model_state.pt | PASS | models\my_tourxlm_r_ml_path_ab_native_malay_v2_seed42\seed_42\model_state.pt |
| Required artifact: metrics.json | PASS | models\my_tourxlm_r_ml_path_ab_native_malay_v2_seed42\seed_42\metrics.json |
| Required artifact: model_state.pt | PASS | models\my_tourxlm_r_gate_path_ab_native_malay_v2_seed42\seed_42\model_state.pt |
| Required artifact: metrics.json | PASS | models\my_tourxlm_r_gate_path_ab_native_malay_v2_seed42\seed_42\metrics.json |
| Required artifact: YANG_JIONG_COMPLETE_P2_FOR_SUPERVISOR_REVIEW_2026-08-09.docx | PASS | docs\thesis\YANG_JIONG_COMPLETE_P2_FOR_SUPERVISOR_REVIEW_2026-08-09.docx |
| Required artifact: v2_final_integration_results.json | PASS | software_testing\v2_final_integration_20260809_final\v2_final_integration_results.json |
| Required artifact: v2_demo_stress_results.json | PASS | software_testing\v2_demo_stress_20260809_final\v2_demo_stress_results.json |
| Required artifact: v2_demo_e2e_results.json | PASS | software_testing\v2_demo_e2e_20260809_final\v2_demo_e2e_results.json |
| Application labels match topic checkpoint | PASS | food;service;facility_condition;cleanliness;value;location_access;other |
| Topic checkpoint uses seven per-label thresholds | PASS | [0.8000000000000003, 0.6000000000000002, 0.8500000000000002, 0.8000000000000003, 0.7500000000000002, 0.8500000000000002, 0.45000000000000007] |
| Gate checkpoint threshold is valid | PASS | 0.625 |
| Application main MY result matches source | PASS | app=0.7122; source=0.7122103674454487 |
| Application baseline result matches source | PASS | app=0.6924; source=0.692364566788615 |
| Application delta matches source | PASS | app=0.0198; source=0.019845800656833723 |
| Application CI lower bound matches source | PASS | 0.007403362452924067 |
| Application CI upper bound matches source | PASS | 0.03222025048290574 |
| Application seed wins match source | PASS | {'wins': 5, 'losses': 0, 'ties': 0} |
| Default app topic path is v2 | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\github_release\models\my_tourxlm_r_ml_path_ab_native_malay_v2_seed42\seed_42 |
| Default app gate path is v2 | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\github_release\models\my_tourxlm_r_gate_path_ab_native_malay_v2_seed42\seed_42 |
| Operational outputs use checkpoint thresholds without rule override | PASS | Lexical cues are explanation-only. |
| Verified example gallery covers trilingual use | PASS | 10 |
| Database topic path matches deployed app path | PASS | models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42 |
| Database gate path matches deployed app path | PASS | models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42 |
| Database topic weight hash matches file | PASS | F3C3319FC87682B5B00E76C13D1056F55D488C585BD53CEE9003CF7B1D5379A7 |
| Database gate weight hash matches file | PASS | 7B0980BFDD86BDFB917889EE10F6B72B784F187B8645B076E717756F901D2F14 |
| P2 evidence active topic is v2 | PASS | models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42 |
| P2 evidence active gate is v2 | PASS | models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42 |
| P2 evidence has no duplicate keys | PASS | [] |
| Round 9 is explicitly preserved as history | PASS | models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42 |
| Ingest manifest confirms model/report hash matching | PASS | {'topic_files': 9, 'topic_extracted_bytes': 1130069115, 'topic_parameters': 278049031, 'gate_files': 9, 'gate_extracted_bytes': 1130424339, 'gate_parameters': 278044417, 'model_report_metrics_hash_match': True, 'model_report_test_prediction_hash_match': True, 'topic_cpu_smoke_test': 'passed', 'gate_cpu_smoke_test': 'passed'} |
| Official integration suite remains 44/44 | PASS | {'total': 44, 'passed': 44, 'failed': 0, 'all_passed': True} |
| Stress suite remains 12/12 | PASS | {'stress_total': 12, 'stress_passed': 12, 'stress_failed': 0, 'source_checks': {'tabs_present': True, 'json_and_csv_downloads_present': True, 'no_stale_round5_python_identifiers': True, 'checkpoint_thresholds_are_operational_output': True, 'label_set_matches_model': True, 'valid_utf8_chinese_cues': True, 'valid_malay_cues': True}, 'source_checks_passed': True, 'median_latency_seconds': 1.9406, 'max_latency_seconds': 2.2587} |
| Browser end-to-end suite passes | PASS | {'total': 35, 'passed': 35, 'failed': 0, 'all_passed': True} |
| Database integration status is pass | PASS | pass |
| Final P2 cites: 0.7122 | PASS | 0.7122 |
| Final P2 cites: 0.6924 | PASS | 0.6924 |
| Final P2 cites: [0.0074, 0.0322] | PASS | [0.0074, 0.0322] |
| Final P2 cites: 44 final integration checks | PASS | 44 final integration checks |
| Final P2 cites: FINAL_V2_INTEGRATION_TEST_REPORT.md | PASS | FINAL_V2_INTEGRATION_TEST_REPORT.md |
| Final P2 cites: my_tourxlm_r_ml_path_ab_native_malay_v2_seed42 | PASS | my_tourxlm_r_ml_path_ab_native_malay_v2_seed42 |
| Final P2 cites: my_tourxlm_r_gate_path_ab_native_malay_v2_seed42 | PASS | my_tourxlm_r_gate_path_ab_native_malay_v2_seed42 |
| Final browser screenshots are present | PASS | 9 |
