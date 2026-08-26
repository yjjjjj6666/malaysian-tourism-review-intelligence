# Round 11 System Integrity Report

Total checks: 17
Passed: 17
Failed: 0

| Check | Result | Detail |
|---|---|---|
| SQLite database exists | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\data\db\reviews.db |
| Round 11 topic metrics exists | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\models\round11_multilabel_my_tourxlm_r_ml_seed42\seed_42\metrics.json |
| Round 11 gate metrics exists | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\models\round11_no_complaint_gate_my_tourxlm_r_seed42\seed_42\metrics.json |
| Round 11 software test JSON exists | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\software_testing\round11_demo_test_results.json |
| Round 11 multilingual stress JSON exists | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\software_testing\round11_multilingual_stress_test_results.json |
| Topic test macro-F1 matches database | PASS | metrics=0.7021318171806775 db=0.7021318171806775 |
| Topic natural-audit macro-F1 matches database | PASS | metrics=0.7364634523718184 db=0.7364634523718184 |
| Gate test F1 matches database | PASS | metrics=0.9523809523809523 db=0.9523809523809523 |
| Gate external recall matches database | PASS | metrics=0.5566666666666666 db=0.5566666666666666 |
| Software checks pass | PASS | total=19 passed=19 failed=0 |
| Multilingual deployment stress checks pass | PASS | total=16 passed=16 |
| Database table raw_reviews has expected evidence | PASS | rows=21532, expected_at_least=21532 |
| Database table theme_predictions has expected evidence | PASS | rows=21532, expected_at_least=21532 |
| Database table complaint_state_predictions has expected evidence | PASS | rows=21532, expected_at_least=21532 |
| Database table thesis_round9_model_summary has expected evidence | PASS | rows=2, expected_at_least=2 |
| Database table thesis_round10_new_audit_like_gold has expected evidence | PASS | rows=300, expected_at_least=300 |
| Database table thesis_round11_deployment_status has expected evidence | PASS | rows=5, expected_at_least=5 |

This report checks evidence consistency for the P2 deployment system. It does not change the main Round 9 statistical claim.