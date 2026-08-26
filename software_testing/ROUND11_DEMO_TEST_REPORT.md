# Round 11 Demo Software Test Report

- Total checks: 19
- Passed: 19
- Failed: 0

| Test | Status | Detail |
| --- | --- | --- |
| app_upgrade.py exists | PASS | ok |
| Round 11 gate metrics | PASS | ok |
| Round 11 gate model weights | PASS | ok |
| Round 11 gate tokenizer | PASS | ok |
| Round 11 topic metrics | PASS | ok |
| Round 11 topic model weights | PASS | ok |
| Round 11 topic tokenizer | PASS | ok |
| SQLite database | PASS | ok |
| Database table: raw_reviews | PASS | 21532 rows |
| Database table: theme_predictions | PASS | 21532 rows |
| Database table: complaint_state_predictions | PASS | 21532 rows |
| Database table: governance_signals | PASS | 3174 rows |
| Database table: thesis_round9_model_summary | PASS | 2 rows |
| Database table: thesis_round9_user_study_likert_summary | PASS | 6 rows |
| Database table: thesis_round10_new_audit_like_gold | PASS | 300 rows |
| Database table: thesis_round11_deployment_status | PASS | 5 rows |
| Database table: human_feedback | PASS | 0 rows |
| Human feedback insert/read flow | PASS | insert/read/delete ok |
| Compile app_upgrade.py | PASS |  |
