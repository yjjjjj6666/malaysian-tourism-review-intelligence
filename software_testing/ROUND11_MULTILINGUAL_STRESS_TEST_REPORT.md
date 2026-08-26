# Round 11 Multilingual Stress Test Report

Total cases: 16
Overall passed: 16/16
Gate failures: 0
Topic failures after correct gate: 0

## Case Results

| Case | Language type | Expected gate | Actual gate | Required labels | Selected labels | Pass |
|---|---|---|---|---|---|---|
| EN_01 | English | complaint | complaint | cleanliness;service;location_access | service;cleanliness;location_access;facility_condition | PASS |
| ZH_01 | Chinese | complaint | complaint | cleanliness;service | service;cleanliness | PASS |
| MS_01 | Malay | complaint | complaint | cleanliness;service | service;cleanliness | PASS |
| EN_ZH_01 | English + Chinese | complaint | complaint | cleanliness;service | service;cleanliness | PASS |
| EN_MS_01 | English + Malay | complaint | complaint | location_access;service | service;location_access | PASS |
| ZH_MS_01 | Chinese + Malay | complaint | complaint | cleanliness;service | service;cleanliness | PASS |
| EN_ZH_MS_01 | English + Chinese + Malay | complaint | complaint | food;service;location_access;cleanliness | food;service;cleanliness;location_access | PASS |
| POS_EN_01 | English positive | no_complaint | no_complaint |  | service;facility_condition;location_access | PASS |
| POS_ZH_01 | Chinese positive | no_complaint | no_complaint |  | facility_condition;location_access | PASS |
| CONTRAST_01 | Contrastive English | complaint | complaint | food;service;location_access | food;service;location_access | PASS |
| RECOVERY_01 | Complaint then recovery | complaint | complaint | service;cleanliness | cleanliness;service | PASS |
| POS_LOCATION_01 | Positive location mention | no_complaint | no_complaint |  | facility_condition;location_access | PASS |
| FACILITY_01 | English + Malay facility | complaint | complaint | facility_condition | facility_condition | PASS |
| VALUE_01 | English value | complaint | complaint | value | value | PASS |
| OTHER_01 | English other | complaint | complaint | other | other | PASS |
| POS_MS_01 | Malay positive | no_complaint | no_complaint |  | service;location_access | PASS |

## Interpretation

This stress test uses the thesis Round 11 deployment logic: transformer gate, transformer topic model, and transparent deployment safety guards.
The raw model outputs are kept in the CSV/JSON files so that the report does not confuse model performance with deployment post-processing.