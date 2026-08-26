# v2 Demo Stress Test Report

Result: **12/12 stress cases passed**.

These checks cover long multilingual input, code mixing, Unicode, punctuation, irregular whitespace, script-like literal text, output legality, probability bounds, and deterministic repeated inference.
They are robustness checks, not an additional accuracy estimate.

## Source Checks

- PASS: tabs_present
- PASS: json_and_csv_downloads_present
- PASS: no_stale_round5_python_identifiers
- PASS: checkpoint_thresholds_are_operational_output
- PASS: label_set_matches_model
- PASS: valid_utf8_chinese_cues
- PASS: valid_malay_cues

## Runtime

- Median inference latency: 1.9406 seconds per case.
- Maximum inference latency: 2.2587 seconds per case.

## Cases

| Case | Category | Result | Gate | Labels | Latency (s) |
|---|---|---|---|---|---:|
| LONG_EN | maximum-length English | PASS | complaint | service;facility_condition;cleanliness | 1.6638 |
| LONG_ZH | maximum-length Chinese | PASS | complaint | service;cleanliness | 1.983 |
| LONG_MS | maximum-length Malay | PASS | complaint | service;cleanliness | 1.8377 |
| TRILINGUAL | English Chinese Malay code mix | PASS | complaint | service;cleanliness | 1.9921 |
| CONTRAST_RECOVERY | complaint followed by recovery | PASS | complaint | service;cleanliness | 2.0353 |
| POSITIVE_ONLY | positive guard | PASS | no_complaint |  | 1.966 |
| EMOJI_UNICODE | emoji and Unicode punctuation | PASS | complaint | service;facility_condition;cleanliness | 2.1043 |
| HTML_LITERAL | HTML and script-like literal text | PASS | complaint | service;cleanliness | 1.9152 |
| NUMERIC_BOOKING | booking identifiers and numbers | PASS | complaint | other | 2.2587 |
| SHORT_MS | very short Malay complaint | PASS | complaint | value | 1.8359 |
| PUNCTUATION_ONLY | non-empty punctuation input | PASS | no_complaint |  | 1.888 |
| WHITESPACE_NORMALIZATION | irregular whitespace | PASS | complaint | service;cleanliness | 1.7689 |
