# Grouped Sentiment Split Test Report

- Total checks: 22
- Passed: 22
- Failed: 0

| Check | Status | Details |
|---|---:|---|
| master row count | PASS | observed=15025, expected=15025 |
| train row count | PASS | observed=10517, expected=10517 |
| train unique hashes | PASS | duplicate_hashes=0 |
| train complete text and labels | PASS | required columns contain no missing values |
| validation row count | PASS | observed=2254, expected=2254 |
| validation unique hashes | PASS | duplicate_hashes=0 |
| validation complete text and labels | PASS | required columns contain no missing values |
| test row count | PASS | observed=2254, expected=2254 |
| test unique hashes | PASS | duplicate_hashes=0 |
| test complete text and labels | PASS | required columns contain no missing values |
| zero cross-split overlap | PASS | {"train_validation": 0, "train_test": 0, "validation_test": 0} |
| split union equals master | PASS | union=15025, master=15025 |
| valid labels | PASS | labels=['neg', 'neu', 'pos'] |
| valid languages | PASS | languages=['en', 'mixed', 'ms', 'zh'] |
| conflict audit row and group counts | PASS | rows=3669, groups=58 |
| every excluded conflict group has multiple labels | PASS | minimum_label_count=2 |
| historical overlap reproduced | PASS | {"train_validation": 442, "train_test": 423, "validation_test": 142} |
| checksum master | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\data\sentiment_grouped_v1\master_deduplicated.csv |
| checksum train | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\data\sentiment_grouped_v1\train.csv |
| checksum validation | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\data\sentiment_grouped_v1\val.csv |
| checksum test | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\data\sentiment_grouped_v1\test.csv |
| checksum conflicts | PASS | D:\下载软件\谷歌\malaysia_tourism_demo\data\sentiment_grouped_v1\label_conflict_rows.csv |
