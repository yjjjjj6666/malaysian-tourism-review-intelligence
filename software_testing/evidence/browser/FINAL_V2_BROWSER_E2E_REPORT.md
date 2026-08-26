# Final v2 Browser End-to-End Test Report

Result: **35/35 checks passed; 0 failed**.

These checks use a real Chromium browser. They cover all four pages, two-stage complaint and no-complaint flows, exports, desktop layout, and mobile layout. They are software tests, not an accuracy estimate.

| Check | Result | Detail |
|---|---|---|
| Home shows five-seed main result | PASS |  |
| Home shows deployed seed-42 result | PASS |  |
| Home shows 44/44 integration status | PASS |  |
| Home states that lexical cues do not override v2 | PASS |  |
| Home exposes deployed weight fingerprints | PASS |  |
| Desktop home has no page-level horizontal overflow | PASS | {"viewport":1440,"document":1440,"body":1440} |
| Place page renders KPI metrics | PASS |  |
| Place page renders both charts | PASS | 4 |
| Download selected place escalations as CSV download | PASS | 5051 bytes |
| Place CSV has a header | PASS |  |
| Desktop place page has no page-level horizontal overflow | PASS | {"viewport":1440,"document":1440,"body":1440} |
| Selecting a language example automatically loads its review | PASS |  |
| Run Analysis is enabled after example selection | PASS |  |
| Manual language-selection flow renders analysis | PASS |  |
| Complaint example uses the v2 complaint gate | PASS |  |
| Trilingual complaint exposes its two model-selected topics | PASS | service;cleanliness |
| Download analysis as JSON download | PASS | 1853 bytes |
| Download summary as CSV download | PASS | 356 bytes |
| JSON export names the complete v2 pipeline | PASS | complete v2 gate + v2 topic pipeline |
| JSON export keeps two threshold-selected topics | PASS | ["service","cleanliness"] |
| CSV export keeps the input review | PASS |  |
| Reasoning tab exposes human-review support | PASS |  |
| Review governance tab exposes recommended action | PASS |  |
| Human-review tab exposes correction controls | PASS |  |
| Desktop review pipeline has no page-level horizontal overflow | PASS | {"viewport":1440,"document":1440,"body":1440} |
| Positive review gate output is no complaint | PASS |  |
| Positive review has no operational complaint topics | PASS | 0 selected |
| Governance priority chart renders | PASS | 2 |
| Download governance summary as CSV download | PASS | 2952 bytes |
| Download governance package as JSON download | PASS | 6949 bytes |
| Governance CSV is non-empty | PASS |  |
| Governance JSON includes theme evidence | PASS |  |
| Desktop governance page has no page-level horizontal overflow | PASS | {"viewport":1440,"document":1440,"body":1440} |
| Mobile home has no page-level horizontal overflow | PASS | {"viewport":430,"document":430,"body":430} |
| Mobile review pipeline has no page-level horizontal overflow | PASS | {"viewport":430,"document":430,"body":430} |
