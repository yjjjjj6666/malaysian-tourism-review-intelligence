# Round 5 Demo Software Test Report

Generated at: 2026-05-13T23:10:06

Total tests: 4
Passed: 4
Failed: 0

| Test ID | Test | Status | Details |
|---|---|---|---|
| R5-01 | Round 5 expanded-1500 model artifacts | PASS | All required files exist; model_state.pt=1060.75 MB |
| R5-02 | Round 5 database tables | PASS | {"thesis_round5_final_gold_500": 500, "thesis_round5_expansion_final_gold_1000": 1000, "thesis_round5_train_extension_safe": 287, "thesis_round5_expanded1500_train": 2040, "thesis_round5_expanded1500_test": 528, "thesis_round5_model_summary": 12, "thesis_round5_model_inventory": 5} |
| R5-03 | Round 5 prediction examples | PASS | [{"example": "English multi-complaint", "labels": ["service", "cleanliness"]}, {"example": "Chinese access and cleanliness complaint", "labels": ["service", "cleanliness"]}, {"example": "Malay-English access complaint", "labels": ["location_access"]}] |
| R5-04 | Streamlit launch smoke test | PASS | HTTP 200 on port 8519 |
