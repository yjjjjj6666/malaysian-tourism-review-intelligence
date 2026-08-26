# Grouped Sentiment Colab Import Verification

- Total checks: 16
- Passed: 16
- Failed: 0

| Check | Status | Details |
|---|---:|---|
| per-run summary rows | PASS | observed=12, expected=12 |
| mbert five seeds | PASS | [13, 42, 77, 123, 3407] |
| mbert seed 13 predictions | PASS | rows=2254, aligned=True, labels=True, macro_f1=0.690040528326 |
| mbert seed 42 predictions | PASS | rows=2254, aligned=True, labels=True, macro_f1=0.691102284302 |
| mbert seed 77 predictions | PASS | rows=2254, aligned=True, labels=True, macro_f1=0.681108115400 |
| mbert seed 123 predictions | PASS | rows=2254, aligned=True, labels=True, macro_f1=0.693178951984 |
| mbert seed 3407 predictions | PASS | rows=2254, aligned=True, labels=True, macro_f1=0.664979630325 |
| xlmr five seeds | PASS | [13, 42, 77, 123, 3407] |
| xlmr seed 13 predictions | PASS | rows=2254, aligned=True, labels=True, macro_f1=0.695609868193 |
| xlmr seed 42 predictions | PASS | rows=2254, aligned=True, labels=True, macro_f1=0.710497952170 |
| xlmr seed 77 predictions | PASS | rows=2254, aligned=True, labels=True, macro_f1=0.700847730603 |
| xlmr seed 123 predictions | PASS | rows=2254, aligned=True, labels=True, macro_f1=0.699220038645 |
| xlmr seed 3407 predictions | PASS | rows=2254, aligned=True, labels=True, macro_f1=0.703244266627 |
| mbert seed 42 local model smoke test | PASS | predicted=['neg', 'neg', 'pos', 'neg', 'neg', 'pos', 'pos', 'pos'], expected=['neg', 'neg', 'pos', 'neg', 'neg', 'pos', 'pos', 'pos'] |
| xlmr seed 42 local model smoke test | PASS | predicted=['neg', 'neg', 'pos', 'neg', 'neg', 'pos', 'pos', 'pos'], expected=['neg', 'neg', 'pos', 'neg', 'neg', 'pos', 'pos', 'pos'] |
| bootstrap direction and bounds | PASS | {"comparison": "model_b minus model_a", "model_a_macro_f1": 0.7104990218320583, "model_b_macro_f1": 0.6936309580038339, "point_delta": -0.016868063828224367, "bootstrap_mean_delta": -0.01747496888332936, "ci_low": -0.046897697103281503, "ci_high": 0.009545256281824588, "fraction_positive": 0.1095, "n_resamples": 2000, "bootstrap_seed": 20260624} |
