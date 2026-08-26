# Software Testing Package

This folder contains a thesis-ready software testing package for the
Malaysian Tourism Review Intelligence System.

It includes:

- black-box test cases
- white-box test cases
- integration/smoke test cases
- regression test cases
- data-quality test cases
- performance test cases
- compatibility/configuration checks
- a manual UAT checklist
- an automated test runner
- exported execution results
- a final software test report

Run the test suite with:

```powershell
.\.venv\Scripts\python.exe software_testing\run_software_tests.py
```

Generated outputs:

- `black_box_test_cases.csv`
- `white_box_test_cases.csv`
- `integration_test_cases.csv`
- `regression_test_cases.csv`
- `data_quality_test_cases.csv`
- `performance_test_cases.csv`
- `compatibility_test_cases.csv`
- `MANUAL_UAT_CHECKLIST.md`
- `test_execution_results.json`
- `SOFTWARE_TEST_REPORT.md`
