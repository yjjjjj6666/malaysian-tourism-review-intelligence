from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "db" / "reviews.db"
RESULT_JSON = PROJECT_ROOT / "software_testing" / "round5_demo_test_results.json"
RESULT_MD = PROJECT_ROOT / "software_testing" / "ROUND5_DEMO_TEST_REPORT.md"
MODEL_DIR = PROJECT_ROOT / "models" / "my_tourxlm_r_ml_round5_expanded1500_seed42" / "seed_42"


def make_result(test_id: str, name: str, status: str, details: str) -> dict[str, str]:
    return {
        "test_id": test_id,
        "name": name,
        "status": status,
        "details": details,
    }


def test_model_artifacts() -> dict[str, str]:
    required = [
        MODEL_DIR / "model_state.pt",
        MODEL_DIR / "metrics.json",
        MODEL_DIR / "tokenizer" / "tokenizer.json",
        PROJECT_ROOT / "models" / "my_tourxlm_r" / "config.json",
    ]
    missing = [str(path.relative_to(PROJECT_ROOT)) for path in required if not path.exists()]
    if missing:
        return make_result("R5-01", "Round 5 expanded-1500 model artifacts", "FAIL", "Missing: " + ", ".join(missing))
    size_mb = round((MODEL_DIR / "model_state.pt").stat().st_size / (1024 * 1024), 2)
    return make_result(
        "R5-01",
        "Round 5 expanded-1500 model artifacts",
        "PASS",
        f"All required files exist; model_state.pt={size_mb} MB",
    )


def test_database_tables() -> dict[str, str]:
    if not DB_PATH.exists():
        return make_result("R5-02", "Round 5 database tables", "FAIL", f"Database not found: {DB_PATH}")
    required_counts = {
        "thesis_round5_final_gold_500": 500,
        "thesis_round5_expansion_final_gold_1000": 1000,
        "thesis_round5_train_extension_safe": 287,
        "thesis_round5_expanded1500_train": 2040,
        "thesis_round5_expanded1500_test": 528,
        "thesis_round5_model_summary": 12,
        "thesis_round5_model_inventory": 5,
    }
    observed: dict[str, int] = {}
    with sqlite3.connect(DB_PATH) as conn:
        for table_name, expected_min in required_counts.items():
            try:
                count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
            except sqlite3.Error as exc:
                return make_result("R5-02", "Round 5 database tables", "FAIL", f"{table_name}: {exc}")
            observed[table_name] = int(count)
            if count < expected_min:
                return make_result(
                    "R5-02",
                    "Round 5 database tables",
                    "FAIL",
                    f"{table_name} count {count} < expected {expected_min}",
                )
    return make_result("R5-02", "Round 5 database tables", "PASS", json.dumps(observed, ensure_ascii=False))


def test_prediction_examples() -> dict[str, str]:
    sys.path.insert(0, str(PROJECT_ROOT))
    import app_upgrade

    examples = [
        {
            "name": "English multi-complaint",
            "text": "The room was dirty, the staff were rude, and the food was cold.",
            "min_labels": 1,
        },
        {
            "name": "Chinese access and cleanliness complaint",
            "text": "停车很难找，房间不干净，工作人员回复很慢。",
            "min_labels": 1,
        },
        {
            "name": "Malay-English access complaint",
            "text": "Parking susah cari and the entrance was confusing for first-time visitors.",
            "min_labels": 1,
        },
    ]
    summaries = []
    for example in examples:
        result = app_upgrade.predict_round5_multilabel_topics(example["text"])
        if not result.get("available"):
            return make_result("R5-03", "Round 5 prediction examples", "FAIL", str(result.get("reason")))
        labels = result.get("labels") or []
        if len(labels) < example["min_labels"]:
            return make_result("R5-03", "Round 5 prediction examples", "FAIL", f"{example['name']} returned labels={labels}")
        missing_actions = [label for label in labels if label not in app_upgrade.ROUND5_TOPIC_ACTIONS]
        if missing_actions:
            return make_result("R5-03", "Round 5 prediction examples", "FAIL", f"Missing action mapping for {missing_actions}")
        summaries.append({"example": example["name"], "labels": labels})
    return make_result("R5-03", "Round 5 prediction examples", "PASS", json.dumps(summaries, ensure_ascii=False))


def test_streamlit_smoke() -> dict[str, str]:
    port = 8519
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app_upgrade.py",
        "--server.headless",
        "true",
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
    ]
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 40
        last_error = ""
        while time.time() < deadline:
            try:
                with urlopen(f"http://127.0.0.1:{port}", timeout=3) as response:
                    if response.status == 200:
                        return make_result("R5-04", "Streamlit launch smoke test", "PASS", f"HTTP 200 on port {port}")
            except Exception as exc:
                last_error = repr(exc)
                time.sleep(1)
        return make_result("R5-04", "Streamlit launch smoke test", "FAIL", f"No HTTP 200 within timeout; last_error={last_error}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def write_reports(results: list[dict[str, str]]) -> None:
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "project_root": str(PROJECT_ROOT),
        "summary": {
            "total": len(results),
            "passed": sum(1 for row in results if row["status"] == "PASS"),
            "failed": sum(1 for row in results if row["status"] == "FAIL"),
        },
        "results": results,
    }
    RESULT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Round 5 Demo Software Test Report",
        "",
        f"Generated at: {payload['generated_at']}",
        "",
        f"Total tests: {payload['summary']['total']}",
        f"Passed: {payload['summary']['passed']}",
        f"Failed: {payload['summary']['failed']}",
        "",
        "| Test ID | Test | Status | Details |",
        "|---|---|---|---|",
    ]
    for row in results:
        details = row["details"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {row['test_id']} | {row['name']} | {row['status']} | {details} |")
    RESULT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    tests = [
        test_model_artifacts,
        test_database_tables,
        test_prediction_examples,
        test_streamlit_smoke,
    ]
    results = []
    for test_func in tests:
        try:
            results.append(test_func())
        except Exception as exc:
            results.append(make_result(test_func.__name__, test_func.__name__, "FAIL", repr(exc)))
    write_reports(results)
    for row in results:
        print(f"{row['test_id']} {row['status']}: {row['name']} - {row['details']}")
    return 0 if all(row["status"] == "PASS" for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
