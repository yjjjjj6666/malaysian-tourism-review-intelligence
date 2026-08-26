from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from review_store import ensure_human_feedback_table, fetch_recent_human_feedback, insert_human_feedback

DB_PATH = ROOT / "data" / "db" / "reviews.db"
APP_PATH = ROOT / "app_upgrade.py"
GATE_DIR = ROOT / "models" / "round11_no_complaint_gate_my_tourxlm_r_seed42" / "seed_42"
TOPIC_DIR = ROOT / "models" / "round11_multilabel_my_tourxlm_r_ml_seed42" / "seed_42"
OUT_JSON = ROOT / "software_testing" / "round11_demo_test_results.json"
OUT_MD = ROOT / "software_testing" / "ROUND11_DEMO_TEST_REPORT.md"


def check_file(path: Path, min_size: int = 1) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    if path.stat().st_size < min_size:
        return False, f"too small ({path.stat().st_size} bytes)"
    return True, "ok"


def check_db_table(table_name: str) -> tuple[bool, str]:
    if not DB_PATH.exists():
        return False, "database missing"
    with sqlite3.connect(DB_PATH) as conn:
        try:
            count = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
        except Exception as exc:
            return False, repr(exc)
    return count > 0, f"{count} rows"


def check_human_feedback_table() -> tuple[bool, str]:
    try:
        ensure_human_feedback_table(DB_PATH)
        with sqlite3.connect(DB_PATH) as conn:
            count = conn.execute('SELECT COUNT(*) FROM "human_feedback"').fetchone()[0]
        return True, f"{count} rows"
    except Exception as exc:
        return False, repr(exc)


def check_human_feedback_insert_read() -> tuple[bool, str]:
    feedback_id = f"software_test_{uuid.uuid4()}"
    record = {
        "feedback_id": feedback_id,
        "review_uid": "software_test_review",
        "review_text": "The room was dirty and the staff ignored our complaint.",
        "model_version": "Round 11 two-stage HCI feedback layer",
        "gate_prediction": "complaint",
        "complaint_probability": 0.91,
        "predicted_labels": json.dumps(["cleanliness", "service"]),
        "corrected_labels": json.dumps(["cleanliness", "service"]),
        "topic_scores": json.dumps([]),
        "user_decision": "accept_prediction",
        "correction_reason": "Software test insert and read.",
        "user_role": "Research annotator",
        "reviewer_name": "software_test",
    }
    try:
        insert_human_feedback(DB_PATH, record)
        recent = fetch_recent_human_feedback(DB_PATH, limit=20)
        with sqlite3.connect(DB_PATH) as conn:
            count = conn.execute(
                'SELECT COUNT(*) FROM "human_feedback" WHERE feedback_id = ?',
                (feedback_id,),
            ).fetchone()[0]
            conn.execute('DELETE FROM "human_feedback" WHERE feedback_id = ?', (feedback_id,))
            conn.commit()
        if count != 1:
            return False, f"inserted row count was {count}"
        if recent.empty:
            return False, "recent feedback query returned empty dataframe"
        return True, "insert/read/delete ok"
    except Exception as exc:
        return False, repr(exc)


def compile_app() -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "compileall", str(APP_PATH)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    return proc.returncode == 0, (proc.stdout + proc.stderr).strip()


def main() -> None:
    checks = []

    for name, path, min_size in [
        ("app_upgrade.py exists", APP_PATH, 1000),
        ("Round 11 gate metrics", GATE_DIR / "metrics.json", 100),
        ("Round 11 gate model weights", GATE_DIR / "model_state.pt", 1_000_000),
        ("Round 11 gate tokenizer", GATE_DIR / "tokenizer" / "tokenizer.json", 100),
        ("Round 11 topic metrics", TOPIC_DIR / "metrics.json", 100),
        ("Round 11 topic model weights", TOPIC_DIR / "model_state.pt", 1_000_000),
        ("Round 11 topic tokenizer", TOPIC_DIR / "tokenizer" / "tokenizer.json", 100),
        ("SQLite database", DB_PATH, 1_000_000),
    ]:
        passed, detail = check_file(path, min_size=min_size)
        checks.append({"test": name, "passed": passed, "detail": detail})

    for table in [
        "raw_reviews",
        "theme_predictions",
        "complaint_state_predictions",
        "governance_signals",
        "thesis_round9_model_summary",
        "thesis_round9_user_study_likert_summary",
        "thesis_round10_new_audit_like_gold",
        "thesis_round11_deployment_status",
    ]:
        passed, detail = check_db_table(table)
        checks.append({"test": f"Database table: {table}", "passed": passed, "detail": detail})

    passed, detail = check_human_feedback_table()
    checks.append({"test": "Database table: human_feedback", "passed": passed, "detail": detail})

    passed, detail = check_human_feedback_insert_read()
    checks.append({"test": "Human feedback insert/read flow", "passed": passed, "detail": detail})

    passed, detail = compile_app()
    checks.append({"test": "Compile app_upgrade.py", "passed": passed, "detail": detail})

    passed_count = sum(1 for item in checks if item["passed"])
    result = {
        "total": len(checks),
        "passed": passed_count,
        "failed": len(checks) - passed_count,
        "checks": checks,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "# Round 11 Demo Software Test Report",
        "",
        f"- Total checks: {result['total']}",
        f"- Passed: {result['passed']}",
        f"- Failed: {result['failed']}",
        "",
        "| Test | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for item in checks:
        status = "PASS" if item["passed"] else "FAIL"
        lines.append(f"| {item['test']} | {status} | {str(item['detail']).replace('|', '/')} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
