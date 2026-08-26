from __future__ import annotations

import json
import sqlite3
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "db" / "reviews.db"
TOPIC_METRICS = ROOT / "models" / "round11_multilabel_my_tourxlm_r_ml_seed42" / "seed_42" / "metrics.json"
GATE_METRICS = ROOT / "models" / "round11_no_complaint_gate_my_tourxlm_r_seed42" / "seed_42" / "metrics.json"
SOFTWARE_RESULTS = ROOT / "software_testing" / "round11_demo_test_results.json"
STRESS_RESULTS = ROOT / "software_testing" / "round11_multilingual_stress_test_results.json"
REPORT = ROOT / "software_testing" / "ROUND11_SYSTEM_INTEGRITY_REPORT.md"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def close_enough(a: float, b: float, eps: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= eps


def db_key_values() -> dict[str, str]:
    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute("SELECT key, value FROM thesis_round11_deployment_status").fetchall()
        return {str(k): str(v) for k, v in rows}
    finally:
        conn.close()


def table_count(table: str) -> int:
    conn = sqlite3.connect(DB_PATH)
    try:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        conn.close()


def main() -> None:
    checks: list[dict[str, object]] = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    add("SQLite database exists", DB_PATH.exists(), str(DB_PATH))
    add("Round 11 topic metrics exists", TOPIC_METRICS.exists(), str(TOPIC_METRICS))
    add("Round 11 gate metrics exists", GATE_METRICS.exists(), str(GATE_METRICS))
    add("Round 11 software test JSON exists", SOFTWARE_RESULTS.exists(), str(SOFTWARE_RESULTS))
    add("Round 11 multilingual stress JSON exists", STRESS_RESULTS.exists(), str(STRESS_RESULTS))

    topic = load_json(TOPIC_METRICS)
    gate = load_json(GATE_METRICS)
    db_values = db_key_values()
    add(
        "Topic test macro-F1 matches database",
        close_enough(topic["test"]["macro_f1"], db_values["round11_topic_test_macro_f1_seed42"]),
        f"metrics={topic['test']['macro_f1']} db={db_values['round11_topic_test_macro_f1_seed42']}",
    )
    add(
        "Topic natural-audit macro-F1 matches database",
        close_enough(topic["natural_audit"]["macro_f1"], db_values["round11_topic_audit_macro_f1_seed42"]),
        f"metrics={topic['natural_audit']['macro_f1']} db={db_values['round11_topic_audit_macro_f1_seed42']}",
    )
    add(
        "Gate test F1 matches database",
        close_enough(gate["test"]["f1"], db_values["round11_gate_test_f1_seed42"]),
        f"metrics={gate['test']['f1']} db={db_values['round11_gate_test_f1_seed42']}",
    )
    add(
        "Gate external recall matches database",
        close_enough(gate["natural_audit"]["recall"], db_values["round11_gate_external_complaint_recall_seed42"]),
        f"metrics={gate['natural_audit']['recall']} db={db_values['round11_gate_external_complaint_recall_seed42']}",
    )

    software = load_json(SOFTWARE_RESULTS)
    add(
        "Software checks pass",
        int(software.get("total", 0)) == 19 and int(software.get("passed", 0)) == 19 and int(software.get("failed", -1)) == 0,
        f"total={software.get('total')} passed={software.get('passed')} failed={software.get('failed')}",
    )

    stress = load_json(STRESS_RESULTS)
    stress_passed = sum(1 for row in stress if row.get("overall_pass") is True)
    add(
        "Multilingual deployment stress checks pass",
        len(stress) >= 16 and stress_passed == len(stress),
        f"total={len(stress)} passed={stress_passed}",
    )

    required_tables = {
        "raw_reviews": 21532,
        "theme_predictions": 21532,
        "complaint_state_predictions": 21532,
        "thesis_round9_model_summary": 2,
        "thesis_round10_new_audit_like_gold": 300,
        "thesis_round11_deployment_status": 5,
    }
    for table, minimum in required_tables.items():
        count = table_count(table)
        add(f"Database table {table} has expected evidence", count >= minimum, f"rows={count}, expected_at_least={minimum}")

    passed = sum(1 for check in checks if check["passed"])
    REPORT.write_text(
        "\n".join(
            [
                "# Round 11 System Integrity Report",
                "",
                f"Total checks: {len(checks)}",
                f"Passed: {passed}",
                f"Failed: {len(checks) - passed}",
                "",
                "| Check | Result | Detail |",
                "|---|---|---|",
                *[
                    f"| {check['check']} | {'PASS' if check['passed'] else 'FAIL'} | {check['detail']} |"
                    for check in checks
                ],
                "",
                "This report checks evidence consistency for the P2 deployment system. It does not change the main Round 9 statistical claim.",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"total": len(checks), "passed": passed, "failed": len(checks) - passed, "report": str(REPORT)}, indent=2))
    if passed != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
