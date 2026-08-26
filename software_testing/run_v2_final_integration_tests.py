from __future__ import annotations

import ast
import csv
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = Path(__file__).resolve().parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from run_v2_deployment_readiness import (  # noqa: E402
    BACKBONE_DIR,
    LABELS,
    V2_GATE_DIR,
    V2_TOPIC_DIR,
    load_bundle,
)


APP_PATH = ROOT / "app_upgrade.py"
DB_PATH = ROOT / "data" / "db" / "reviews.db"
OUT_DIR = TEST_DIR / "v2_final_integration_20260809_final"


@dataclass(frozen=True)
class Case:
    case_id: str
    language: str
    text: str
    expected_gate: str
    required_labels: tuple[str, ...]


CASES = [
    Case(
        "EN_01",
        "English",
        "The room smelled bad, the staff were slow, and parking was very hard.",
        "complaint",
        ("cleanliness", "service", "location_access"),
    ),
    Case(
        "ZH_01",
        "Chinese",
        "房间有异味，厕所不干净，员工服务很慢。",
        "complaint",
        ("cleanliness", "service"),
    ),
    Case(
        "MS_01",
        "Malay",
        "Bilik berbau, tandas tidak bersih, dan staf sangat lambat membantu.",
        "complaint",
        ("cleanliness", "service"),
    ),
    Case(
        "EN_ZH_01",
        "English + Chinese",
        "The room was dirty，而且服务很慢，front desk did not explain anything.",
        "complaint",
        ("cleanliness", "service"),
    ),
    Case(
        "EN_MS_01",
        "English + Malay",
        "Parking was difficult and staf lambat membantu at the counter.",
        "complaint",
        ("location_access", "service"),
    ),
    Case(
        "ZH_MS_01",
        "Chinese + Malay",
        "厕所不干净，bilik berbau，而且 staf lambat membantu.",
        "complaint",
        ("cleanliness", "service"),
    ),
    Case(
        "EN_ZH_MS_01",
        "English + Chinese + Malay",
        "The staff were slow，厕所不干净，dan bilik berbau.",
        "complaint",
        ("service", "cleanliness"),
    ),
    Case(
        "POS_EN_01",
        "English positive",
        "The staff were friendly, the room was clean, and the location was convenient.",
        "no_complaint",
        tuple(),
    ),
    Case(
        "POS_ZH_01",
        "Chinese positive",
        "房间很干净，员工很友善，位置也很方便。",
        "no_complaint",
        tuple(),
    ),
    Case(
        "POS_MS_01",
        "Malay positive",
        "Bilik bersih, staf mesra, lokasi mudah, dan semuanya bagus.",
        "no_complaint",
        tuple(),
    ),
    Case(
        "CONTRAST_01",
        "Contrastive English",
        "The hotel looks nice, but the food was cold, the staff were slow, and parking was difficult.",
        "complaint",
        ("food", "service", "location_access"),
    ),
    Case(
        "RECOVERY_01",
        "Complaint then recovery",
        "At first there was slow service and the toilet was dirty, but the manager apologized and cleaned it later.",
        "complaint",
        ("service", "cleanliness"),
    ),
    Case(
        "FACILITY_01",
        "English + Malay facility",
        "The aircond was not working and the lift rosak during our stay.",
        "complaint",
        ("facility_condition",),
    ),
    Case(
        "VALUE_01",
        "English value",
        "The ticket was too expensive and not worth the price.",
        "complaint",
        ("value",),
    ),
    Case(
        "OTHER_01",
        "English other",
        "Booking problem, refund pending, and the payment failed twice.",
        "complaint",
        ("other",),
    ),
    Case(
        "POS_LOCATION_01",
        "Positive location mention",
        "Great location, easy parking, clean room, and very helpful staff.",
        "no_complaint",
        tuple(),
    ),
]


def check(name: str, passed: bool, detail: str) -> dict[str, object]:
    return {"check": name, "passed": bool(passed), "detail": detail}


def extract_literal_assignments(path: Path, names: set[str]) -> dict[str, object]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in names:
            values[target.id] = ast.literal_eval(node.value)
    return values


def matched_hints(text: str, cues: dict[str, list[str]]) -> list[str]:
    lowered = text.lower()
    return [label for label, terms in cues.items() if any(term.lower() in lowered for term in terms)]


def looks_positive(text: str, positives: list[str], negatives: list[str]) -> bool:
    lowered = text.lower()
    positive_hits = sum(1 for term in positives if term.lower() in lowered)
    negative_hits = sum(1 for term in negatives if term.lower() in lowered)
    return positive_hits >= 2 and negative_hits == 0


def encode(tokenizer, text: str, max_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        " ".join(text.split()),
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    return {
        key: value.to(device)
        for key, value in encoded.items()
        if key in {"input_ids", "attention_mask"}
    }


def run_case(bundle: dict[str, object], case: Case, literals: dict[str, object]) -> dict[str, object]:
    device = bundle["device"]
    gate_encoded = encode(bundle["gate_tokenizer"], case.text, bundle["gate_max_len"], device)
    topic_encoded = encode(bundle["topic_tokenizer"], case.text, bundle["topic_max_len"], device)
    with torch.no_grad():
        gate_probability = float(torch.sigmoid(bundle["gate_model"](**gate_encoded)[0]).cpu())
        topic_probabilities = torch.sigmoid(bundle["topic_model"](**topic_encoded)[0]).cpu().tolist()

    gate_threshold = float(bundle["gate_threshold"])
    topic_thresholds = [float(value) for value in bundle["topic_thresholds"]]
    raw_gate = "complaint" if gate_probability >= gate_threshold else "no_complaint"
    raw_labels = [
        label
        for label, probability, threshold in zip(LABELS, topic_probabilities, topic_thresholds)
        if probability >= threshold
    ]

    cues = literals["MULTILINGUAL_TOPIC_CUES"]
    positives = literals["POSITIVE_REVIEW_CUES"]
    negatives = literals["NEGATIVE_REVIEW_CUES"]
    hints = matched_hints(case.text, cues)
    positive_only = looks_positive(case.text, positives, negatives)
    deployed_gate = raw_gate
    deployed_labels = list(raw_labels)
    if deployed_gate == "no_complaint":
        deployed_labels = []

    required = set(case.required_labels)
    output_legal = set(deployed_labels).issubset(set(LABELS))
    probability_legal = (
        0.0 <= gate_probability <= 1.0
        and all(0.0 <= value <= 1.0 for value in topic_probabilities)
    )
    semantic_pass = deployed_gate == case.expected_gate and (
        case.expected_gate == "no_complaint" or required.issubset(set(deployed_labels))
    )
    return {
        "case_id": case.case_id,
        "language": case.language,
        "text": case.text,
        "expected_gate": case.expected_gate,
        "required_labels": ";".join(case.required_labels),
        "raw_gate": raw_gate,
        "deployed_gate": deployed_gate,
        "gate_probability": round(gate_probability, 6),
        "gate_threshold": gate_threshold,
        "raw_labels": ";".join(raw_labels),
        "deployed_labels": ";".join(deployed_labels),
        "review_hints": ";".join(hints),
        "positive_language_cues": positive_only,
        "output_legal": output_legal,
        "probability_legal": probability_legal,
        "semantic_pass": semantic_pass,
        "passed": bool(output_legal and probability_legal and semantic_pass),
    }


def run_streamlit_check(timeout_seconds: int = 120) -> dict[str, object]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    env = os.environ.copy()
    for name in (
        "THESIS_TOPIC_MODEL_DIR",
        "THESIS_GATE_MODEL_DIR",
        "THESIS_DEPLOYMENT_ROUND_LABEL",
        "THESIS_DEPLOYMENT_MODEL_LABEL",
        "THESIS_DEPLOYMENT_PIPELINE_LABEL",
    ):
        env.pop(name, None)
    log_path = OUT_DIR / "streamlit_default_v2_startup.log"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.headless=true",
        "--server.fileWatcherType=none",
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--browser.gatherUsageStats=false",
    ]
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            creationflags=creation_flags,
        )
        deadline = time.time() + timeout_seconds
        passed = False
        detail = "timeout"
        try:
            while time.time() < deadline:
                if process.poll() is not None:
                    detail = f"Streamlit exited with code {process.returncode}"
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=3) as response:
                        passed = response.status == 200
                        detail = f"HTTP {response.status} on port {port}"
                    if passed:
                        time.sleep(2)
                        if process.poll() is not None:
                            passed = False
                            detail = f"Streamlit exited after HTTP response with code {process.returncode}"
                        break
                except Exception:
                    time.sleep(1)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
    return {"passed": passed, "detail": detail, "log": str(log_path.relative_to(ROOT))}


def database_checks() -> list[dict[str, object]]:
    checks = []

    def deployed_path(value: str | None) -> Path | None:
        if not value:
            return None
        path = Path(value)
        return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

    with sqlite3.connect(DB_PATH) as connection:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        required_tables = {
            "raw_reviews",
            "theme_predictions",
            "complaint_state_predictions",
            "governance_signals",
            "thesis_v2_deployment_status",
            "human_feedback",
        }
        for table in sorted(required_tables):
            if table not in tables:
                checks.append(check(f"Database table: {table}", False, "missing"))
                continue
            count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            checks.append(check(f"Database table: {table}", count >= 0, f"{count} rows"))

        status = dict(
            connection.execute("SELECT key, value FROM thesis_v2_deployment_status").fetchall()
        )
        p2_status = dict(
            connection.execute("SELECT key, value FROM thesis_p2_evidence_status").fetchall()
        )
        expected_topic_relative = V2_TOPIC_DIR.relative_to(ROOT).as_posix()
        expected_gate_relative = V2_GATE_DIR.relative_to(ROOT).as_posix()
        checks.append(
            check(
                "Database deployed topic path",
                deployed_path(status.get("deployed_topic_model_dir")) == V2_TOPIC_DIR.resolve()
                and p2_status.get("active_model_path") == expected_topic_relative,
                f"deployment={status.get('deployed_topic_model_dir', 'missing')}; "
                f"p2={p2_status.get('active_model_path', 'missing')}",
            )
        )
        checks.append(
            check(
                "Database deployed gate path",
                deployed_path(status.get("deployed_gate_model_dir")) == V2_GATE_DIR.resolve()
                and p2_status.get("active_gate_model_path") == expected_gate_relative,
                f"deployment={status.get('deployed_gate_model_dir', 'missing')}; "
                f"p2={p2_status.get('active_gate_model_path', 'missing')}",
            )
        )

        feedback_id = f"v2-final-test-{uuid.uuid4()}"
        columns = [row[1] for row in connection.execute("PRAGMA table_info(human_feedback)")]
        values = {
            "feedback_id": feedback_id,
            "review_uid": feedback_id,
            "review_text": "Temporary v2 integration test review.",
            "model_version": "v2 final integration test",
            "gate_prediction": "complaint",
            "complaint_probability": 0.9,
            "predicted_labels": '["service"]',
            "corrected_labels": '["service"]',
            "topic_scores": "{}",
            "user_decision": "accept_prediction",
            "correction_reason": "temporary automated check",
            "user_role": "researcher",
            "reviewer_name": "automated-test",
        }
        insert_columns = [name for name in values if name in columns]
        placeholders = ",".join("?" for _ in insert_columns)
        connection.execute(
            f"INSERT INTO human_feedback ({','.join(insert_columns)}) VALUES ({placeholders})",
            [values[name] for name in insert_columns],
        )
        found = connection.execute(
            "SELECT COUNT(*) FROM human_feedback WHERE feedback_id = ?", (feedback_id,)
        ).fetchone()[0]
        connection.execute("DELETE FROM human_feedback WHERE feedback_id = ?", (feedback_id,))
        connection.commit()
        checks.append(check("Human feedback insert/read/delete", found == 1, "temporary row removed"))
    return checks


def write_report(checks: list[dict[str, object]], case_rows: list[dict[str, object]]) -> None:
    total = len(checks)
    passed = sum(bool(item["passed"]) for item in checks)
    summary = {"total": total, "passed": passed, "failed": total - passed, "all_passed": passed == total}
    payload = {"summary": summary, "checks": checks, "multilingual_cases": case_rows}
    (OUT_DIR / "v2_final_integration_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (OUT_DIR / "v2_multilingual_utf8_cases.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(case_rows[0].keys()))
        writer.writeheader()
        writer.writerows(case_rows)

    lines = [
        "# Final v2 Integration Test Report",
        "",
        f"Date: {date.today().isoformat()}",
        "",
        f"Final result: **{passed}/{total} checks passed; {total - passed} failed**.",
        "",
        "The test uses the default application paths with no model-path environment overrides. "
        "The multilingual cases contain valid UTF-8 English, Chinese, Malay, bilingual, and trilingual text.",
        "",
        "## Check Summary",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for item in checks:
        lines.append(
            f"| {item['check']} | {'PASS' if item['passed'] else 'FAIL'} | {str(item['detail']).replace('|', '/')} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "These cases are deterministic deployment regression checks. They verify valid model outputs, "
            "multilingual routing, application integration, and database behaviour. They are not an accuracy "
            "estimate and do not replace the held-out controlled, Path B, native Malay, or Round 10 evaluations.",
        ]
    )
    (OUT_DIR / "FINAL_V2_INTEGRATION_TEST_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, object]] = []
    required_files = {
        "Application source": (APP_PATH, 1_000),
        "Backbone config": (BACKBONE_DIR / "config.json", 100),
        "v2 topic metrics": (V2_TOPIC_DIR / "metrics.json", 100),
        "v2 topic weights": (V2_TOPIC_DIR / "model_state.pt", 1_000_000),
        "v2 topic tokenizer": (V2_TOPIC_DIR / "tokenizer" / "tokenizer.json", 100),
        "v2 gate metrics": (V2_GATE_DIR / "metrics.json", 100),
        "v2 gate weights": (V2_GATE_DIR / "model_state.pt", 1_000_000),
        "v2 gate tokenizer": (V2_GATE_DIR / "tokenizer" / "tokenizer.json", 100),
        "SQLite database": (DB_PATH, 1_000),
    }
    for name, (path, minimum) in required_files.items():
        present = path.exists() and path.is_file() and path.stat().st_size >= minimum
        checks.append(check(name, present, str(path.relative_to(ROOT))))

    app_text = APP_PATH.read_text(encoding="utf-8")
    source_expectations = {
        "Default v2 topic path": "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42" in app_text,
        "Default v2 gate path": "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42" in app_text,
        "Topic path override retained": "THESIS_TOPIC_MODEL_DIR" in app_text,
        "Gate path override retained": "THESIS_GATE_MODEL_DIR" in app_text,
        "v2 claim and checkpoint-only output": (
            "v2 five-seed controlled comparison" in app_text
            and "deployment safety guard" not in app_text
            and "positive review safety guard" not in app_text
        ),
    }
    for name, passed in source_expectations.items():
        checks.append(check(name, passed, "app_upgrade.py"))

    compile_result = subprocess.run(
        [sys.executable, "-m", "compileall", str(APP_PATH), str(ROOT / "scripts" / "register_v2_deployment_status.py")],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    checks.append(
        check(
            "Python compile",
            compile_result.returncode == 0,
            (compile_result.stdout + compile_result.stderr).strip() or "ok",
        )
    )

    literals = extract_literal_assignments(
        APP_PATH,
        {"COMPLAINT_LABELS", "MULTILINGUAL_TOPIC_CUES", "POSITIVE_REVIEW_CUES", "NEGATIVE_REVIEW_CUES"},
    )
    checks.append(
        check(
            "Application label set",
            literals.get("COMPLAINT_LABELS") == LABELS,
            ";".join(literals.get("COMPLAINT_LABELS", [])),
        )
    )
    checks.append(
        check(
            "Valid Chinese deployment cues",
            "不干净" in literals.get("MULTILINGUAL_TOPIC_CUES", {}).get("cleanliness", [])
            and "服务很慢" in literals.get("MULTILINGUAL_TOPIC_CUES", {}).get("service", []),
            "UTF-8 Chinese cues found",
        )
    )
    checks.append(
        check(
            "Valid Malay deployment cues",
            "tidak bersih" in literals.get("MULTILINGUAL_TOPIC_CUES", {}).get("cleanliness", [])
            and "staf lambat" in literals.get("MULTILINGUAL_TOPIC_CUES", {}).get("service", []),
            "Malay cues found",
        )
    )

    torch.set_num_threads(2)
    bundle = load_bundle(V2_TOPIC_DIR, V2_GATE_DIR)
    case_rows = []
    for case in CASES:
        row = run_case(bundle, case, literals)
        case_rows.append(row)
        checks.append(check(f"UTF-8 multilingual case {case.case_id}", row["passed"], f"gate={row['deployed_gate']}; labels={row['deployed_labels']}"))

    checks.extend(database_checks())
    streamlit = run_streamlit_check()
    checks.append(check("Streamlit default-path HTTP 200", streamlit["passed"], streamlit["detail"]))
    write_report(checks, case_rows)

    summary = {"total": len(checks), "passed": sum(bool(item["passed"]) for item in checks)}
    summary["failed"] = summary["total"] - summary["passed"]
    print(json.dumps(summary, indent=2))
    if summary["failed"]:
        failed = [item for item in checks if not item["passed"]]
        print(json.dumps(failed, ensure_ascii=False, indent=2))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
