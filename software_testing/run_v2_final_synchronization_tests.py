from __future__ import annotations

import ast
import hashlib
import json
import re
import sqlite3
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app_upgrade.py"
DB = ROOT / "data" / "db" / "reviews.db"
TOPIC_DIR = ROOT / "models" / "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42" / "seed_42"
GATE_DIR = ROOT / "models" / "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42" / "seed_42"
RESULT_DIR = ROOT / "results" / "path_ab_native_malay_v2_20260807"
P2_DOCX = ROOT / "docs" / "thesis" / "YANG_JIONG_COMPLETE_P2_FOR_SUPERVISOR_REVIEW_2026-08-09.docx"
INTEGRATION_JSON = ROOT / "software_testing" / "v2_final_integration_20260809_final" / "v2_final_integration_results.json"
STRESS_JSON = ROOT / "software_testing" / "v2_demo_stress_20260809_final" / "v2_demo_stress_results.json"
E2E_JSON = ROOT / "software_testing" / "v2_demo_e2e_20260809_final" / "v2_demo_e2e_results.json"
OUT_DIR = ROOT / "software_testing" / "v2_final_synchronization_20260809_final"
LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def app_literals() -> dict[str, object]:
    tree = ast.parse(APP.read_text(encoding="utf-8"), filename=str(APP))
    wanted = {"COMPLAINT_LABELS", "V2_CONTROLLED_EVIDENCE", "VERIFIED_DEMO_EXAMPLES"}
    values: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            values[target.id] = ast.literal_eval(node.value)
    return values


def docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml").decode("utf-8")
    return " ".join(re.sub(r"<[^>]+>", " ", xml).split())


def add(checks: list[dict[str, object]], name: str, passed: bool, detail: str = "") -> None:
    checks.append({"check": name, "passed": bool(passed), "detail": str(detail)})


def close(actual: float, expected: float, tolerance: float = 0.00005) -> bool:
    return abs(float(actual) - float(expected)) <= tolerance


def deployed_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, object]] = []
    required = [
        APP,
        DB,
        TOPIC_DIR / "model_state.pt",
        TOPIC_DIR / "metrics.json",
        GATE_DIR / "model_state.pt",
        GATE_DIR / "metrics.json",
        P2_DOCX,
        INTEGRATION_JSON,
        STRESS_JSON,
        E2E_JSON,
    ]
    for path in required:
        add(checks, f"Required artifact: {path.name}", path.exists() and path.stat().st_size > 0, path.relative_to(ROOT))

    literals = app_literals()
    app_text = APP.read_text(encoding="utf-8")
    topic_metrics = load_json(TOPIC_DIR / "metrics.json")
    gate_metrics = load_json(GATE_DIR / "metrics.json")
    aggregate = load_json(RESULT_DIR / "v2_augmented_topic_5seed" / "aggregate_summary.json")
    bootstrap = load_json(RESULT_DIR / "paired_bootstrap_ci" / "architecture_my_vs_xlmr_topic_test.json")
    manifest = load_json(RESULT_DIR / "ARTIFACT_INGEST_MANIFEST.json")
    integration = load_json(INTEGRATION_JSON)
    stress = load_json(STRESS_JSON)
    e2e = load_json(E2E_JSON)
    thesis_text = docx_text(P2_DOCX)

    app_evidence = literals["V2_CONTROLLED_EVIDENCE"]
    my_mean = aggregate["my_tourxlm_r_ml"]["test_macro_f1_mean"]
    baseline_mean = aggregate["xlmr_ml"]["test_macro_f1_mean"]
    point_delta = bootstrap["point_estimates"]["macro_f1"]["delta_model_b_minus_model_a"]
    bootstrap_macro = bootstrap["bootstrap"]["macro_f1"]
    seed_wins = bootstrap["seed_wins_macro_f1"]

    add(checks, "Application labels match topic checkpoint", literals["COMPLAINT_LABELS"] == topic_metrics["labels"] == LABELS, ";".join(LABELS))
    add(checks, "Topic checkpoint uses seven per-label thresholds", len(topic_metrics["threshold"]) == len(LABELS), topic_metrics["threshold"])
    add(checks, "Gate checkpoint threshold is valid", 0 < float(gate_metrics["threshold"]) < 1, gate_metrics["threshold"])
    add(checks, "Application main MY result matches source", close(app_evidence["my_tourxlm_r_macro_f1"], my_mean), f"app={app_evidence['my_tourxlm_r_macro_f1']}; source={my_mean}")
    add(checks, "Application baseline result matches source", close(app_evidence["xlmr_macro_f1"], baseline_mean), f"app={app_evidence['xlmr_macro_f1']}; source={baseline_mean}")
    add(checks, "Application delta matches source", close(app_evidence["delta"], point_delta), f"app={app_evidence['delta']}; source={point_delta}")
    add(checks, "Application CI lower bound matches source", close(app_evidence["ci_low"], bootstrap_macro["ci_low"]), bootstrap_macro["ci_low"])
    add(checks, "Application CI upper bound matches source", close(app_evidence["ci_high"], bootstrap_macro["ci_high"]), bootstrap_macro["ci_high"])
    add(checks, "Application seed wins match source", app_evidence["seed_wins"] == f"{seed_wins['wins']}/5", seed_wins)
    add(checks, "Default app topic path is v2", "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42" in app_text, TOPIC_DIR)
    add(checks, "Default app gate path is v2", "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42" in app_text, GATE_DIR)
    add(
        checks,
        "Operational outputs use checkpoint thresholds without rule override",
        "deployment safety guard" not in app_text and "positive review safety guard" not in app_text,
        "Lexical cues are explanation-only.",
    )
    add(checks, "Verified example gallery covers trilingual use", "English + Chinese + Malay" in literals["VERIFIED_DEMO_EXAMPLES"], len(literals["VERIFIED_DEMO_EXAMPLES"]))

    topic_hash = sha256_file(TOPIC_DIR / "model_state.pt")
    gate_hash = sha256_file(GATE_DIR / "model_state.pt")
    with sqlite3.connect(DB) as connection:
        v2_status = dict(connection.execute("SELECT key, value FROM thesis_v2_deployment_status"))
        p2_status = dict(connection.execute("SELECT key, value FROM thesis_p2_evidence_status"))
        duplicate_p2_keys = connection.execute(
            "SELECT key, COUNT(*) FROM thesis_p2_evidence_status GROUP BY key HAVING COUNT(*) > 1"
        ).fetchall()

    add(checks, "Database topic path matches deployed app path", deployed_path(v2_status["deployed_topic_model_dir"]) == TOPIC_DIR.resolve(), v2_status["deployed_topic_model_dir"])
    add(checks, "Database gate path matches deployed app path", deployed_path(v2_status["deployed_gate_model_dir"]) == GATE_DIR.resolve(), v2_status["deployed_gate_model_dir"])
    add(checks, "Database topic weight hash matches file", v2_status["deployed_topic_model_sha256"] == topic_hash, topic_hash)
    add(checks, "Database gate weight hash matches file", v2_status["deployed_gate_model_sha256"] == gate_hash, gate_hash)
    add(checks, "P2 evidence active topic is v2", p2_status.get("active_model_path") == TOPIC_DIR.relative_to(ROOT).as_posix(), p2_status.get("active_model_path"))
    add(checks, "P2 evidence active gate is v2", p2_status.get("active_gate_model_path") == GATE_DIR.relative_to(ROOT).as_posix(), p2_status.get("active_gate_model_path"))
    add(checks, "P2 evidence has no duplicate keys", not duplicate_p2_keys, duplicate_p2_keys)
    add(checks, "Round 9 is explicitly preserved as history", "round9" in p2_status.get("historical_round9_model_path", "").lower(), p2_status.get("historical_round9_model_path"))
    add(checks, "Ingest manifest confirms model/report hash matching", manifest["model_verification"]["model_report_metrics_hash_match"] and manifest["model_verification"]["model_report_test_prediction_hash_match"], manifest["model_verification"])

    add(checks, "Official integration suite remains 44/44", integration["summary"] == {"total": 44, "passed": 44, "failed": 0, "all_passed": True}, integration["summary"])
    add(checks, "Stress suite remains 12/12", stress["summary"]["stress_total"] == 12 and stress["summary"]["stress_passed"] == 12 and stress["summary"]["stress_failed"] == 0, stress["summary"])
    add(checks, "Browser end-to-end suite passes", e2e["summary"]["all_passed"], e2e["summary"])
    add(checks, "Database integration status is pass", v2_status.get("final_integration_status") == "pass", v2_status.get("final_integration_status"))

    doc_expectations = [
        "0.7122",
        "0.6924",
        "[0.0074, 0.0322]",
        "44 final integration checks",
        "FINAL_V2_INTEGRATION_TEST_REPORT.md",
        "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42",
        "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42",
    ]
    for expectation in doc_expectations:
        add(checks, f"Final P2 cites: {expectation}", expectation in thesis_text, expectation)

    screenshot_count = len(list((ROOT / "software_testing" / "v2_demo_e2e_20260809_final" / "screenshots").glob("*.png")))
    add(checks, "Final browser screenshots are present", screenshot_count >= 8, screenshot_count)

    passed = sum(bool(item["passed"]) for item in checks)
    summary = {
        "total": len(checks),
        "passed": passed,
        "failed": len(checks) - passed,
        "all_passed": passed == len(checks),
        "topic_model_sha256": topic_hash,
        "gate_model_sha256": gate_hash,
    }
    payload = {"summary": summary, "checks": checks}
    (OUT_DIR / "v2_final_synchronization_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Final v2 Synchronization Report",
        "",
        f"Result: **{passed}/{len(checks)} checks passed; {len(checks) - passed} failed**.",
        "",
        "This report verifies that the deployed files, database records, application labels and metrics, source experiment outputs, current P2 report, integration suite, stress suite, and browser suite refer to the same v2 system.",
        "",
        f"- Topic model SHA-256: `{topic_hash}`",
        f"- Gate model SHA-256: `{gate_hash}`",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    lines.extend(
        f"| {item['check']} | {'PASS' if item['passed'] else 'FAIL'} | {item['detail'].replace('|', '/')} |"
        for item in checks
    )
    (OUT_DIR / "FINAL_V2_SYNCHRONIZATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
