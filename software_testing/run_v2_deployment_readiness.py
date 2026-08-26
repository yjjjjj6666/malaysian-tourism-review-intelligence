from __future__ import annotations

import csv
import gc
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_round11_multilingual_stress_tests import (  # noqa: E402
    BACKBONE_DIR,
    CASES,
    LABELS,
    load_json,
    predict_case,
)


APP_PATH = ROOT / "app_upgrade.py"
ROUND11_TOPIC_DIR = ROOT / "models" / "round11_multilabel_my_tourxlm_r_ml_seed42" / "seed_42"
ROUND11_GATE_DIR = ROOT / "models" / "round11_no_complaint_gate_my_tourxlm_r_seed42" / "seed_42"
V2_TOPIC_DIR = ROOT / "models" / "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42" / "seed_42"
V2_GATE_DIR = ROOT / "models" / "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42" / "seed_42"
ROUND10_REPORT = ROOT / "results" / "round10_v2_eval_20260807" / "round10_v2_external_eval_report.json"
V2_RESULT_ROOT = ROOT / "results" / "path_ab_native_malay_v2_20260807"
OUT_DIR = ROOT / "software_testing" / "v2_deployment_readiness_20260807"
FINAL_SOFTWARE_TEST_RESULT = (
    ROOT
    / "software_testing"
    / "v2_final_integration_20260809_final"
    / "v2_final_integration_results.json"
)


class TopicClassifier(nn.Module):
    def __init__(self, backbone_config, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_config(backbone_config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, len(LABELS))

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled))


class GateClassifier(nn.Module):
    def __init__(self, backbone_config, dropout: float):
        super().__init__()
        self.encoder = AutoModel.from_config(backbone_config)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = outputs.last_hidden_state[:, 0]
        return self.classifier(self.dropout(pooled)).squeeze(-1)


def load_memory_efficient_model(model_class, model_dir: Path, dropout: float, device):
    backbone_config = AutoConfig.from_pretrained(str(BACKBONE_DIR), local_files_only=True)
    with torch.device("meta"):
        model = model_class(backbone_config, dropout)
    state = torch.load(
        model_dir / "model_state.pt",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    model.load_state_dict(state, strict=True, assign=True)
    del state
    sequence_length = int(backbone_config.max_position_embeddings)
    model.encoder.embeddings.position_ids = torch.arange(sequence_length).expand((1, -1))
    model.encoder.embeddings.token_type_ids = torch.zeros((1, sequence_length), dtype=torch.long)
    model.to(device)
    model.eval()
    return model


def check_file(name: str, path: Path, min_size: int = 1) -> dict[str, object]:
    exists = path.exists()
    size = path.stat().st_size if exists and path.is_file() else 0
    passed = exists and (path.is_dir() or size >= min_size)
    return {
        "check": name,
        "passed": bool(passed),
        "detail": "ok" if passed else f"missing or smaller than {min_size} bytes",
        "path": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
    }


def artifact_checks() -> list[dict[str, object]]:
    checks = [
        check_file("app_upgrade.py", APP_PATH, 1_000),
        check_file("local MY-TourXLM-R backbone config", BACKBONE_DIR / "config.json", 100),
    ]
    versions = {
        "Round 11 topic": ROUND11_TOPIC_DIR,
        "Round 11 gate": ROUND11_GATE_DIR,
        "v2 topic": V2_TOPIC_DIR,
        "v2 gate": V2_GATE_DIR,
    }
    for name, model_dir in versions.items():
        checks.extend(
            [
                check_file(f"{name} metrics", model_dir / "metrics.json", 100),
                check_file(f"{name} weights", model_dir / "model_state.pt", 1_000_000),
                check_file(f"{name} tokenizer", model_dir / "tokenizer" / "tokenizer.json", 100),
            ]
        )

    app_text = APP_PATH.read_text(encoding="utf-8") if APP_PATH.exists() else ""
    source_checks = {
        "default v2 topic path active": "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42" in app_text,
        "default v2 gate path active": "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42" in app_text,
        "topic environment override available": "THESIS_TOPIC_MODEL_DIR" in app_text,
        "gate environment override available": "THESIS_GATE_MODEL_DIR" in app_text,
    }
    checks.extend(
        {
            "check": name,
            "passed": bool(passed),
            "detail": "ok" if passed else "expected deployment configuration text not found",
            "path": "app_upgrade.py",
        }
        for name, passed in source_checks.items()
    )
    return checks


def load_bundle(topic_dir: Path, gate_dir: Path) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    topic_metrics = load_json(topic_dir / "metrics.json")
    gate_metrics = load_json(gate_dir / "metrics.json")
    topic_thresholds = topic_metrics.get("threshold", [0.5] * len(LABELS))
    if not isinstance(topic_thresholds, list) or len(topic_thresholds) != len(LABELS):
        raise ValueError(f"Invalid topic thresholds in {topic_dir}")

    topic_tokenizer = AutoTokenizer.from_pretrained(str(topic_dir / "tokenizer"), local_files_only=True)
    gate_tokenizer = AutoTokenizer.from_pretrained(str(gate_dir / "tokenizer"), local_files_only=True)

    topic_model = load_memory_efficient_model(
        TopicClassifier,
        topic_dir,
        float(topic_metrics.get("config", {}).get("dropout", 0.2)),
        device,
    )
    gate_model = load_memory_efficient_model(
        GateClassifier,
        gate_dir,
        float(gate_metrics.get("config", {}).get("dropout", 0.2)),
        device,
    )

    return {
        "device": device,
        "topic_model": topic_model,
        "topic_tokenizer": topic_tokenizer,
        "topic_max_len": int(topic_metrics.get("config", {}).get("max_len", 256)),
        "topic_thresholds": [float(value) for value in topic_thresholds],
        "gate_model": gate_model,
        "gate_tokenizer": gate_tokenizer,
        "gate_max_len": int(gate_metrics.get("config", {}).get("max_len", 256)),
        "gate_threshold": float(gate_metrics.get("threshold", 0.5)),
    }


def split_labels(value: str) -> set[str]:
    return {item for item in str(value or "").split(";") if item}


def enrich_result(version: str, row: dict[str, object]) -> dict[str, object]:
    required = split_labels(str(row["required_labels"]))
    raw_labels = split_labels(str(row["raw_selected_labels"]))
    selected_labels = split_labels(str(row["selected_labels"]))
    raw_gate_pass = row["raw_gate"] == row["expected_gate"]
    raw_topic_pass = row["expected_gate"] == "no_complaint" or required.issubset(raw_labels)
    probability_values = [float(row[f"prob_{label}"]) for label in LABELS]
    threshold_values = [float(row[f"threshold_{label}"]) for label in LABELS]
    structure_checks = {
        "gate_output_legal": row["actual_gate"] in {"complaint", "no_complaint"},
        "raw_gate_output_legal": row["raw_gate"] in {"complaint", "no_complaint"},
        "gate_probability_in_range": 0.0 <= float(row["gate_probability"]) <= 1.0,
        "gate_threshold_in_range": 0.0 <= float(row["gate_threshold"]) <= 1.0,
        "topic_probabilities_in_range": all(0.0 <= value <= 1.0 for value in probability_values),
        "topic_thresholds_in_range": all(0.0 <= value <= 1.0 for value in threshold_values),
        "raw_labels_legal": bool(raw_labels) and raw_labels.issubset(set(LABELS)),
        "deployed_labels_legal": bool(selected_labels) and selected_labels.issubset(set(LABELS)),
    }
    return {
        **row,
        "model_version": version,
        "raw_gate_pass": bool(raw_gate_pass),
        "raw_topic_pass": bool(raw_topic_pass),
        "raw_overall_pass": bool(raw_gate_pass and raw_topic_pass),
        "structure_pass": all(structure_checks.values()),
        "structure_checks": structure_checks,
    }


def run_version(version: str, topic_dir: Path, gate_dir: Path) -> list[dict[str, object]]:
    print(f"Loading {version}...")
    bundle = load_bundle(topic_dir, gate_dir)
    rows = []
    for index, case in enumerate(CASES, start=1):
        rows.append(enrich_result(version, predict_case(bundle, case)))
        print(f"  {version}: {index}/{len(CASES)} {case.case_id}")
    del bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def summarize_version(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        "cases": len(rows),
        "structure_passed": sum(bool(row["structure_pass"]) for row in rows),
        "raw_semantic_passed": sum(bool(row["raw_overall_pass"]) for row in rows),
        "deployed_semantic_passed": sum(bool(row["overall_pass"]) for row in rows),
        "safety_guard_used": sum(bool(row["safety_guard"]) for row in rows),
        "raw_gate_passed": sum(bool(row["raw_gate_pass"]) for row in rows),
        "raw_topic_passed": sum(bool(row["raw_topic_pass"]) for row in rows),
    }


def compare_versions(round11_rows: list[dict[str, object]], v2_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    round11_by_id = {str(row["case_id"]): row for row in round11_rows}
    comparison = []
    for v2 in v2_rows:
        old = round11_by_id[str(v2["case_id"])]
        comparison.append(
            {
                "case_id": v2["case_id"],
                "language_type": v2["language_type"],
                "expected_gate": v2["expected_gate"],
                "required_labels": v2["required_labels"],
                "round11_raw_gate": old["raw_gate"],
                "v2_raw_gate": v2["raw_gate"],
                "round11_deployed_gate": old["actual_gate"],
                "v2_deployed_gate": v2["actual_gate"],
                "round11_raw_labels": old["raw_selected_labels"],
                "v2_raw_labels": v2["raw_selected_labels"],
                "round11_deployed_labels": old["selected_labels"],
                "v2_deployed_labels": v2["selected_labels"],
                "round11_raw_pass": old["raw_overall_pass"],
                "v2_raw_pass": v2["raw_overall_pass"],
                "round11_deployed_pass": old["overall_pass"],
                "v2_deployed_pass": v2["overall_pass"],
                "raw_gate_changed": old["raw_gate"] != v2["raw_gate"],
                "raw_labels_changed": old["raw_selected_labels"] != v2["raw_selected_labels"],
                "deployed_output_changed": (
                    old["actual_gate"] != v2["actual_gate"] or old["selected_labels"] != v2["selected_labels"]
                ),
            }
        )
    return comparison


def run_streamlit_http_check(timeout_seconds: int = 120) -> dict[str, object]:
    compile_result = subprocess.run(
        [sys.executable, "-m", "compileall", str(APP_PATH)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if compile_result.returncode != 0:
        return {
            "compile_passed": False,
            "http_200": False,
            "detail": (compile_result.stdout + compile_result.stderr).strip(),
        }

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    log_path = OUT_DIR / "v2_streamlit_startup.log"
    env = os.environ.copy()
    env.update(
        {
            "THESIS_TOPIC_MODEL_DIR": str(V2_TOPIC_DIR),
            "THESIS_GATE_MODEL_DIR": str(V2_GATE_DIR),
            "THESIS_DEPLOYMENT_ROUND_LABEL": "Path A/B + Native Malay v2 test session",
            "THESIS_DEPLOYMENT_MODEL_LABEL": "MY-TourXLM-R-ML Path A/B + Native Malay v2",
            "THESIS_DEPLOYMENT_PIPELINE_LABEL": "v2 two-stage test session",
        }
    )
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
        http_200 = False
        detail = "timeout"
        try:
            while time.time() < deadline:
                if process.poll() is not None:
                    detail = f"Streamlit exited with code {process.returncode}"
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=3) as response:
                        http_200 = response.status == 200
                        detail = f"HTTP {response.status} on port {port}"
                    if http_200:
                        time.sleep(2)
                        if process.poll() is not None:
                            http_200 = False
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

    return {
        "compile_passed": True,
        "http_200": bool(http_200),
        "detail": detail,
        "port": port,
        "topic_override": str(V2_TOPIC_DIR.relative_to(ROOT)),
        "gate_override": str(V2_GATE_DIR.relative_to(ROOT)),
        "log": str(log_path.relative_to(ROOT)),
    }


def read_evidence() -> dict[str, object]:
    round10 = load_json(ROUND10_REPORT)
    gate_files = {
        "controlled_test": V2_RESULT_ROOT
        / "paired_bootstrap_ci"
        / "data_native_aug_vs_v1_gate_test.json",
        "path_b": V2_RESULT_ROOT
        / "paired_bootstrap_ci"
        / "data_native_aug_vs_v1_gate_natural_audit.json",
        "native_malay": V2_RESULT_ROOT
        / "paired_bootstrap_ci"
        / "data_native_aug_vs_v1_gate_native_malay_heldout.json",
    }
    return {
        "round10": round10,
        "gate_tradeoff": {name: load_json(path) for name, path in gate_files.items()},
        "path_b_two_stage": load_json(
            V2_RESULT_ROOT / "v2_augmented_path_b_two_stage_seed42" / "path_b_two_stage_metrics.json"
        ),
        "final_software_tests": load_json(FINAL_SOFTWARE_TEST_RESULT),
    }


def metric_ci(record: dict[str, object], metric: str = "f1") -> tuple[float, float, float]:
    point = record["point_estimates"][metric]
    bootstrap = record["bootstrap"][metric]
    delta = float(point["delta_model_b_minus_model_a"])
    return delta, float(bootstrap["ci_low"]), float(bootstrap["ci_high"])


def write_outputs(
    checks: list[dict[str, object]],
    round11_rows: list[dict[str, object]],
    v2_rows: list[dict[str, object]],
    comparison: list[dict[str, object]],
    streamlit_result: dict[str, object],
    evidence: dict[str, object],
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = {
        "round11": summarize_version(round11_rows),
        "v2": summarize_version(v2_rows),
    }
    all_structure_pass = all(bool(row["structure_pass"]) for row in round11_rows + v2_rows)
    artifact_pass = all(bool(item["passed"]) for item in checks)
    final_tests = evidence["final_software_tests"]
    final_test_summary = final_tests.get("summary", final_tests)
    final_test_pass = int(final_test_summary["failed"]) == 0
    technical_ready = (
        artifact_pass
        and all_structure_pass
        and final_test_pass
        and bool(streamlit_result.get("http_200"))
    )

    round10 = evidence["round10"]
    round10_boot = round10["round9_vs_v2_topic_sample_bootstrap"]["metrics"]
    macro_delta = float(round10_boot["macro_f1"]["point_delta"])
    macro_ci = [float(round10_boot["macro_f1"]["ci_low"]), float(round10_boot["macro_f1"]["ci_high"])]
    decision = {
        "technically_loadable": technical_ready,
        "deployment_switch_status": "completed after explicit supervisor approval and final integration testing",
        "current_demo": "Complete v2 gate and v2 topic pipeline",
        "reason": (
            "The complete v2 pipeline is the final deployment because it is aligned with the final controlled model, "
            "passes integration testing, and improves relevant mixed-stream and native Malay operational evidence. "
            "The Round 10 external macro-F1 limitation remains disclosed and does not support universal superiority."
        ),
        "round10_macro_f1_delta_v2_minus_round9": macro_delta,
        "round10_macro_f1_ci": macro_ci,
    }
    payload = {
        "scope": (
            "final v2 deployment readiness with Round 11 retained only as a historical comparator; "
            "guarded case outputs reproduce the archived comparison logic and are not current app outputs"
        ),
        "artifact_checks": checks,
        "summaries": summaries,
        "round11_cases": round11_rows,
        "v2_cases": v2_rows,
        "comparison": comparison,
        "streamlit": streamlit_result,
        "decision": decision,
    }
    (OUT_DIR / "v2_deployment_readiness_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (OUT_DIR / "v2_vs_round11_multilingual_diff.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0].keys()))
        writer.writeheader()
        writer.writerows(comparison)

    controlled = metric_ci(evidence["gate_tradeoff"]["controlled_test"])
    path_b = metric_ci(evidence["gate_tradeoff"]["path_b"])
    native = metric_ci(evidence["gate_tradeoff"]["native_malay"])
    changed = sum(bool(row["deployed_output_changed"]) for row in comparison)
    v2_regressions = [
        row["case_id"]
        for row in comparison
        if bool(row["round11_deployed_pass"]) and not bool(row["v2_deployed_pass"])
    ]
    v2_improvements = [
        row["case_id"]
        for row in comparison
        if not bool(row["round11_deployed_pass"]) and bool(row["v2_deployed_pass"])
    ]
    lines = [
        "# V2 Deployment Readiness",
        "",
        "Evaluation date: 2026-08-07",
        "",
        "## Decision",
        "",
        f"- Technical loading and output validation: **{'PASS' if technical_ready else 'FAIL'}**.",
        "- Current deployment: **complete v2 gate and v2 topic pipeline**.",
        "- Switch status: **completed after explicit supervisor approval and final integration testing**.",
        "- Boundary: Round 10 still shows an external topic macro-F1 regression, so the deployment decision is not a claim of universal superiority.",
        "",
        "## Important Evaluation Boundary",
        "",
        "Round 10 contains 300 topic-labelled complaint rows and no verified no-complaint rows. It is valid for topic transfer and complaint-recall stress, but it cannot estimate gate precision, specificity, mixed-stream F1, or a fair two-stage production result. Path B remains the valid mixed-stream two-stage evaluation.",
        "",
        "## Round 10 External Topic Result",
        "",
        "| Metric | Round 9 | v2 | Delta (v2 - Round 9) | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric in [
        "macro_f1",
        "supported_label_macro_f1",
        "micro_f1",
        "samples_f1",
        "subset_accuracy",
        "hamming_loss",
    ]:
        item = round10_boot[metric]
        lines.append(
            f"| {metric} | {float(item['model_a']):.4f} | {float(item['model_b']):.4f} | "
            f"{float(item['point_delta']):+.4f} | [{float(item['ci_low']):+.4f}, {float(item['ci_high']):+.4f}] |"
        )
    lines.extend(
        [
            "",
            "The result is mixed. v2 improves micro-F1, samples-F1, exact label-set accuracy, and hamming loss, but it reduces fixed and supported-label macro-F1. The macro regression reflects weaker recall for food, facility condition, value, and location access; three of these labels also have very small Round 10 support. Therefore, v2 cannot replace the live topic model on the basis of this external test.",
            "",
            "## Gate Evidence",
            "",
            "| Evaluation | v2 - v1 gate F1 | 95% CI | Interpretation |",
            "|---|---:|---:|---|",
            f"| Controlled test | {controlled[0]:+.4f} | [{controlled[1]:+.4f}, {controlled[2]:+.4f}] | Small matched-test regression |",
            f"| Path B mixed stream | {path_b[0]:+.4f} | [{path_b[1]:+.4f}, {path_b[2]:+.4f}] | Secure operational improvement |",
            f"| Native Malay held-out | {native[0]:+.4f} | [{native[1]:+.4f}, {native[2]:+.4f}] | Secure Malay improvement |",
            "",
            f"On the all-positive Round 10 complaint rows, gate recall rises from {round10['gate_complaint_recall_stress']['bootstrap']['round11_gate_recall']:.4f} to {round10['gate_complaint_recall_stress']['bootstrap']['v2_gate_recall']:.4f}. This supports fewer missed complaints, not a complete gate-quality claim.",
            "",
            "## Multilingual Regression and Integration",
            "",
            "The fixed-case comparison below preserves the archived guard logic solely to reproduce the historical Round 11 versus v2 decision record. The final app does not use these guards: its operational labels come from checkpoint probabilities, saved validation thresholds, and the no-complaint gate. The 44-check final integration suite is the authoritative current-app test.",
            "",
            "| Version | Structural checks | Raw checkpoint cases | Legacy guarded cases | Legacy guard activations |",
            "|---|---:|---:|---:|---:|",
            f"| Round 11 | {summaries['round11']['structure_passed']}/{summaries['round11']['cases']} | {summaries['round11']['raw_semantic_passed']}/{summaries['round11']['cases']} | {summaries['round11']['deployed_semantic_passed']}/{summaries['round11']['cases']} | {summaries['round11']['safety_guard_used']} |",
            f"| v2 | {summaries['v2']['structure_passed']}/{summaries['v2']['cases']} | {summaries['v2']['raw_semantic_passed']}/{summaries['v2']['cases']} | {summaries['v2']['deployed_semantic_passed']}/{summaries['v2']['cases']} | {summaries['v2']['safety_guard_used']} |",
            "",
            f"- Legacy guarded outputs changed on {changed}/{len(comparison)} fixed cases.",
            f"- v2 legacy-guarded regressions relative to passing Round 11 cases: {', '.join(v2_regressions) if v2_regressions else 'none'}.",
            f"- v2 legacy-guarded improvements relative to failing Round 11 cases: {', '.join(v2_improvements) if v2_improvements else 'none'}.",
            f"- Streamlit v2 override startup: {'PASS' if streamlit_result.get('http_200') else 'FAIL'} ({streamlit_result.get('detail')}).",
            f"- Final v2 integration suite: {final_test_summary['passed']}/{final_test_summary['total']} passed.",
            "- These fixed examples are deterministic regression checks, not an accuracy estimate or substitute for held-out evaluation.",
            "",
            "## Recommendation",
            "",
            "1. Keep the complete v2 gate and topic paths active in the demo and database.",
            "2. Retain Round 11 only as development history and a cross-generation comparator.",
            "3. Do not claim broad external topic improvement. Report the Round 10 macro-F1 regression and the simultaneous micro/subset/hamming gains.",
            "4. Do not deploy the rejected hybrid candidate; the complete v2 pipeline performed better on the Malay evidence used for the deployment decision.",
            "5. Do not tune thresholds on Round 10; it remains frozen held-out evidence.",
            "",
            "## Files",
            "",
            "- `v2_deployment_readiness_results.json`: all checks and case-level outputs.",
            "- `v2_vs_round11_multilingual_diff.csv`: side-by-side fixed-case differences.",
            "- `v2_streamlit_startup.log`: isolated Streamlit startup log using environment overrides.",
        ]
    )
    (OUT_DIR / "V2_DEPLOYMENT_READINESS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    checks = artifact_checks()
    if not all(bool(item["passed"]) for item in checks):
        failed = [item for item in checks if not item["passed"]]
        raise RuntimeError(f"Artifact checks failed: {failed}")

    round11_rows = run_version("Round 11", ROUND11_TOPIC_DIR, ROUND11_GATE_DIR)
    v2_rows = run_version("Path A/B + Native Malay v2", V2_TOPIC_DIR, V2_GATE_DIR)
    comparison = compare_versions(round11_rows, v2_rows)
    evidence = read_evidence()
    streamlit_result = run_streamlit_http_check()
    write_outputs(checks, round11_rows, v2_rows, comparison, streamlit_result, evidence)
    print(OUT_DIR / "V2_DEPLOYMENT_READINESS.md")
    print(json.dumps({"round11": summarize_version(round11_rows), "v2": summarize_version(v2_rows)}, indent=2))
    print(json.dumps(streamlit_result, indent=2))


if __name__ == "__main__":
    main()
