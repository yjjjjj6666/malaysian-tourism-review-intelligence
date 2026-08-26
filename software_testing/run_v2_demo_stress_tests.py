from __future__ import annotations

import ast
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = Path(__file__).resolve().parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from run_v2_deployment_readiness import (  # noqa: E402
    LABELS,
    V2_GATE_DIR,
    V2_TOPIC_DIR,
    load_bundle,
)


APP_PATH = ROOT / "app_upgrade.py"
OUT_DIR = TEST_DIR / "v2_demo_stress_20260809_final"


@dataclass(frozen=True)
class StressCase:
    case_id: str
    category: str
    text: str
    repeat_check: bool = False


CASES = [
    StressCase(
        "LONG_EN",
        "maximum-length English",
        " ".join(["The room was dirty, service was slow, and parking was difficult."] * 90),
        True,
    ),
    StressCase(
        "LONG_ZH",
        "maximum-length Chinese",
        "。".join(["房间有异味，厕所不干净，员工服务很慢"] * 90),
        True,
    ),
    StressCase(
        "LONG_MS",
        "maximum-length Malay",
        " ".join(["Bilik berbau, tandas tidak bersih, dan staf lambat membantu."] * 90),
        True,
    ),
    StressCase(
        "TRILINGUAL",
        "English Chinese Malay code mix",
        "The breakfast was cold，服务很慢，parking susah，dan tandas tidak bersih.",
    ),
    StressCase(
        "CONTRAST_RECOVERY",
        "complaint followed by recovery",
        "The toilet was dirty and service was slow, but the manager apologized and fixed everything later.",
    ),
    StressCase(
        "POSITIVE_ONLY",
        "positive guard",
        "Great location, easy parking, clean room, and very helpful staff.",
    ),
    StressCase(
        "EMOJI_UNICODE",
        "emoji and Unicode punctuation",
        "😡 Room smelled bad — 服务很慢；parking susah!!! 🅿️",
    ),
    StressCase(
        "HTML_LITERAL",
        "HTML and script-like literal text",
        "<script>alert('test')</script> The room was dirty and staff were rude.",
    ),
    StressCase(
        "NUMERIC_BOOKING",
        "booking identifiers and numbers",
        "Booking #MY-2026-88421 failed twice; refund RM487 is still pending.",
    ),
    StressCase(
        "SHORT_MS",
        "very short Malay complaint",
        "Terlalu mahal.",
    ),
    StressCase(
        "PUNCTUATION_ONLY",
        "non-empty punctuation input",
        "!!! ??? ...",
    ),
    StressCase(
        "WHITESPACE_NORMALIZATION",
        "irregular whitespace",
        "The\troom\nwas   dirty,    and staff\twere slow.",
    ),
]


def extract_literals() -> dict[str, object]:
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))
    wanted = {
        "COMPLAINT_LABELS",
        "MULTILINGUAL_TOPIC_CUES",
        "POSITIVE_REVIEW_CUES",
        "NEGATIVE_REVIEW_CUES",
    }
    values: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            values[target.id] = ast.literal_eval(node.value)
    return values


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


def matched_hints(text: str, cues: dict[str, list[str]]) -> list[str]:
    lowered = text.lower()
    return [label for label, terms in cues.items() if any(term.lower() in lowered for term in terms)]


def looks_positive(text: str, positives: list[str], negatives: list[str]) -> bool:
    lowered = text.lower()
    positive_hits = sum(1 for term in positives if term.lower() in lowered)
    negative_hits = sum(1 for term in negatives if term.lower() in lowered)
    return positive_hits >= 2 and negative_hits == 0


def infer(bundle: dict[str, object], text: str, literals: dict[str, object]) -> dict[str, object]:
    device = bundle["device"]
    started = time.perf_counter()
    gate_encoded = encode(bundle["gate_tokenizer"], text, bundle["gate_max_len"], device)
    topic_encoded = encode(bundle["topic_tokenizer"], text, bundle["topic_max_len"], device)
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
    hints = matched_hints(text, literals["MULTILINGUAL_TOPIC_CUES"])
    positive_only = looks_positive(
        text,
        literals["POSITIVE_REVIEW_CUES"],
        literals["NEGATIVE_REVIEW_CUES"],
    )
    deployed_gate = raw_gate
    deployed_labels = list(raw_labels)
    if deployed_gate == "no_complaint":
        deployed_labels = []

    elapsed = time.perf_counter() - started
    finite = math.isfinite(gate_probability) and all(math.isfinite(value) for value in topic_probabilities)
    legal = set(deployed_labels).issubset(set(LABELS))
    bounded = 0.0 <= gate_probability <= 1.0 and all(0.0 <= value <= 1.0 for value in topic_probabilities)
    return {
        "gate": deployed_gate,
        "gate_probability": round(gate_probability, 6),
        "labels": deployed_labels,
        "topic_probabilities": [round(value, 6) for value in topic_probabilities],
        "review_hints": hints,
        "positive_language_cues": positive_only,
        "finite": finite,
        "bounded": bounded,
        "legal_labels": legal,
        "latency_seconds": round(elapsed, 4),
        "passed": bool(finite and bounded and legal),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    literals = extract_literals()
    app_text = APP_PATH.read_text(encoding="utf-8")
    source_checks = {
        "tabs_present": "st.tabs(" in app_text,
        "json_and_csv_downloads_present": app_text.count("download_button(") >= 4,
        "no_stale_round5_python_identifiers": "ROUND5_" not in app_text and "load_round5_database_status" not in app_text,
        "checkpoint_thresholds_are_operational_output": (
            "deployment safety guard" not in app_text and "positive review safety guard" not in app_text
        ),
        "label_set_matches_model": literals.get("COMPLAINT_LABELS") == LABELS,
        "valid_utf8_chinese_cues": "不干净" in literals.get("MULTILINGUAL_TOPIC_CUES", {}).get("cleanliness", []),
        "valid_malay_cues": "tidak bersih" in literals.get("MULTILINGUAL_TOPIC_CUES", {}).get("cleanliness", []),
    }

    torch.set_num_threads(2)
    bundle = load_bundle(V2_TOPIC_DIR, V2_GATE_DIR)
    rows = []
    for case in CASES:
        first = infer(bundle, case.text, literals)
        deterministic = True
        if case.repeat_check:
            second = infer(bundle, case.text, literals)
            deterministic = (
                first["gate"] == second["gate"]
                and first["labels"] == second["labels"]
                and first["topic_probabilities"] == second["topic_probabilities"]
            )
        row = {
            "case_id": case.case_id,
            "category": case.category,
            "characters": len(case.text),
            **first,
            "deterministic": deterministic,
        }
        row["passed"] = bool(row["passed"] and deterministic)
        rows.append(row)

    latencies = [float(row["latency_seconds"]) for row in rows]
    passed = sum(bool(row["passed"]) for row in rows)
    summary = {
        "stress_total": len(rows),
        "stress_passed": passed,
        "stress_failed": len(rows) - passed,
        "source_checks": source_checks,
        "source_checks_passed": all(source_checks.values()),
        "median_latency_seconds": round(statistics.median(latencies), 4),
        "max_latency_seconds": round(max(latencies), 4),
    }
    payload = {"summary": summary, "cases": rows}
    (OUT_DIR / "v2_demo_stress_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# v2 Demo Stress Test Report",
        "",
        f"Result: **{passed}/{len(rows)} stress cases passed**.",
        "",
        "These checks cover long multilingual input, code mixing, Unicode, punctuation, irregular whitespace, "
        "script-like literal text, output legality, probability bounds, and deterministic repeated inference.",
        "They are robustness checks, not an additional accuracy estimate.",
        "",
        "## Source Checks",
        "",
    ]
    lines.extend(f"- {'PASS' if value else 'FAIL'}: {name}" for name, value in source_checks.items())
    lines.extend(
        [
            "",
            "## Runtime",
            "",
            f"- Median inference latency: {summary['median_latency_seconds']} seconds per case.",
            f"- Maximum inference latency: {summary['max_latency_seconds']} seconds per case.",
            "",
            "## Cases",
            "",
            "| Case | Category | Result | Gate | Labels | Latency (s) |",
            "|---|---|---|---|---|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['case_id']} | {row['category']} | {'PASS' if row['passed'] else 'FAIL'} | "
            f"{row['gate']} | {';'.join(row['labels'])} | {row['latency_seconds']} |"
        )
    (OUT_DIR / "V2_DEMO_STRESS_TEST_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["source_checks_passed"] or summary["stress_failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
