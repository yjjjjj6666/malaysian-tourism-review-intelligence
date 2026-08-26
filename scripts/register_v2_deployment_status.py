from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DB_TARGET


TOPIC_DIR = (
    PROJECT_ROOT
    / "models"
    / "my_tourxlm_r_ml_path_ab_native_malay_v2_seed42"
    / "seed_42"
)
GATE_DIR = (
    PROJECT_ROOT
    / "models"
    / "my_tourxlm_r_gate_path_ab_native_malay_v2_seed42"
    / "seed_42"
)
INTEGRATION_REPORT = (
    PROJECT_ROOT
    / "software_testing"
    / "v2_final_integration_20260807"
    / "v2_final_integration_results.json"
)


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def sync_current_p2_evidence(connection: sqlite3.Connection, updated_at: str) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS thesis_p2_evidence_status (
            key TEXT,
            value TEXT
        )
        """
    )
    topic_path = TOPIC_DIR.relative_to(PROJECT_ROOT).as_posix()
    gate_path = GATE_DIR.relative_to(PROJECT_ROOT).as_posix()
    rows = [
        ("active_model", "MY-TourXLM-R-ML v2 seed-42 topic checkpoint"),
        ("active_model_path", topic_path),
        ("active_gate_model", "MY-TourXLM-R v2 seed-42 no-complaint gate"),
        ("active_gate_model_path", gate_path),
        ("active_pipeline", "complete v2 gate + v2 topic pipeline"),
        (
            "v2_main_claim",
            "Controlled-test macro-F1 0.7122 versus 0.6924; delta +0.0198; "
            "95% CI [0.0074, 0.0322]; 5/5 matched seeds favour MY-TourXLM-R-ML.",
        ),
        ("historical_round9_model", "MY-TourXLM-R-ML Round 9 len256 ep12 seed42"),
        (
            "historical_round9_model_path",
            "models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42",
        ),
        ("deployment_synced_at", updated_at),
    ]
    keys = [key for key, _ in rows]
    connection.executemany(
        "DELETE FROM thesis_p2_evidence_status WHERE key = ?",
        [(key,) for key in keys],
    )
    connection.executemany(
        "INSERT INTO thesis_p2_evidence_status(key, value) VALUES (?, ?)",
        rows,
    )


def main() -> None:
    if str(DB_TARGET).startswith(("postgresql://", "postgres://")):
        raise RuntimeError("This registration script currently targets the local SQLite thesis database.")

    topic_metrics = load_json(TOPIC_DIR / "metrics.json")
    gate_metrics = load_json(GATE_DIR / "metrics.json")
    integration = load_json(INTEGRATION_REPORT)
    integration_summary = integration.get("summary", {})
    integration_passed = bool(integration_summary.get("all_passed"))
    integration_total = int(integration_summary.get("total", 0) or 0)
    integration_pass_count = int(integration_summary.get("passed", 0) or 0)
    updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    topic_weight_hash = sha256_file(TOPIC_DIR / "model_state.pt")
    gate_weight_hash = sha256_file(GATE_DIR / "model_state.pt")
    topic_metrics_hash = sha256_file(TOPIC_DIR / "metrics.json")
    gate_metrics_hash = sha256_file(GATE_DIR / "metrics.json")

    rows = [
        (
            "supervisor_decision",
            "approved_complete_v2",
            "Supervisor approved v2 as the final controlled claim and the complete v2 gate plus v2 topic pipeline for deployment.",
        ),
        (
            "v2_positioning",
            "main_controlled_claim_and_deployed_pipeline",
            "Round 9 and Round 11 remain development history; they are not the final active model roles.",
        ),
        ("v2_xlmr_ml_controlled_macro_f1_5seed", "0.6924", "Five-seed mean on the frozen v2 controlled test."),
        ("v2_my_tourxlm_r_ml_controlled_macro_f1_5seed", "0.7122", "Five-seed mean on the same frozen v2 controlled test."),
        ("v2_controlled_macro_f1_delta", "+0.0198", "MY-TourXLM-R-ML minus direct XLM-R-ML."),
        ("v2_controlled_macro_f1_ci95", "[0.0074, 0.0322]", "Paired bootstrap confidence interval; it excludes zero."),
        ("v2_controlled_seed_wins", "5/5", "All five matched seeds favour MY-TourXLM-R-ML."),
        (
            "v2_topic_test_macro_f1_seed42",
            str(topic_metrics.get("test", {}).get("macro_f1", "")),
            "Seed-42 operational checkpoint metric; it is not the five-seed headline value.",
        ),
        (
            "v2_topic_test_subset_accuracy_seed42",
            str(topic_metrics.get("test", {}).get("subset_accuracy", "")),
            "Seed-42 operational checkpoint metric.",
        ),
        (
            "v2_gate_test_f1_seed42",
            str(gate_metrics.get("test", {}).get("f1", "")),
            "Seed-42 operational checkpoint metric.",
        ),
        (
            "v2_gate_path_b_f1_seed42",
            str(gate_metrics.get("natural_audit", {}).get("f1", "")),
            "Path B is a locked same-domain public-source mixed stream with complaint and no-complaint rows.",
        ),
        (
            "v2_path_b_two_stage_macro_f1_seed42",
            "0.5605",
            "Seed-42 operational comparison on 789 Path B rows; not a five-seed claim.",
        ),
        (
            "v2_native_malay_two_stage_macro_f1_seed42",
            "0.4821",
            "Permanent 150-row native Malay held-out set; label support is highly imbalanced.",
        ),
        (
            "v2_round10_external_macro_f1_seed42",
            "0.3403",
            "Complaint-only two-stage result. Round 10 shows mixed domain-shift evidence and has no gate negatives.",
        ),
        (
            "v2_annotation_pilot_masi_alpha",
            "0.7553 [0.7246, 0.7856]",
            "Four-annotator blind 400-item pilot only; this is not a corpus-wide agreement score.",
        ),
        (
            "public_dataset_p2_scope",
            "approved_sufficient_for_p2",
            "Current public-dataset evaluation and feature-wise comparison are sufficient for P2; benchmark release work is deferred.",
        ),
        ("deployed_topic_model_dir", str(TOPIC_DIR), "Default Streamlit topic checkpoint."),
        ("deployed_gate_model_dir", str(GATE_DIR), "Default Streamlit no-complaint gate checkpoint."),
        (
            "deployed_topic_model_sha256",
            topic_weight_hash,
            "SHA-256 fingerprint of the deployed topic model_state.pt file.",
        ),
        (
            "deployed_gate_model_sha256",
            gate_weight_hash,
            "SHA-256 fingerprint of the deployed gate model_state.pt file.",
        ),
        (
            "deployed_topic_metrics_sha256",
            topic_metrics_hash,
            "SHA-256 fingerprint of the deployed topic metrics.json file.",
        ),
        (
            "deployed_gate_metrics_sha256",
            gate_metrics_hash,
            "SHA-256 fingerprint of the deployed gate metrics.json file.",
        ),
        (
            "final_integration_status",
            "pass" if integration_passed else "pending",
            f"Final default-path integration checks: {integration_pass_count}/{integration_total} passed."
            if integration_total
            else "Final default-path integration report has not been generated yet.",
        ),
    ]

    db_path = Path(DB_TARGET)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS thesis_v2_deployment_status (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                note TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.executemany(
            """
            INSERT INTO thesis_v2_deployment_status(key, value, note, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                note = excluded.note,
                updated_at = excluded.updated_at
            """,
            [(*row, updated_at) for row in rows],
        )
        sync_current_p2_evidence(connection, updated_at)
        connection.commit()

    print(f"Registered {len(rows)} v2 deployment rows in {db_path}")
    print(f"Final integration status: {'pass' if integration_passed else 'pending'}")


if __name__ == "__main__":
    main()
