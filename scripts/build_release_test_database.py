from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "db" / "reviews.db"

TOPIC_PATH = "models/my_tourxlm_r_ml_path_ab_native_malay_v2_seed42/seed_42"
GATE_PATH = "models/my_tourxlm_r_gate_path_ab_native_malay_v2_seed42/seed_42"

TOPIC_SHA256 = "F3C3319FC87682B5B00E76C13D1056F55D488C585BD53CEE9003CF7B1D5379A7"
GATE_SHA256 = "7B0980BFDD86BDFB917889EE10F6B72B784F187B8645B076E717756F901D2F14"
TOPIC_METRICS_SHA256 = "51EC1C24FE533B569C97004A3133FD4EBD6D6DAAC97D8AB07194029CDEC17B08"
GATE_METRICS_SHA256 = "2B79147BADEC2C7776C81449C8BE8D66EBC9F8CE4837710C5ED69BF7998022A6"


SCHEMA = """
CREATE TABLE raw_reviews (
    review_uid TEXT PRIMARY KEY, review_id INTEGER, source_review_id TEXT,
    text_hash TEXT, text TEXT, rating REAL, label TEXT, date TEXT,
    platform TEXT, source_file TEXT, location TEXT, item_name TEXT,
    country TEXT, lang_raw TEXT, lang_prob REAL, lang_group TEXT,
    lang_group_simple TEXT, final_lang TEXT, is_mixed INTEGER,
    owner_reply_text TEXT, owner_reply_date TEXT,
    inserted_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE theme_predictions (
    review_uid TEXT PRIMARY KEY, review_id INTEGER, broad_theme TEXT,
    topic INTEGER, topic_confidence REAL, manual_topic_name TEXT,
    topic_broad_theme TEXT, cleanliness_rule_strength REAL,
    scam_rule_strength REAL, support_rule_strength REAL,
    booking_rule_strength REAL, cleanliness_rule_hit INTEGER,
    predicted_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE complaint_state_predictions (
    review_uid TEXT PRIMARY KEY, review_id INTEGER, complaint_state TEXT,
    complaint_score REAL, unresolved_score REAL, escalation_score REAL,
    state_reason TEXT, owner_reply_present INTEGER, complaint_terms TEXT,
    unresolved_terms TEXT, escalation_terms TEXT, support_terms TEXT,
    evidence_terms TEXT, primary_emotion TEXT, secondary_emotion TEXT,
    emotion_confidence REAL, emotion_evidence_terms TEXT,
    predicted_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE governance_signals (
    review_uid TEXT PRIMARY KEY, review_id INTEGER, date TEXT, platform TEXT,
    item_name TEXT, location TEXT, broad_theme TEXT, complaint_state TEXT,
    primary_emotion TEXT, trend_status TEXT, stakeholder TEXT,
    priority_level TEXT, priority_score REAL, recommended_action TEXT,
    reasoning_snippet TEXT, generated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE governance_theme_summary (
    broad_theme TEXT, review_count INTEGER, unresolved_count INTEGER,
    high_priority_count INTEGER, mean_priority_score REAL
);
CREATE TABLE refresh_metadata (
    key TEXT PRIMARY KEY, value TEXT, updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE thesis_v2_deployment_status (
    key TEXT PRIMARY KEY, value TEXT NOT NULL, note TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE thesis_p2_evidence_status (key TEXT, value TEXT);
CREATE TABLE human_feedback (
    feedback_id TEXT PRIMARY KEY, review_uid TEXT, review_text TEXT,
    model_version TEXT, gate_prediction TEXT, complaint_probability REAL,
    predicted_labels TEXT, corrected_labels TEXT, topic_scores TEXT,
    user_decision TEXT, correction_reason TEXT, user_role TEXT,
    reviewer_name TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE release_fixture_metadata (
    key TEXT PRIMARY KEY, value TEXT NOT NULL
);
"""


V2_STATUS = {
    "v2_positioning": "main_controlled_claim_and_deployed_pipeline",
    "v2_xlmr_ml_controlled_macro_f1_5seed": "0.6924",
    "v2_my_tourxlm_r_ml_controlled_macro_f1_5seed": "0.7122",
    "v2_controlled_macro_f1_delta": "+0.0198",
    "v2_controlled_macro_f1_ci95": "[0.0074, 0.0322]",
    "v2_controlled_seed_wins": "5/5",
    "deployed_topic_model_dir": TOPIC_PATH,
    "deployed_gate_model_dir": GATE_PATH,
    "final_integration_status": "pass",
    "deployed_topic_model_sha256": TOPIC_SHA256,
    "deployed_gate_model_sha256": GATE_SHA256,
    "deployed_topic_metrics_sha256": TOPIC_METRICS_SHA256,
    "deployed_gate_metrics_sha256": GATE_METRICS_SHA256,
}

P2_STATUS = {
    "active_model": "MY-TourXLM-R-ML v2 seed-42 topic checkpoint",
    "active_model_path": TOPIC_PATH,
    "active_gate_model": "MY-TourXLM-R v2 seed-42 no-complaint gate",
    "active_gate_model_path": GATE_PATH,
    "active_pipeline": "complete v2 gate + v2 topic pipeline",
    "v2_main_claim": "Controlled-test macro-F1 0.7122 versus 0.6924; delta +0.0198; 95% CI [0.0074, 0.0322]; 5/5 matched seeds favour MY-TourXLM-R-ML.",
    "historical_round9_model": "MY-TourXLM-R-ML Round 9 len256 ep12 seed42",
    "historical_round9_model_path": "models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42",
}


def build_database(output: Path, force: bool) -> None:
    output = output.resolve()
    if output.exists():
        if not force:
            raise FileExistsError(f"Refusing to overwrite {output}; pass --force to rebuild it.")
        output.unlink()

    output.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(output) as connection:
        connection.executescript(SCHEMA)
        connection.executemany(
            "INSERT INTO thesis_v2_deployment_status (key, value, note, updated_at) VALUES (?, ?, ?, ?)",
            [(key, value, "Public metadata-only release fixture", timestamp) for key, value in V2_STATUS.items()],
        )
        connection.executemany(
            "INSERT INTO thesis_p2_evidence_status (key, value) VALUES (?, ?)",
            list(P2_STATUS.items()),
        )
        connection.executemany(
            "INSERT INTO release_fixture_metadata (key, value) VALUES (?, ?)",
            [
                ("fixture_type", "metadata_only_public_test_fixture"),
                ("contains_raw_reviews", "false"),
                ("generated_at", timestamp),
            ],
        )
        connection.commit()

    print(f"Created metadata-only release database: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the public metadata-only SQLite test fixture.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_database(args.output, args.force)


if __name__ == "__main__":
    main()
