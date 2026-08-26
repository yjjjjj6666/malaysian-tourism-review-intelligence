from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DB_TARGET, PROJECT_ROOT


OUT_DIR = PROJECT_ROOT / "docs" / "software_engineering_materials"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"

ROUND9_STATUS = PROJECT_ROOT / "P2_WORKING_MODEL_STATUS_2026-05-17.md"
ROUND11_TOPIC_METRICS = PROJECT_ROOT / "models" / "round11_multilabel_my_tourxlm_r_ml_seed42" / "seed_42" / "metrics.json"
ROUND11_GATE_METRICS = PROJECT_ROOT / "models" / "round11_no_complaint_gate_my_tourxlm_r_seed42" / "seed_42" / "metrics.json"
USER_STUDY_SUMMARY = PROJECT_ROOT / "results" / "round9_user_study" / "round9_user_study_summary.json"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def db_inventory() -> pd.DataFrame:
    rows = []
    db_path = Path(DB_TARGET)
    with sqlite3.connect(db_path) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        for (table_name,) in tables:
            try:
                row_count = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
            except Exception:
                row_count = None
            columns = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            column_names = [col[1] for col in columns]
            rows.append(
                {
                    "table_name": table_name,
                    "row_count": row_count,
                    "column_count": len(column_names),
                    "key_columns_or_notes": ", ".join(column_names[:8]),
                }
            )
    return pd.DataFrame(rows)


def write_architecture_svg() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="900" viewBox="0 0 1500 900">
  <defs>
    <marker id="arrow" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto" markerUnits="strokeWidth">
      <path d="M2,2 L10,6 L2,10 z" fill="#1f2937"/>
    </marker>
    <style>
      .title { font: 700 34px Georgia, serif; fill: #0f172a; }
      .subtitle { font: 18px Georgia, serif; fill: #475569; }
      .box-title { font: 700 18px Georgia, serif; fill: #0f172a; }
      .box-text { font: 15px Georgia, serif; fill: #1f2937; }
      .small { font: 13px Georgia, serif; fill: #475569; }
      .box { fill: #f8fafc; stroke: #334155; stroke-width: 1.8; rx: 18; }
      .accent { fill: #ecfeff; stroke: #0891b2; stroke-width: 2; rx: 18; }
      .claim { fill: #fff7ed; stroke: #ea580c; stroke-width: 2; rx: 18; }
      .deploy { fill: #f0fdf4; stroke: #16a34a; stroke-width: 2; rx: 18; }
      .line { stroke: #1f2937; stroke-width: 2.2; fill: none; marker-end: url(#arrow); }
      .dash { stroke: #64748b; stroke-width: 1.7; fill: none; stroke-dasharray: 7 5; marker-end: url(#arrow); }
    </style>
  </defs>
  <rect width="1500" height="900" fill="#ffffff"/>
  <text x="750" y="60" text-anchor="middle" class="title">Round 11 Deployment Architecture for Malaysian Tourism Review Intelligence</text>
  <text x="750" y="94" text-anchor="middle" class="subtitle">Research claim uses Round 9; final Streamlit prototype uses the Round 11 two-stage pipeline</text>

  <rect x="60" y="150" width="220" height="145" class="box"/>
  <text x="80" y="182" class="box-title">1. Data Sources</text>
  <text x="80" y="217" class="box-text">Google Play reviews</text>
  <text x="80" y="244" class="box-text">Tripadvisor reviews</text>
  <text x="80" y="271" class="box-text">Google Reviews</text>

  <rect x="340" y="150" width="245" height="145" class="box"/>
  <text x="360" y="182" class="box-title">2. Data Store</text>
  <text x="360" y="217" class="box-text">SQLite: reviews.db</text>
  <text x="360" y="244" class="box-text">Round 9 / 10 / 11 evidence</text>
  <text x="360" y="271" class="box-text">User study summaries</text>

  <rect x="645" y="150" width="255" height="145" class="box"/>
  <text x="665" y="182" class="box-title">3. Preparation</text>
  <text x="665" y="217" class="box-text">Cleaning and deduplication</text>
  <text x="665" y="244" class="box-text">Language and domain grouping</text>
  <text x="665" y="271" class="box-text">Multi-label annotation repair</text>

  <rect x="960" y="135" width="235" height="175" class="claim"/>
  <text x="980" y="168" class="box-title">4A. Research Claim</text>
  <text x="980" y="205" class="box-text">Round 9 MY-TourXLM-R-ML</text>
  <text x="980" y="232" class="box-text">vs XLM-R-ML</text>
  <text x="980" y="259" class="box-text">CI does not cross zero</text>
  <text x="980" y="286" class="small">Used for thesis main result</text>

  <rect x="960" y="380" width="235" height="195" class="deploy"/>
  <text x="980" y="413" class="box-title">4B. Deployment Pipeline</text>
  <text x="980" y="450" class="box-text">Round 11 gate model</text>
  <text x="980" y="477" class="box-text">No complaint check</text>
  <text x="980" y="504" class="box-text">Round 11 topic model</text>
  <text x="980" y="531" class="box-text">Multi-label topics</text>
  <text x="980" y="558" class="small">Used by Streamlit demo</text>

  <rect x="1260" y="380" width="200" height="195" class="accent"/>
  <text x="1280" y="413" class="box-title">5. Streamlit UI</text>
  <text x="1280" y="450" class="box-text">Review input</text>
  <text x="1280" y="477" class="box-text">Gate result</text>
  <text x="1280" y="504" class="box-text">Topic scores</text>
  <text x="1280" y="531" class="box-text">Management response</text>
  <text x="1280" y="558" class="box-text">Evidence tables</text>

  <rect x="60" y="645" width="265" height="145" class="box"/>
  <text x="80" y="678" class="box-title">6. Evaluation</text>
  <text x="80" y="715" class="box-text">Five seeds</text>
  <text x="80" y="742" class="box-text">Paired bootstrap CI</text>
  <text x="80" y="769" class="box-text">Round 10 external stress test</text>

  <rect x="385" y="645" width="285" height="145" class="box"/>
  <text x="405" y="678" class="box-title">7. User Study</text>
  <text x="405" y="715" class="box-text">34 questionnaire records</text>
  <text x="405" y="742" class="box-text">160 task judgements</text>
  <text x="405" y="769" class="box-text">Usability and model reasonableness</text>

  <rect x="730" y="645" width="300" height="145" class="box"/>
  <text x="750" y="678" class="box-title">8. Software Engineering Evidence</text>
  <text x="750" y="715" class="box-text">Model inventory</text>
  <text x="750" y="742" class="box-text">Database tables</text>
  <text x="750" y="769" class="box-text">Testing checklist and screenshots</text>

  <path d="M280 222 L340 222" class="line"/>
  <path d="M585 222 L645 222" class="line"/>
  <path d="M900 222 L960 222" class="line"/>
  <path d="M772 295 L772 478 L960 478" class="line"/>
  <path d="M1195 478 L1260 478" class="line"/>
  <path d="M1078 310 L1078 380" class="dash"/>
  <path d="M1360 575 L1360 720 L1030 720" class="dash"/>
  <path d="M730 720 L670 720" class="dash"/>
  <path d="M385 720 L325 720" class="dash"/>
</svg>
"""
    (FIG_DIR / "round11_deployment_architecture.svg").write_text(svg, encoding="utf-8")

    mermaid = """```mermaid
flowchart LR
  A[Data Sources: Google Play, Tripadvisor, Google Reviews] --> B[(SQLite reviews.db)]
  B --> C[Cleaning, language grouping, annotation repair]
  C --> D[Round 9 MY-TourXLM-R-ML research claim]
  C --> E[Round 11 two-stage deployment pipeline]
  E --> F[No-complaint gate]
  F --> G[Multi-label complaint topic model]
  G --> H[Streamlit dashboard]
  H --> I[Topic evidence and management response]
  D --> J[Five-seed paired bootstrap CI]
  H --> K[User study and software tests]
```"""
    (FIG_DIR / "round11_deployment_architecture_mermaid.md").write_text(mermaid, encoding="utf-8")


def write_tables() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    inventory = db_inventory()
    inventory.to_csv(TABLE_DIR / "database_table_inventory.csv", index=False, encoding="utf-8-sig")

    key_tables = [
        "raw_reviews",
        "theme_predictions",
        "complaint_state_predictions",
        "governance_signals",
        "thesis_round9_model_summary",
        "thesis_round9_user_study_likert_summary",
        "thesis_round10_new_audit_like_gold",
        "thesis_round11_deployment_status",
    ]
    inventory[inventory["table_name"].isin(key_tables)].to_csv(
        TABLE_DIR / "database_key_tables_for_thesis.csv",
        index=False,
        encoding="utf-8-sig",
    )

    model_rows = []
    topic_metrics = load_json(ROUND11_TOPIC_METRICS)
    gate_metrics = load_json(ROUND11_GATE_METRICS)
    user_summary = load_json(USER_STUDY_SUMMARY)
    model_rows.extend(
        [
            {
                "component": "Round 9 research model",
                "path": "models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42",
                "role": "main statistically secure model comparison",
                "key_metric": "controlled test macro-F1 0.6877; 95% CI [0.0030, 0.0263] vs XLM-R-ML",
            },
            {
                "component": "Round 11 no-complaint gate",
                "path": "models/round11_no_complaint_gate_my_tourxlm_r_seed42/seed_42",
                "role": "first stage of deployed prototype",
                "key_metric": f"test F1 {gate_metrics.get('test', {}).get('f1', '')}",
            },
            {
                "component": "Round 11 topic model",
                "path": "models/round11_multilabel_my_tourxlm_r_ml_seed42/seed_42",
                "role": "second stage of deployed prototype",
                "key_metric": f"test macro-F1 {topic_metrics.get('test', {}).get('macro_f1', '')}",
            },
            {
                "component": "User study",
                "path": "results/round9_user_study",
                "role": "prototype usability evidence",
                "key_metric": f"{user_summary.get('questionnaire_responses', '')} questionnaire records; {user_summary.get('task_judgements', '')} task judgements",
            },
        ]
    )
    pd.DataFrame(model_rows).to_csv(TABLE_DIR / "model_and_evidence_inventory.csv", index=False, encoding="utf-8-sig")


def write_materials_markdown() -> None:
    topic_metrics = load_json(ROUND11_TOPIC_METRICS)
    gate_metrics = load_json(ROUND11_GATE_METRICS)
    user_summary = load_json(USER_STUDY_SUMMARY)

    text = f"""# Final Software Engineering Materials for P2

This folder contains the final software engineering evidence for the P2 thesis stage. It separates the research model claim from the final deployed prototype.

## 1. System Architecture

Architecture figure:

- `figures/round11_deployment_architecture.svg`
- `figures/round11_deployment_architecture_mermaid.md`

The architecture has two layers. Round 9 is the main statistical claim. Round 11 is the final deployed Streamlit pipeline.

## 2. Database

Main database:

- `data/db/reviews.db`

Generated table inventories:

- `tables/database_table_inventory.csv`
- `tables/database_key_tables_for_thesis.csv`

Important database tables include raw review storage, theme predictions, complaint state predictions, governance signals, Round 9 model summaries, user study summaries, Round 10 external audit-like records, and Round 11 deployment status.

## 3. Model Paths

| Component | Path | Role |
| --- | --- | --- |
| Round 9 research model | `models/my_tourxlm_r_ml_round9_targeted_eval_len256_ep12_seed42/seed_42` | Main statistically secure model comparison |
| Round 11 no-complaint gate | `models/round11_no_complaint_gate_my_tourxlm_r_seed42/seed_42` | First stage of deployed prototype |
| Round 11 topic model | `models/round11_multilabel_my_tourxlm_r_ml_seed42/seed_42` | Second stage of deployed prototype |

Round 11 topic model seed-42 test macro-F1: `{topic_metrics.get('test', {}).get('macro_f1', '')}`.

Round 11 gate seed-42 test F1: `{gate_metrics.get('test', {}).get('f1', '')}`.

## 4. Demo

Run the final demo with:

```bash
streamlit run app_upgrade.py
```

The demo now uses the Round 11 two-stage pipeline:

1. The no-complaint gate predicts whether the review is a complaint.
2. The multi-label topic model predicts complaint topics if the review is a complaint.
3. If the gate predicts no complaint, topic scores are still shown for manual review.

Screenshots are stored in:

- `screenshots/`

## 5. Software Testing

Testing evidence includes:

- `software_testing/SOFTWARE_TEST_REPORT.md`
- `software_testing/test_execution_results.json`
- `software_testing/ROUND5_DEMO_TEST_REPORT.md`
- `software_testing/round5_demo_test_results.json`

The current round should be described as a targeted software validation layer. It verifies that the app loads, model files exist, database evidence is registered, and the Round 11 deployment status is available.

## 6. User Study

User study folder:

- `results/round9_user_study/`

Summary:

- Questionnaire records: `{user_summary.get('questionnaire_responses', '')}`
- Task judgements: `{user_summary.get('task_judgements', '')}`
- Participant-model exact label-set agreement: `{user_summary.get('participant_model_exact_agreement_rate', '')}`
- Mean model prediction reasonableness: `{user_summary.get('mean_model_prediction_reasonable', '')}` / 5
- Mean task-level multi-label usefulness: `{user_summary.get('mean_multilabel_output_useful_task_level', '')}` / 5

## 7. Thesis Wording

Safe wording:

> Round 9 is used for the main statistical claim because it gives the strongest controlled-test significant comparison against XLM-R-ML. Round 11 is used for the final prototype because it adds a no-complaint gate and provides a more practical two-stage deployment pipeline.

Do not write that Round 11 significantly replaces Round 9. Round 11 is a deployment upgrade, not the main statistical claim.
"""
    (OUT_DIR / "README_SOFTWARE_ENGINEERING_MATERIALS.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_architecture_svg()
    write_tables()
    write_materials_markdown()
    print(OUT_DIR)


if __name__ == "__main__":
    main()
