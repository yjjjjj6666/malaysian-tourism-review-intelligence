from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DB_TARGET, REFRESH_LATEST_SUMMARY_JSON, REFRESH_LOG_DIR, REFRESH_RUNS_JSONL, ensure_phase1_dirs
from pipelines.common import PipelineSpec, build_parser, print_spec
from review_store import database_backend, initialize_database, connect, record_refresh_run, set_metadata


DEFAULT_STEP_PLAN = os.getenv("REFRESH_DEFAULT_STEPS", "02,03,07,08,09")
STEP_FILES = {
    "01": PROJECT_ROOT / "pipelines" / "01_ingest_reviews.py",
    "02": PROJECT_ROOT / "pipelines" / "02_clean_langid.py",
    "03": PROJECT_ROOT / "pipelines" / "03_build_datasets.py",
    "04": PROJECT_ROOT / "pipelines" / "04_train_baselines.py",
    "05": PROJECT_ROOT / "pipelines" / "05_finetune_transformers.py",
    "06": PROJECT_ROOT / "pipelines" / "06_theme_mining.py",
    "07": PROJECT_ROOT / "pipelines" / "07_complaint_state.py",
    "08": PROJECT_ROOT / "pipelines" / "08_time_intelligence.py",
    "09": PROJECT_ROOT / "pipelines" / "09_export_app_assets.py",
    "10": PROJECT_ROOT / "pipelines" / "10_generate_defense_assets.py",
}

SPEC = PipelineSpec(
    name="11_operational_refresh",
    description="Run a scheduler-ready operational refresh cycle and write refresh logs.",
    notebook_sections=(
        "Operational upgrade: automation-ready refresh orchestration",
        "Production support: logging, refresh metadata, and scheduler handoff",
    ),
    inputs=tuple(STEP_FILES.values()),
    outputs=(REFRESH_RUNS_JSONL, REFRESH_LATEST_SUMMARY_JSON),
)


def _parse_steps(raw_steps: str) -> list[str]:
    steps = [item.strip() for item in str(raw_steps).split(",") if item.strip()]
    invalid = [step for step in steps if step not in STEP_FILES]
    if invalid:
        raise ValueError(f"Unsupported refresh steps: {invalid}")
    return steps


def _python_executable(user_value: str | None) -> str:
    if user_value:
        return user_value
    local = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    return str(local if local.exists() else Path(sys.executable))


def _write_logs(summary: dict) -> None:
    REFRESH_LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_details_path = REFRESH_LOG_DIR / f"{summary['run_id']}.json"
    summary["details_path"] = str(run_details_path)
    run_details_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    REFRESH_LATEST_SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with REFRESH_RUNS_JSONL.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False) + "\n")


def _persist_metadata(summary: dict, db_target: str) -> None:
    initialize_database(db_target)
    with connect(db_target) as conn:
        set_metadata(conn, "last_operational_refresh_run_id", summary["run_id"])
        set_metadata(conn, "last_operational_refresh_status", summary["status"])
        set_metadata(conn, "last_operational_refresh_started_at", summary["started_at"])
        set_metadata(conn, "last_operational_refresh_ended_at", summary["ended_at"])
        set_metadata(conn, "last_operational_refresh_duration_seconds", str(summary["duration_seconds"]))
        set_metadata(conn, "last_operational_refresh_failed_step", summary["failed_step"] or "")
        record_refresh_run(
            conn,
            run_id=summary["run_id"],
            started_at=summary["started_at"],
            ended_at=summary["ended_at"],
            status=summary["status"],
            triggered_by=summary["triggered_by"],
            step_plan=",".join(summary["requested_steps"]),
            executed_steps=",".join(summary["executed_steps"]),
            failed_step=summary["failed_step"] or "",
            duration_seconds=float(summary["duration_seconds"]),
            details_path=summary["details_path"],
        )


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    parser.add_argument(
        "--steps",
        default=DEFAULT_STEP_PLAN,
        help="Comma-separated refresh steps. Default: 02,03,07,08,09",
    )
    parser.add_argument(
        "--python-exe",
        default=None,
        help="Python executable used for subprocess refresh steps.",
    )
    parser.add_argument(
        "--triggered-by",
        default="manual",
        help="Trigger source stored in the refresh log, for example manual or windows_task.",
    )
    parser.add_argument(
        "--db-path",
        default=DB_TARGET,
        help="Database destination path or PostgreSQL DATABASE_URL used for refresh logs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate the planned step list and logging path without executing any pipeline.",
    )
    args = parser.parse_args(argv)

    print_spec(SPEC)
    steps = _parse_steps(args.steps)
    python_exe = _python_executable(args.python_exe)
    run_id = f"refresh_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid4().hex[:8]}"
    started_at = datetime.now(UTC)
    step_results: list[dict[str, object]] = []
    executed_steps: list[str] = []
    failed_step = ""
    status = "SUCCESS"

    if args.dry_run:
        status = "DRY_RUN"
    else:
        for step in steps:
            script_path = STEP_FILES[step]
            command = [python_exe, str(script_path)]
            step_started = time.perf_counter()
            process = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            duration = round(time.perf_counter() - step_started, 3)
            step_record = {
                "step": step,
                "script": str(script_path),
                "command": command,
                "returncode": int(process.returncode),
                "duration_seconds": duration,
                "stdout_tail": process.stdout[-4000:],
                "stderr_tail": process.stderr[-4000:],
            }
            step_results.append(step_record)
            executed_steps.append(step)
            if process.returncode != 0:
                failed_step = step
                status = "FAILED"
                break

    ended_at = datetime.now(UTC)
    summary = {
        "run_id": run_id,
        "started_at": started_at.isoformat(),
        "ended_at": ended_at.isoformat(),
        "duration_seconds": round((ended_at - started_at).total_seconds(), 3),
        "status": status,
        "triggered_by": args.triggered_by,
        "requested_steps": steps,
        "executed_steps": executed_steps,
        "failed_step": failed_step,
        "python_executable": python_exe,
        "db_target": str(args.db_path),
        "db_backend": database_backend(args.db_path),
        "step_results": step_results,
    }
    _write_logs(summary)
    _persist_metadata(summary, args.db_path)

    print(f"Refresh run id: {run_id}")
    print(f"Status: {status}")
    print(f"Requested steps: {steps}")
    print(f"Executed steps: {executed_steps}")
    print(f"Log file: {REFRESH_LATEST_SUMMARY_JSON}")
    if failed_step:
        print(f"Failed step: {failed_step}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
