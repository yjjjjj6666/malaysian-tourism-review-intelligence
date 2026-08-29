from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAX_GIT_FILE_BYTES = 100 * 1024 * 1024
TEXT_EXTENSIONS = {
    ".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".csv", ".cff", ".example"
}
SECRET_PATTERNS = {
    "OpenAI-style API key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    "Google API key": re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    "private key": re.compile(r"BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY"),
}
REQUIRED = [
    "README.md",
    "DATA_AND_MODEL_ACCESS.md",
    "REPRODUCIBILITY.md",
    "MODEL_MANIFEST.json",
    "app_upgrade.py",
    "config.py",
    "data/db/reviews.db",
    "results/upgrade_app_reviews_enriched.parquet",
    "results/upgrade_governance_theme_summary.csv",
    "models/my_tourxlm_r/config.json",
    "software_testing/run_v2_final_integration_tests.py",
    "docs/thesis/YANG_JIONG_COMPLETE_P2_FOR_SUPERVISOR_REVIEW_2026-08-09.docx",
    "docs/defense/YANG_JIONG_P2_FINAL_DEFENSE_PRESENTATION_2026-08-29.pptx",
    "docs/defense/YANG_JIONG_P2_FINAL_10_TO_15_MIN_SCRIPT_AND_DEMO_2026-08-29.docx",
    "docs/defense/YANG_JIONG_P2_FINAL_DEFENSE_QA_BANK_2026-08-09.docx",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def tracked_candidate_files() -> list[Path]:
    ignored_parts = {".git", ".venv", "__pycache__", ".runtime_cache"}
    return [
        path
        for path in ROOT.rglob("*")
        if path.is_file() and not ignored_parts.intersection(path.relative_to(ROOT).parts)
    ]


def is_release_weight(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    return (
        relative.parts
        and relative.parts[0] == "models"
        and path.name in {"model_state.pt", "model.safetensors", "pytorch_model.bin"}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the GitHub release snapshot.")
    parser.add_argument("--require-models", action="store_true")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    checks: list[dict[str, object]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    for relative in REQUIRED:
        add(f"required: {relative}", (ROOT / relative).exists(), relative)

    files = tracked_candidate_files()
    oversized = [
        str(path.relative_to(ROOT))
        for path in files
        if not is_release_weight(path) and path.stat().st_size >= MAX_GIT_FILE_BYTES
    ]
    add("no regular Git file reaches 100 MiB", not oversized, "; ".join(oversized) or "none")

    secret_hits: list[str] = []
    for path in files:
        if path.suffix.lower() not in TEXT_EXTENSIONS and path.name not in {"env.example"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                secret_hits.append(f"{path.relative_to(ROOT)} ({label})")
    add("no credential pattern in release text", not secret_hits, "; ".join(secret_hits) or "none")

    row_level_prediction_files = [
        str(path.relative_to(ROOT))
        for path in files
        if path.name.endswith("predictions.csv")
    ]
    add(
        "no row-level model prediction export in public snapshot",
        not row_level_prediction_files,
        "; ".join(row_level_prediction_files) or "none",
    )

    app_text = (ROOT / "app_upgrade.py").read_text(encoding="utf-8")
    for marker in ["0.7122", "0.6924", "0.0198", "0.0074", "0.0322"]:
        add(f"app evidence marker: {marker}", marker in app_text, marker)

    manifest = json.loads((ROOT / "MODEL_MANIFEST.json").read_text(encoding="utf-8"))
    add("model manifest has three models", len(manifest.get("models", [])) == 3, str(len(manifest.get("models", []))))
    for model in manifest.get("models", []):
        weight = ROOT / model["weight_path"]
        if args.require_models:
            exists = weight.exists()
            add(f"model exists: {model['name']}", exists, str(weight.relative_to(ROOT)))
            if exists:
                actual = sha256(weight)
                add(f"model hash: {model['name']}", actual == model["weight_sha256"], actual)

    database = ROOT / "data" / "db" / "reviews.db"
    if database.exists():
        with sqlite3.connect(database) as connection:
            tables = {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            add(
                "release database is marked as a public fixture",
                "release_fixture_metadata" in tables,
                ", ".join(sorted(tables)),
            )
            raw_count = (
                connection.execute("SELECT COUNT(*) FROM raw_reviews").fetchone()[0]
                if "raw_reviews" in tables
                else -1
            )
            add("release database contains no raw review rows", raw_count == 0, str(raw_count))

    demo_manifest_path = ROOT / "results" / "upgrade_export_manifest.json"
    demo_manifest = json.loads(demo_manifest_path.read_text(encoding="utf-8"))
    add(
        "dashboard export is explicitly synthetic",
        demo_manifest.get("release_fixture") is True
        and demo_manifest.get("contains_real_review_text") is False,
        json.dumps(demo_manifest, ensure_ascii=False),
    )

    passed = sum(item["passed"] for item in checks)
    summary = {
        "total": len(checks),
        "passed": passed,
        "failed": len(checks) - passed,
        "all_passed": passed == len(checks),
        "models_required": args.require_models,
    }
    payload = {"summary": summary, "checks": checks}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if not summary["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
