from __future__ import annotations

import json
import shutil
import zipfile
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STAMP = date.today().isoformat()
ARCHIVE_ROOT = ROOT / "archives"
P1_ARCHIVE = ARCHIVE_ROOT / f"P1_archive_{STAMP}"
P2_ARCHIVE = ARCHIVE_ROOT / f"P2_archive_{STAMP}"
DEMO_STAGING = ARCHIVE_ROOT / f"round11_demo_package_{STAMP}"
DEMO_ZIP = ARCHIVE_ROOT / f"round11_demo_package_{STAMP}.zip"
P2_ZIP = ARCHIVE_ROOT / f"P2_archive_{STAMP}.zip"


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def zip_path(source: Path, target_zip: Path) -> None:
    if target_zip.exists():
        target_zip.unlink()
    with zipfile.ZipFile(target_zip, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        if source.is_dir():
            for path in source.rglob("*"):
                if path.is_file():
                    zf.write(path, path.relative_to(source.parent))
        else:
            zf.write(source, source.name)


def build_p1_archive() -> None:
    P1_ARCHIVE.mkdir(parents=True, exist_ok=True)
    p1_files = [
        ROOT / "YANG_JIONG_P1_final.docx",
        ROOT / "YANG_JIONG_P1.docx",
        ROOT / "YANG_JIONG_P1_final.prerqro_backup.docx",
        ROOT / "YANG_JIONG_P1_final.pre_sp_fix_backup.docx",
    ]
    for file in p1_files:
        copy_file(file, P1_ARCHIVE / file.name)
    manifest = {
        "archive_type": "P1 frozen document archive",
        "created": STAMP,
        "rule": "P1 files are stored only. They are not modified by the P2 packaging workflow.",
        "files": [file.name for file in p1_files if file.exists()],
    }
    (P1_ARCHIVE / "P1_ARCHIVE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def build_p2_archive() -> None:
    P2_ARCHIVE.mkdir(parents=True, exist_ok=True)
    p2_files = [
        ROOT / "P2_WORKING_MODEL_STATUS_2026-05-17.md",
        ROOT / "P2_ROUND11_MODEL_STATUS_2026-05-17.md",
        ROOT / "docs" / "P2_CHAPTERS_4_TO_6_ROUND9_ROUND11_DRAFT_2026-05-17.md",
        ROOT / "thesis_drafts" / "YANG_JIONG_P2_chapters_4_to_6_round9_round11_UM_template_format_2026-05-17.docx",
        ROOT / "thesis_drafts" / "P2_final_software_engineering_materials_2026-05-17.docx",
        ROOT / "thesis_drafts" / "P2_final_software_engineering_materials_pack_2026-05-17.zip",
    ]
    for file in p2_files:
        copy_file(file, P2_ARCHIVE / file.name)
    copy_tree(ROOT / "docs" / "software_engineering_materials", P2_ARCHIVE / "software_engineering_materials")
    copy_file(ROOT / "software_testing" / "ROUND11_DEMO_TEST_REPORT.md", P2_ARCHIVE / "software_testing" / "ROUND11_DEMO_TEST_REPORT.md")
    copy_file(ROOT / "software_testing" / "round11_demo_test_results.json", P2_ARCHIVE / "software_testing" / "round11_demo_test_results.json")
    manifest = {
        "archive_type": "P2 working archive",
        "created": STAMP,
        "main_statistical_claim": "Round 9 MY-TourXLM-R-ML vs XLM-R-ML",
        "deployment_model": "Round 11 two-stage Streamlit pipeline",
        "rule": "P2 materials are kept separate from P1. P1 docx files are not modified.",
    }
    (P2_ARCHIVE / "P2_ARCHIVE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    zip_path(P2_ARCHIVE, P2_ZIP)


def build_demo_package() -> None:
    if DEMO_STAGING.exists():
        shutil.rmtree(DEMO_STAGING)
    DEMO_STAGING.mkdir(parents=True)

    top_level_files = [
        "app_upgrade.py",
        "config.py",
        "complaint_state.py",
        "emotion_layer.py",
        "governance_engine.py",
        "review_lab_analysis.py",
        "review_store.py",
        "supervised_model_support.py",
        "time_intelligence.py",
        "requirements.txt",
    ]
    for name in top_level_files:
        copy_file(ROOT / name, DEMO_STAGING / name)

    copy_tree(ROOT / "pipelines", DEMO_STAGING / "pipelines")
    # Keep only the active SQLite database, not historical backups.
    copy_file(ROOT / "data" / "db" / "reviews.db", DEMO_STAGING / "data" / "db" / "reviews.db")

    model_paths = [
        ROOT / "models" / "mbert_main_v1",
        ROOT / "models" / "my_tourxlm_r",
        ROOT / "models" / "round11_no_complaint_gate_my_tourxlm_r_seed42",
        ROOT / "models" / "round11_multilabel_my_tourxlm_r_ml_seed42",
        ROOT / "models" / "complaint_state_supervised_linear_svc.joblib",
        ROOT / "models" / "theme_routing_supervised_linear_svc.joblib",
    ]
    for path in model_paths:
        if path.is_dir():
            copy_tree(path, DEMO_STAGING / path.relative_to(ROOT))
        else:
            copy_file(path, DEMO_STAGING / path.relative_to(ROOT))

    copy_tree(ROOT / "docs" / "software_engineering_materials", DEMO_STAGING / "docs" / "software_engineering_materials")
    copy_file(ROOT / "software_testing" / "ROUND11_DEMO_TEST_REPORT.md", DEMO_STAGING / "software_testing" / "ROUND11_DEMO_TEST_REPORT.md")
    copy_file(ROOT / "software_testing" / "round11_demo_test_results.json", DEMO_STAGING / "software_testing" / "round11_demo_test_results.json")

    readme = """# Round 11 Demo Package

This package contains the runnable Streamlit prototype for the P2 stage.

## What This Package Contains

- `app_upgrade.py`: final Streamlit demo.
- `data/db/reviews.db`: SQLite database used by the dashboard.
- `models/mbert_main_v1`: sentiment model used by the review lab.
- `models/my_tourxlm_r`: domain adapted encoder backbone.
- `models/round11_no_complaint_gate_my_tourxlm_r_seed42`: no complaint gate.
- `models/round11_multilabel_my_tourxlm_r_ml_seed42`: multi label complaint topic model.
- `docs/software_engineering_materials`: architecture figure, screenshots, database tables, and model evidence.
- `software_testing`: Round 11 demo testing evidence.

## Run

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app_upgrade.py
```

The first prediction can be slow on CPU because the app loads two transformer models. For a live demo, open the app first and run one warm up review before presenting.

## Thesis Position

Round 9 remains the main statistical research claim. Round 11 is the deployed prototype pipeline.
"""
    (DEMO_STAGING / "README_RUN_ROUND11_DEMO.md").write_text(readme, encoding="utf-8")
    (DEMO_STAGING / "run_demo.bat").write_text(
        "@echo off\r\nstreamlit run app_upgrade.py\r\n",
        encoding="utf-8",
    )
    manifest = {
        "package_type": "Round 11 runnable Streamlit demo",
        "created": STAMP,
        "contains_p1_document": False,
        "contains_7007_assignment": False,
        "research_claim": "Round 9",
        "deployment_pipeline": "Round 11",
    }
    (DEMO_STAGING / "DEMO_PACKAGE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    zip_path(DEMO_STAGING, DEMO_ZIP)


def main() -> None:
    build_p1_archive()
    build_p2_archive()
    build_demo_package()
    print(f"P1 archive: {P1_ARCHIVE}")
    print(f"P2 archive: {P2_ARCHIVE}")
    print(f"P2 zip: {P2_ZIP} ({P2_ZIP.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"Demo staging: {DEMO_STAGING}")
    print(f"Demo zip: {DEMO_ZIP} ({DEMO_ZIP.stat().st_size / 1024 / 1024:.2f} MB)")


if __name__ == "__main__":
    main()
