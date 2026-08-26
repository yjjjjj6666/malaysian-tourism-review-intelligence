from __future__ import annotations

import json
import shutil
import textwrap
import zipfile
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
STAMP = datetime.now().strftime("%Y-%m-%d")
BUNDLE_NAME = f"colab_upload_bundle_{STAMP}"
BUNDLE_DIR = RESULTS_DIR / BUNDLE_NAME
ZIP_PATH = RESULTS_DIR / f"{BUNDLE_NAME}.zip"


FILES_TO_COPY = [
    PROJECT_ROOT / "requirements_colab_gpu.txt",
    PROJECT_ROOT / "config.py",
    PROJECT_ROOT / "supervised_model_support.py",
    PROJECT_ROOT / "scripts" / "run_colab_thesis_bundle.py",
    PROJECT_ROOT / "pipelines" / "__init__.py",
    PROJECT_ROOT / "pipelines" / "common.py",
    PROJECT_ROOT / "pipelines" / "review_data.py",
    PROJECT_ROOT / "pipelines" / "transformer_training.py",
    PROJECT_ROOT / "pipelines" / "04_train_baselines.py",
    PROJECT_ROOT / "pipelines" / "05_finetune_transformers.py",
    PROJECT_ROOT / "pipelines" / "15_build_language_balanced_train.py",
    PROJECT_ROOT / "pipelines" / "19_train_complaint_state_supervised.py",
    PROJECT_ROOT / "pipelines" / "20_train_theme_routing_supervised.py",
    PROJECT_ROOT / "data" / "processed" / "train.csv",
    PROJECT_ROOT / "data" / "processed" / "val.csv",
    PROJECT_ROOT / "data" / "processed" / "test.csv",
    PROJECT_ROOT / "data" / "processed" / "train_language_balanced.csv",
    PROJECT_ROOT / "data" / "processed" / "dashboard_dataset.csv",
    PROJECT_ROOT / "results" / "annotation_packs" / "complaint_state_supervised_annotation_pack.csv",
    PROJECT_ROOT / "results" / "annotation_packs" / "theme_routing_supervised_annotation_pack.csv",
]


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def build_notebook() -> dict:
    cells: list[dict] = []
    cells.append(
        markdown_cell(
            textwrap.dedent(
                """
                # Thesis One-Click Colab Run

                This bundle is already packaged with the minimum code and data needed for:

                - sentiment baselines
                - transformer fine-tuning
                - complaint-state supervised baseline
                - theme-routing supervised baseline

                This notebook now:

                1. mounts Google Drive
                2. auto-locates the uploaded bundle folder
                3. changes into that folder
                4. installs dependencies
                5. runs the one-click training script
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                from google.colab import drive
                drive.mount('/content/drive', force_remount=True)
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                from pathlib import Path
                import os

                def find_bundle_root():
                    search_roots = [
                        Path('/content/drive/MyDrive'),
                        Path('/content/drive/Shareddrives'),
                    ]
                    candidates = []
                    for root in search_roots:
                        if not root.exists():
                            continue
                        for path in root.rglob('requirements_colab_gpu.txt'):
                            parent = path.parent
                            needed = {
                                parent / 'scripts' / 'run_colab_thesis_bundle.py',
                                parent / 'pipelines' / '05_finetune_transformers.py',
                                parent / 'data' / 'processed' / 'train.csv',
                                parent / 'results' / 'annotation_packs' / 'theme_routing_supervised_annotation_pack.csv',
                            }
                            if all(item.exists() for item in needed):
                                candidates.append(parent)
                    candidates = sorted(set(candidates), key=lambda p: len(str(p)))
                    if not candidates:
                        raise FileNotFoundError(
                            'Could not find the uploaded bundle folder in Google Drive. '
                            'Upload and extract the bundle first.'
                        )
                    return candidates[0]

                PROJECT_ROOT = find_bundle_root()
                os.chdir(PROJECT_ROOT)
                print("PROJECT_ROOT =", PROJECT_ROOT)
                """
            ).strip()
        )
    )
    cells.append(code_cell("!nvidia-smi"))
    cells.append(code_cell("!pip install -r requirements_colab_gpu.txt"))
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                FAST_MODE = False
                PUBLISH_DASHBOARD = False

                cmd = "python scripts/run_colab_thesis_bundle.py"
                if FAST_MODE:
                    cmd += " --skip-xlmr"
                if PUBLISH_DASHBOARD:
                    cmd += " --publish-dashboard --dashboard-model mbert"
                print(cmd)
                !$cmd
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                from pathlib import Path

                results_dir = Path("results")
                bundles = sorted(results_dir.glob("colab_thesis_bundle_*"), key=lambda p: p.stat().st_mtime, reverse=True)
                print("Latest bundle:", bundles[0] if bundles else "not found")
                """
            ).strip()
        )
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_readme() -> str:
    return textwrap.dedent(
        """
        Colab upload bundle for thesis experiments.

        Recommended usage:

        Option A:
        1. Unzip this folder on your computer.
        2. Upload the whole extracted folder to Google Drive.
        3. Open RUN_IN_COLAB.ipynb in Colab.
        4. Run all cells.

        Option B:
        1. Upload the zip to Google Drive.
        2. In a blank Colab notebook, mount Drive and unzip it:

           from google.colab import drive
           drive.mount('/content/drive')
           !unzip "/content/drive/MyDrive/colab_upload_bundle_YYYY-MM-DD.zip" -d /content/work
           %cd /content/work/colab_upload_bundle_YYYY-MM-DD
           !python scripts/run_colab_thesis_bundle.py --skip-xlmr

        Recommended:
        - extract the zip locally first, then upload the extracted folder to Drive
        - or unzip the uploaded zip into Drive before opening RUN_IN_COLAB.ipynb

        Default notebook run:
        - full run: XLM-R + mBERT + complaint-state supervised baseline + theme-routing supervised baseline
        - faster run: set FAST_MODE = True inside RUN_IN_COLAB.ipynb

        Main output after execution:
        - results/colab_thesis_bundle_*/
        - results/colab_thesis_bundle_*.zip
        """
    ).strip()


def main() -> None:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    for src in FILES_TO_COPY:
        if not src.exists():
            raise FileNotFoundError(f"Missing required file for bundle: {src}")
        rel = src.relative_to(PROJECT_ROOT)
        dst = BUNDLE_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    notebook = build_notebook()
    (BUNDLE_DIR / "RUN_IN_COLAB.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (BUNDLE_DIR / "README_UPLOAD_AND_RUN.txt").write_text(build_readme(), encoding="utf-8")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in BUNDLE_DIR.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(BUNDLE_DIR.parent))

    print(f"Bundle folder created: {BUNDLE_DIR}")
    print(f"Bundle zip created: {ZIP_PATH}")


if __name__ == "__main__":
    main()
