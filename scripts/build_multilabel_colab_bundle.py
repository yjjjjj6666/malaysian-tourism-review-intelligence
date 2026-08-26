"""Build a Colab bundle for the multi-label complaint Transformer experiment."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BUNDLE_NAME = "wqf7007_multilabel_transformer_colab_bundle"
BUILD_DIR = ROOT / "colab_bundles" / BUNDLE_NAME
ZIP_PATH = ROOT / "colab_bundles" / f"{BUNDLE_NAME}.zip"


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_notebook() -> dict[str, object]:
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# WQF7007 / Thesis P2 Multi-label Complaint Transformer\n",
                "\n",
                "This notebook trains `XLM-R-ML` and `MY-TourXLM-R-ML` on the Round 4 multi-label complaint pilot dataset.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 1: Mount Drive and unzip bundle\n",
                "from google.colab import drive\n",
                "from pathlib import Path\n",
                "import json, os, shutil, subprocess, sys, zipfile\n",
                "\n",
                "drive.mount('/content/drive')\n",
                "\n",
                "# Change only this folder if you upload the zip somewhere else.\n",
                "DRIVE_ROOT = Path('/content/drive/MyDrive/mai_tourism_thesis/新的内容放在这/multilabel')\n",
                "BUNDLE_ZIP = DRIVE_ROOT / 'wqf7007_multilabel_transformer_colab_bundle.zip'\n",
                "WORK = Path('/content/wqf7007_multilabel_transformer_colab_bundle')\n",
                "RESULT_ROOT = DRIVE_ROOT / 'multilabel_outputs'\n",
                "\n",
                "print('DRIVE_ROOT:', DRIVE_ROOT)\n",
                "print('BUNDLE_ZIP:', BUNDLE_ZIP)\n",
                "if not BUNDLE_ZIP.exists():\n",
                "    raise FileNotFoundError(f'Upload the bundle zip here first: {BUNDLE_ZIP}')\n",
                "\n",
                "if WORK.exists():\n",
                "    shutil.rmtree(WORK)\n",
                "WORK.mkdir(parents=True, exist_ok=True)\n",
                "with zipfile.ZipFile(BUNDLE_ZIP, 'r') as zf:\n",
                "    zf.extractall(WORK)\n",
                "RESULT_ROOT.mkdir(parents=True, exist_ok=True)\n",
                "print('WORK:', WORK)\n",
                "print('RESULT_ROOT:', RESULT_ROOT)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 2: Install / verify dependencies\n",
                "import subprocess, sys\n",
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(WORK / 'requirements_colab_gpu.txt')], check=True)\n",
                "print('Dependencies installed')\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 3: Verify GPU\n",
                "import torch\n",
                "print('CUDA available:', torch.cuda.is_available())\n",
                "if torch.cuda.is_available():\n",
                "    print('GPU:', torch.cuda.get_device_name(0))\n",
                "else:\n",
                "    raise RuntimeError('Switch Colab runtime to T4 GPU before training.')\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 4: Validate data and model paths\n",
                "required = [\n",
                "    WORK / 'scripts' / 'build_complaint_multilabel_round4.py',\n",
                "    WORK / 'scripts' / 'run_complaint_multilabel_baseline.py',\n",
                "    WORK / 'scripts' / 'train_complaint_multilabel_transformer.py',\n",
                "    WORK / 'data' / 'complaint_multilabel_round4' / 'train.csv',\n",
                "    WORK / 'data' / 'complaint_multilabel_round4' / 'val.csv',\n",
                "    WORK / 'data' / 'complaint_multilabel_round4' / 'test.csv',\n",
                "    WORK / 'data' / 'complaint_multilabel_round4' / 'natural_audit.csv',\n",
                "    WORK / 'models' / 'my_tourxlm_r' / 'model.safetensors',\n",
                "]\n",
                "missing = [str(p) for p in required if not p.exists()]\n",
                "if missing:\n",
                "    raise FileNotFoundError('Missing files:\\n' + '\\n'.join(missing))\n",
                "\n",
                "cmd = [sys.executable, 'scripts/train_complaint_multilabel_transformer.py', '--models', 'xlmr_ml', 'my_tourxlm_r_ml', '--seeds', '42', '--dry-run']\n",
                "subprocess.run(cmd, cwd=WORK, check=True)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 5: Optional lightweight baseline, fast sanity check\n",
                "cmd = [sys.executable, 'scripts/run_complaint_multilabel_baseline.py', '--out-dir', str(RESULT_ROOT / 'tfidf_ovr_baseline')]\n",
                "subprocess.run(cmd, cwd=WORK, check=True)\n",
                "print((RESULT_ROOT / 'tfidf_ovr_baseline' / 'metrics.json').read_text(encoding='utf-8')[:1200])\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 6: Train formal Transformer pilot, seed=42\n",
                "# This is the first real MY-TourXLM-R-ML run.\n",
                "pilot_out = RESULT_ROOT / 'transformer_pilot_seed42'\n",
                "cmd = [\n",
                "    sys.executable,\n",
                "    'scripts/train_complaint_multilabel_transformer.py',\n",
                "    '--models', 'xlmr_ml', 'my_tourxlm_r_ml',\n",
                "    '--seeds', '42',\n",
                "    '--device', 'cuda',\n",
                "    '--out-dir', str(pilot_out),\n",
                "]\n",
                "print('Running:', ' '.join(cmd))\n",
                "subprocess.run(cmd, cwd=WORK, check=True)\n",
                "print('Pilot output:', pilot_out)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 7: Show pilot summary\n",
                "import pandas as pd, json\n",
                "summary_path = RESULT_ROOT / 'transformer_pilot_seed42' / 'per_seed_summary.csv'\n",
                "df = pd.read_csv(summary_path)\n",
                "display(df)\n",
                "agg_path = RESULT_ROOT / 'transformer_pilot_seed42' / 'aggregate_summary.json'\n",
                "if agg_path.exists():\n",
                "    print(json.dumps(json.loads(agg_path.read_text(encoding='utf-8')), ensure_ascii=False, indent=2))\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 8: Optional final 5-seed run\n",
                "# Set RUN_FULL_5SEED = True only after the seed=42 pilot looks useful.\n",
                "RUN_FULL_5SEED = False\n",
                "if RUN_FULL_5SEED:\n",
                "    final_out = RESULT_ROOT / 'transformer_final_5seed'\n",
                "    cmd = [\n",
                "        sys.executable,\n",
                "        'scripts/train_complaint_multilabel_transformer.py',\n",
                "        '--models', 'xlmr_ml', 'my_tourxlm_r_ml',\n",
                "        '--seeds', '13', '42', '77', '123', '3407',\n",
                "        '--device', 'cuda',\n",
                "        '--out-dir', str(final_out),\n",
                "    ]\n",
                "    print('Running:', ' '.join(cmd))\n",
                "    subprocess.run(cmd, cwd=WORK, check=True)\n",
                "    display(pd.read_csv(final_out / 'per_seed_summary.csv'))\n",
                "else:\n",
                "    print('Skipped final 5-seed run. Change RUN_FULL_5SEED to True when ready.')\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 9: Zip outputs back to Drive\n",
                "archive_base = DRIVE_ROOT / 'wqf7007_multilabel_outputs'\n",
                "archive_path = shutil.make_archive(str(archive_base), 'zip', RESULT_ROOT)\n",
                "print('Created:', archive_path)\n",
            ],
        },
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_bundle() -> None:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    for script_name in [
        "build_complaint_multilabel_round4.py",
        "run_complaint_multilabel_baseline.py",
        "train_complaint_multilabel_transformer.py",
    ]:
        copy_file(ROOT / "scripts" / script_name, BUILD_DIR / "scripts" / script_name)

    copy_file(ROOT / "requirements_colab_gpu.txt", BUILD_DIR / "requirements_colab_gpu.txt")
    copy_tree(ROOT / "data" / "complaint_multilabel_round4", BUILD_DIR / "data" / "complaint_multilabel_round4")
    copy_tree(ROOT / "models" / "my_tourxlm_r", BUILD_DIR / "models" / "my_tourxlm_r")

    readme = f"""# WQF7007 / Thesis P2 Multi-label Transformer Colab Bundle

This bundle trains the formal multi-label complaint-topic models:

- `xlmr_ml`: vanilla XLM-R + sigmoid multi-label head
- `my_tourxlm_r_ml`: MY-TourXLM-R + sigmoid multi-label head

## Upload Path

Upload `{BUNDLE_NAME}.zip` to a Google Drive folder, for example:

`/content/drive/MyDrive/mai_tourism_thesis/新的内容放在这/multilabel/`

Then open `wqf7007_multilabel_transformer_colab.ipynb` in Colab and run cells in order.

## Recommended Flow

1. Run cells 1-5 to verify unzip, dependencies, GPU, data, and the lightweight baseline.
2. Run cell 6 for the formal seed=42 Transformer pilot.
3. Check cell 7 results.
4. Only if seed=42 is useful, set `RUN_FULL_5SEED = True` in cell 8 and run the full 5-seed experiment.
5. Run cell 9 to zip all outputs back to Drive.

## Notes

This is a multi-label extension. Do not directly compare its macro-F1 with the frozen single-label macro-F1 because the task definition is different.
"""
    write_text(BUILD_DIR / "README_COLAB.md", readme)
    write_text(
        BUILD_DIR / "wqf7007_multilabel_transformer_colab.ipynb",
        json.dumps(make_notebook(), ensure_ascii=False, indent=2),
    )

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for path in BUILD_DIR.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(BUILD_DIR).as_posix())


def main() -> int:
    build_bundle()
    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"Bundle dir: {BUILD_DIR}")
    print(f"Zip path: {ZIP_PATH}")
    print(f"Zip size: {size_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
