"""Build a Colab bundle for Round 5 extended multi-label training."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BUNDLE_NAME = "round5_multilabel_train_extension_colab_bundle"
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


def notebook() -> dict[str, object]:
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Round 5 Multi-label Training Extension\n",
                "\n",
                "This notebook retrains XLM-R-ML and MY-TourXLM-R-ML using the Round 5 adjudicated training extension.\n",
                "\n",
                "The validation, test, and natural-audit splits are unchanged. Rows overlapping the original validation/test/audit splits are excluded from training to avoid leakage.\n",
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
                "DRIVE_ROOT = Path('/content/drive/MyDrive/mai_tourism_thesis') / '新的内容放在这' / 'round5_train'\n",
                "BUNDLE_ZIP = DRIVE_ROOT / 'round5_multilabel_train_extension_colab_bundle.zip'\n",
                "WORK = Path('/content/round5_multilabel_train_extension_colab_bundle')\n",
                "RESULT_ROOT = DRIVE_ROOT / 'round5_train_outputs'\n",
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
                "# Cell 2: Install dependencies\n",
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
                "# Cell 3: Verify GPU and required files\n",
                "import pandas as pd\n",
                "import torch\n",
                "\n",
                "print('CUDA available:', torch.cuda.is_available())\n",
                "if torch.cuda.is_available():\n",
                "    print('GPU:', torch.cuda.get_device_name(0))\n",
                "else:\n",
                "    raise RuntimeError('Switch Colab runtime to GPU before training.')\n",
                "\n",
                "DATA_DIR = WORK / 'data' / 'complaint_multilabel_round5_extended'\n",
                "required = [\n",
                "    WORK / 'scripts' / 'train_complaint_multilabel_transformer.py',\n",
                "    WORK / 'scripts' / 'paired_bootstrap_multilabel_ci.py',\n",
                "    DATA_DIR / 'train.csv',\n",
                "    DATA_DIR / 'val.csv',\n",
                "    DATA_DIR / 'test.csv',\n",
                "    DATA_DIR / 'natural_audit.csv',\n",
                "    DATA_DIR / 'round5_extended_data_summary.json',\n",
                "    WORK / 'models' / 'my_tourxlm_r' / 'model.safetensors',\n",
                "]\n",
                "missing = [str(p) for p in required if not p.exists()]\n",
                "if missing:\n",
                "    raise FileNotFoundError('Missing required files:\\n' + '\\n'.join(missing))\n",
                "\n",
                "summary = json.loads((DATA_DIR / 'round5_extended_data_summary.json').read_text(encoding='utf-8'))\n",
                "print(json.dumps(summary, ensure_ascii=False, indent=2))\n",
                "for split in ['train', 'val', 'test', 'natural_audit']:\n",
                "    df = pd.read_csv(DATA_DIR / f'{split}.csv')\n",
                "    print(split, df.shape)\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, 'scripts/train_complaint_multilabel_transformer.py',\n",
                "    '--data-dir', str(DATA_DIR),\n",
                "    '--models', 'xlmr_ml', 'my_tourxlm_r_ml', '--seeds', '42', '--dry-run'\n",
                "], cwd=WORK, check=True)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 4: Helper functions\n",
                "def run_bootstrap(run_dir, name='bootstrap_my_vs_xlmr_test.json'):\n",
                "    out = run_dir / name\n",
                "    cmd = [\n",
                "        sys.executable, 'scripts/paired_bootstrap_multilabel_ci.py',\n",
                "        '--model-a', str(run_dir / 'xlmr_ml'),\n",
                "        '--model-b', str(run_dir / 'my_tourxlm_r_ml'),\n",
                "        '--split', 'test',\n",
                "        '--out', str(out),\n",
                "    ]\n",
                "    subprocess.run(cmd, cwd=WORK, check=True)\n",
                "    data = json.loads(out.read_text(encoding='utf-8'))\n",
                "    print(json.dumps(data['bootstrap']['macro_f1'], indent=2))\n",
                "    print('seed wins:', data['seed_wins_macro_f1'])\n",
                "    return data\n",
                "\n",
                "def show_summary(run_dir):\n",
                "    print('\\nPER-SEED SUMMARY')\n",
                "    display(pd.read_csv(run_dir / 'per_seed_summary.csv'))\n",
                "    print('\\nAGGREGATE SUMMARY')\n",
                "    print(json.dumps(json.loads((run_dir / 'aggregate_summary.json').read_text(encoding='utf-8')), ensure_ascii=False, indent=2))\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Experiment A: Round 5 Extended Train, max_len=192\n",
                "\n",
                "This is the main required experiment. It uses the same robust setting that previously worked best: per-label thresholds and five seeds.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 5: Main Round 5 experiment - max_len=192, per-label thresholds\n",
                "exp_a = RESULT_ROOT / 'round5_extended_5seed_per_label_len192'\n",
                "cmd = [\n",
                "    sys.executable, 'scripts/train_complaint_multilabel_transformer.py',\n",
                "    '--data-dir', str(DATA_DIR),\n",
                "    '--models', 'xlmr_ml', 'my_tourxlm_r_ml',\n",
                "    '--seeds', '13', '42', '77', '123', '3407',\n",
                "    '--device', 'cuda',\n",
                "    '--threshold-mode', 'per_label',\n",
                "    '--out-dir', str(exp_a),\n",
                "]\n",
                "print('Running:', ' '.join(cmd))\n",
                "subprocess.run(cmd, cwd=WORK, check=True)\n",
                "show_summary(exp_a)\n",
                "run_bootstrap(exp_a)\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Experiment B: Round 5 Extended Train, max_len=256, epochs=12\n",
                "\n",
                "Run this if you are using A100 or have enough time. It tests whether longer input and longer training help after adding Round 5 labels.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 6: Recommended on A100 - max_len=256, epochs=12, patience=3\n",
                "RUN_LEN256_EP12 = True\n",
                "if RUN_LEN256_EP12:\n",
                "    exp_b = RESULT_ROOT / 'round5_extended_5seed_per_label_len256_ep12'\n",
                "    cmd = [\n",
                "        sys.executable, 'scripts/train_complaint_multilabel_transformer.py',\n",
                "        '--data-dir', str(DATA_DIR),\n",
                "        '--models', 'xlmr_ml', 'my_tourxlm_r_ml',\n",
                "        '--seeds', '13', '42', '77', '123', '3407',\n",
                "        '--device', 'cuda',\n",
                "        '--max-len', '256',\n",
                "        '--epochs', '12',\n",
                "        '--patience', '3',\n",
                "        '--threshold-mode', 'per_label',\n",
                "        '--out-dir', str(exp_b),\n",
                "    ]\n",
                "    print('Running:', ' '.join(cmd))\n",
                "    subprocess.run(cmd, cwd=WORK, check=True)\n",
                "    show_summary(exp_b)\n",
                "    run_bootstrap(exp_b)\n",
                "else:\n",
                "    print('Skipped. Set RUN_LEN256_EP12 = True if you want this sensitivity run.')\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 7: Create reports-only zip back to Drive\n",
                "reports_zip = DRIVE_ROOT / 'round5_multilabel_train_extension_reports_only.zip'\n",
                "keep = {\n",
                "    'aggregate_summary.json', 'per_seed_summary.csv', 'metrics.json',\n",
                "    'test_predictions.csv', 'natural_audit_predictions.csv',\n",
                "    'bootstrap_my_vs_xlmr_test.json'\n",
                "}\n",
                "with zipfile.ZipFile(reports_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n",
                "    for p in RESULT_ROOT.rglob('*'):\n",
                "        if p.is_file() and p.name in keep:\n",
                "            zf.write(p, p.relative_to(RESULT_ROOT).as_posix())\n",
                "print('Created:', reports_zip)\n",
                "print('Size MB:', reports_zip.stat().st_size / 1024 / 1024)\n",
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
        "train_complaint_multilabel_transformer.py",
        "paired_bootstrap_multilabel_ci.py",
    ]:
        copy_file(ROOT / "scripts" / script_name, BUILD_DIR / "scripts" / script_name)

    copy_file(ROOT / "requirements_colab_gpu.txt", BUILD_DIR / "requirements_colab_gpu.txt")
    copy_tree(
        ROOT / "data" / "complaint_multilabel_round5_extended",
        BUILD_DIR / "data" / "complaint_multilabel_round5_extended",
    )
    copy_tree(
        ROOT / "data" / "round5_multilabel_annotation" / "final_gold_2026-05-12",
        BUILD_DIR / "data" / "round5_multilabel_annotation" / "final_gold_2026-05-12",
    )
    copy_tree(ROOT / "models" / "my_tourxlm_r", BUILD_DIR / "models" / "my_tourxlm_r")

    readme = """# Round 5 Multi-label Training Extension Colab Bundle

Upload this zip to:

`/content/drive/MyDrive/mai_tourism_thesis/新的内容放在这/round5_train/`

Then open `round5_multilabel_train_extension_colab.ipynb` in Colab.

Run cells 1-5 first. Cell 5 is the main experiment.
If you have A100, keep Cell 6 enabled to test max_len=256 and 12 epochs.

The last cell creates `round5_multilabel_train_extension_reports_only.zip`.
Send that reports zip back for interpretation.
"""
    (BUILD_DIR / "README_COLAB.md").write_text(readme, encoding="utf-8")
    (BUILD_DIR / "round5_multilabel_train_extension_colab.ipynb").write_text(
        json.dumps(notebook(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for path in BUILD_DIR.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(BUILD_DIR).as_posix())


def main() -> int:
    build_bundle()
    print(f"Bundle dir: {BUILD_DIR}")
    print(f"Zip path: {ZIP_PATH}")
    print(f"Zip size MB: {ZIP_PATH.stat().st_size / 1024 / 1024:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
