"""Build a Colab bundle for P2 multi-label optimisation experiments."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BUNDLE_NAME = "p2_multilabel_optimization_colab_bundle"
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
                "# P2 Multi-label Optimisation Experiments\n",
                "\n",
                "This notebook runs the next P2 experiments after the first 5-seed multi-label result.\n",
                "\n",
                "Run **Experiment A** first. Only run Experiment B/C if A is useful.\n",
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
                "DRIVE_ROOT = Path('/content/drive/MyDrive/mai_tourism_thesis') / '新的内容放在这' / 'multilabel_opt'\n",
                "BUNDLE_ZIP = DRIVE_ROOT / 'p2_multilabel_optimization_colab_bundle.zip'\n",
                "WORK = Path('/content/p2_multilabel_optimization_colab_bundle')\n",
                "RESULT_ROOT = DRIVE_ROOT / 'multilabel_optimization_outputs'\n",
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
                "import torch\n",
                "print('CUDA available:', torch.cuda.is_available())\n",
                "if torch.cuda.is_available():\n",
                "    print('GPU:', torch.cuda.get_device_name(0))\n",
                "else:\n",
                "    raise RuntimeError('Switch Colab runtime to T4 GPU before training.')\n",
                "\n",
                "required = [\n",
                "    WORK / 'scripts' / 'train_complaint_multilabel_transformer.py',\n",
                "    WORK / 'scripts' / 'paired_bootstrap_multilabel_ci.py',\n",
                "    WORK / 'data' / 'complaint_multilabel_round4' / 'train.csv',\n",
                "    WORK / 'data' / 'complaint_multilabel_round4' / 'val.csv',\n",
                "    WORK / 'data' / 'complaint_multilabel_round4' / 'test.csv',\n",
                "    WORK / 'data' / 'complaint_multilabel_round4' / 'natural_audit.csv',\n",
                "    WORK / 'models' / 'my_tourxlm_r' / 'model.safetensors',\n",
                "]\n",
                "missing = [str(p) for p in required if not p.exists()]\n",
                "if missing:\n",
                "    raise FileNotFoundError('Missing required files:\\n' + '\\n'.join(missing))\n",
                "\n",
                "subprocess.run([\n",
                "    sys.executable, 'scripts/train_complaint_multilabel_transformer.py',\n",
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
                "# Cell 4: Helper to run bootstrap and print compact summary\n",
                "def run_bootstrap(run_dir):\n",
                "    out = run_dir / 'bootstrap_my_vs_xlmr_test.json'\n",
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
                "    import pandas as pd\n",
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
                "## Experiment A: Per-label Threshold\n",
                "\n",
                "This is the first required run. It keeps the same model and data, but tunes one threshold per label on the validation set.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 5: Experiment A - per-label threshold, 5 seeds\n",
                "exp_a = RESULT_ROOT / 'final_5seed_per_label'\n",
                "cmd = [\n",
                "    sys.executable, 'scripts/train_complaint_multilabel_transformer.py',\n",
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
                "## Experiment B: Longer Input\n",
                "\n",
                "Run this only after Experiment A. It uses max_len=256 and per-label thresholds.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 6: Optional Experiment B - max_len=256 + per-label threshold\n",
                "RUN_LEN256 = False\n",
                "if RUN_LEN256:\n",
                "    exp_b = RESULT_ROOT / 'final_5seed_len256_per_label'\n",
                "    cmd = [\n",
                "        sys.executable, 'scripts/train_complaint_multilabel_transformer.py',\n",
                "        '--models', 'xlmr_ml', 'my_tourxlm_r_ml',\n",
                "        '--seeds', '13', '42', '77', '123', '3407',\n",
                "        '--device', 'cuda',\n",
                "        '--max-len', '256',\n",
                "        '--threshold-mode', 'per_label',\n",
                "        '--out-dir', str(exp_b),\n",
                "    ]\n",
                "    print('Running:', ' '.join(cmd))\n",
                "    subprocess.run(cmd, cwd=WORK, check=True)\n",
                "    show_summary(exp_b)\n",
                "    run_bootstrap(exp_b)\n",
                "else:\n",
                "    print('Skipped. Set RUN_LEN256 = True after checking Experiment A.')\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Experiment C: Longer Training\n",
                "\n",
                "Run this only if Experiment B improves or if many seeds still stop at the last epoch.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 7: Optional Experiment C - max_len=256, epochs=12, patience=3\n",
                "RUN_EP12 = False\n",
                "if RUN_EP12:\n",
                "    exp_c = RESULT_ROOT / 'final_5seed_len256_ep12_per_label'\n",
                "    cmd = [\n",
                "        sys.executable, 'scripts/train_complaint_multilabel_transformer.py',\n",
                "        '--models', 'xlmr_ml', 'my_tourxlm_r_ml',\n",
                "        '--seeds', '13', '42', '77', '123', '3407',\n",
                "        '--device', 'cuda',\n",
                "        '--max-len', '256',\n",
                "        '--epochs', '12',\n",
                "        '--patience', '3',\n",
                "        '--threshold-mode', 'per_label',\n",
                "        '--out-dir', str(exp_c),\n",
                "    ]\n",
                "    print('Running:', ' '.join(cmd))\n",
                "    subprocess.run(cmd, cwd=WORK, check=True)\n",
                "    show_summary(exp_c)\n",
                "    run_bootstrap(exp_c)\n",
                "else:\n",
                "    print('Skipped. Set RUN_EP12 = True only if needed.')\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 8: Create a small reports-only zip, not a 10GB model zip\n",
                "reports_zip = DRIVE_ROOT / 'p2_multilabel_optimization_reports_only.zip'\n",
                "keep = {'aggregate_summary.json', 'per_seed_summary.csv', 'metrics.json', 'test_predictions.csv', 'natural_audit_predictions.csv', 'bootstrap_my_vs_xlmr_test.json'}\n",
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
    copy_tree(ROOT / "data" / "complaint_multilabel_round4", BUILD_DIR / "data" / "complaint_multilabel_round4")
    copy_tree(ROOT / "models" / "my_tourxlm_r", BUILD_DIR / "models" / "my_tourxlm_r")

    readme = """# P2 Multi-label Optimisation Colab Bundle

Upload this zip to:

`/content/drive/MyDrive/mai_tourism_thesis/新的内容放在这/multilabel_opt/`

Then open `p2_multilabel_optimization_colab.ipynb` in Colab.

Run cells 1-5 first. Cell 5 runs the required per-label threshold experiment.
Only run cell 6 or 7 after checking cell 5.

The last cell creates a small reports-only zip. Do not zip the full model outputs.
"""
    (BUILD_DIR / "README_COLAB.md").write_text(readme, encoding="utf-8")
    (BUILD_DIR / "p2_multilabel_optimization_colab.ipynb").write_text(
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
