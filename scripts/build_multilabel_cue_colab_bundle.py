"""Build a Colab bundle for MY-TourXLM-R-ML-Cue experiments."""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BUNDLE_NAME = "p2_multilabel_cue_colab_bundle"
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


def copy_reference_model_outputs(src_model_dir: Path, dst_model_dir: Path) -> None:
    """Copy only prediction artifacts needed for paired bootstrap."""
    if not src_model_dir.exists():
        raise FileNotFoundError(src_model_dir)
    if dst_model_dir.exists():
        shutil.rmtree(dst_model_dir)
    keep = {"test_predictions.csv", "natural_audit_predictions.csv", "metrics.json"}
    for seed_dir in src_model_dir.glob("seed_*"):
        if not seed_dir.is_dir():
            continue
        out_seed = dst_model_dir / seed_dir.name
        out_seed.mkdir(parents=True, exist_ok=True)
        for name in keep:
            src = seed_dir / name
            if src.exists():
                shutil.copy2(src, out_seed / name)


def notebook() -> dict[str, object]:
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# P2 MY-TourXLM-R-ML-Cue Colab Experiment\n",
                "\n",
                "This notebook trains the ambiguity-aware multi-label extension:\n",
                "\n",
                "`MY-TourXLM-R -> MY-TourXLM-R-ML -> MY-TourXLM-R-ML-Cue`\n",
                "\n",
                "The Cue model keeps the multi-label sigmoid output. It adds symbolic context-cue features to the transformer representation.\n",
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
                "DRIVE_ROOT = Path('/content/drive/MyDrive/mai_tourism_thesis') / '\\u65b0\\u7684\\u5185\\u5bb9\\u653e\\u5728\\u8fd9' / 'multilabel_cue'\n",
                "BUNDLE_ZIP = DRIVE_ROOT / 'p2_multilabel_cue_colab_bundle.zip'\n",
                "WORK = Path('/content/p2_multilabel_cue_colab_bundle')\n",
                "RESULT_ROOT = DRIVE_ROOT / 'multilabel_cue_outputs'\n",
                "\n",
                "print('DRIVE_ROOT:', DRIVE_ROOT)\n",
                "print('BUNDLE_ZIP:', BUNDLE_ZIP)\n",
                "if not BUNDLE_ZIP.exists():\n",
                "    raise FileNotFoundError(f'Upload p2_multilabel_cue_colab_bundle.zip here: {BUNDLE_ZIP}')\n",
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
                "# Cell 3: Verify GPU, files, and dry-run cue extractor\n",
                "import torch\n",
                "print('CUDA available:', torch.cuda.is_available())\n",
                "if torch.cuda.is_available():\n",
                "    print('GPU:', torch.cuda.get_device_name(0))\n",
                "else:\n",
                "    raise RuntimeError('Switch Colab runtime to A100/T4 GPU before training.')\n",
                "\n",
                "required = [\n",
                "    WORK / 'scripts' / 'train_complaint_multilabel_cue_transformer.py',\n",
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
                "cmd = [\n",
                "    sys.executable, 'scripts/train_complaint_multilabel_cue_transformer.py',\n",
                "    '--models', 'my_tourxlm_r_ml', 'my_tourxlm_r_ml_cue',\n",
                "    '--seeds', '42', '--device', 'cpu', '--dry-run'\n",
                "]\n",
                "subprocess.run(cmd, cwd=WORK, check=True)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 4: Helper functions\n",
                "def show_summary(run_dir):\n",
                "    import pandas as pd\n",
                "    print('\\nPER-SEED SUMMARY')\n",
                "    display(pd.read_csv(run_dir / 'per_seed_summary.csv'))\n",
                "    print('\\nAGGREGATE SUMMARY')\n",
                "    print(json.dumps(json.loads((run_dir / 'aggregate_summary.json').read_text(encoding='utf-8')), ensure_ascii=False, indent=2))\n",
                "\n",
                "def run_bootstrap(model_a_dir, model_b_dir, out_path, split='test'):\n",
                "    cmd = [\n",
                "        sys.executable, 'scripts/paired_bootstrap_multilabel_ci.py',\n",
                "        '--model-a', str(model_a_dir),\n",
                "        '--model-b', str(model_b_dir),\n",
                "        '--split', split,\n",
                "        '--out', str(out_path),\n",
                "    ]\n",
                "    subprocess.run(cmd, cwd=WORK, check=True)\n",
                "    data = json.loads(out_path.read_text(encoding='utf-8'))\n",
                "    print(out_path.name)\n",
                "    print(json.dumps(data['bootstrap']['macro_f1'], indent=2))\n",
                "    print('seed wins:', data['seed_wins_macro_f1'])\n",
                "    return data\n",
                "\n",
                "def decision_from_bootstrap(data):\n",
                "    b = data['bootstrap']['macro_f1']\n",
                "    wins = data['seed_wins_macro_f1']['wins']\n",
                "    if b['ci_low'] > 0 and wins >= 4:\n",
                "        return 'UPGRADE: Cue model is statistically better than model A.'\n",
                "    if b['mean_delta'] > 0:\n",
                "        return 'TREND ONLY: Cue model is positive but not statistically secure.'\n",
                "    return 'DO NOT UPGRADE: Cue model does not improve model A.'\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Pilot Run: Seed 42\n",
                "\n",
                "This checks that both the current model and Cue extension train correctly before the full 5-seed run.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 5: Pilot run, seed 42\n",
                "RUN_PILOT = True\n",
                "if RUN_PILOT:\n",
                "    pilot_dir = RESULT_ROOT / 'pilot_seed42_cue_vs_my'\n",
                "    cmd = [\n",
                "        sys.executable, 'scripts/train_complaint_multilabel_cue_transformer.py',\n",
                "        '--models', 'my_tourxlm_r_ml', 'my_tourxlm_r_ml_cue',\n",
                "        '--seeds', '42',\n",
                "        '--device', 'cuda',\n",
                "        '--threshold-mode', 'per_label',\n",
                "        '--out-dir', str(pilot_dir),\n",
                "    ]\n",
                "    print('Running:', ' '.join(cmd))\n",
                "    subprocess.run(cmd, cwd=WORK, check=True)\n",
                "    show_summary(pilot_dir)\n",
                "else:\n",
                "    print('Pilot skipped.')\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Full 5-seed Run\n",
                "\n",
                "This is the official comparison: `MY-TourXLM-R-ML-Cue` vs current `MY-TourXLM-R-ML`.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 6: Full 5-seed Cue experiment\n",
                "final_dir = RESULT_ROOT / 'cue_final_5seed_per_label'\n",
                "cmd = [\n",
                "    sys.executable, 'scripts/train_complaint_multilabel_cue_transformer.py',\n",
                "    '--models', 'my_tourxlm_r_ml', 'my_tourxlm_r_ml_cue',\n",
                "    '--seeds', '13', '42', '77', '123', '3407',\n",
                "    '--device', 'cuda',\n",
                "    '--threshold-mode', 'per_label',\n",
                "    '--out-dir', str(final_dir),\n",
                "]\n",
                "print('Running:', ' '.join(cmd))\n",
                "subprocess.run(cmd, cwd=WORK, check=True)\n",
                "show_summary(final_dir)\n",
                "\n",
                "cue_vs_my = run_bootstrap(\n",
                "    final_dir / 'my_tourxlm_r_ml',\n",
                "    final_dir / 'my_tourxlm_r_ml_cue',\n",
                "    final_dir / 'bootstrap_cue_vs_my_tourxlm_r_ml.json',\n",
                ")\n",
                "print(decision_from_bootstrap(cue_vs_my))\n",
                "\n",
                "# Optional reference comparison against the previous XLM-R-ML baseline from the earlier run.\n",
                "ref_xlmr = WORK / 'reference_results' / 'final_5seed_per_label' / 'xlmr_ml'\n",
                "if ref_xlmr.exists():\n",
                "    cue_vs_xlmr = run_bootstrap(\n",
                "        ref_xlmr,\n",
                "        final_dir / 'my_tourxlm_r_ml_cue',\n",
                "        final_dir / 'bootstrap_cue_vs_xlmr_ml_reference.json',\n",
                "    )\n",
                "    print('Reference comparison:', decision_from_bootstrap(cue_vs_xlmr))\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Optional Longer-Context Run\n",
                "\n",
                "Only run this if the full 5-seed run is borderline or if A100 time is available.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 7: Optional max_len=256 Cue run\n",
                "RUN_LEN256 = False\n",
                "if RUN_LEN256:\n",
                "    len256_dir = RESULT_ROOT / 'cue_final_5seed_len256_per_label'\n",
                "    cmd = [\n",
                "        sys.executable, 'scripts/train_complaint_multilabel_cue_transformer.py',\n",
                "        '--models', 'my_tourxlm_r_ml', 'my_tourxlm_r_ml_cue',\n",
                "        '--seeds', '13', '42', '77', '123', '3407',\n",
                "        '--device', 'cuda',\n",
                "        '--max-len', '256',\n",
                "        '--threshold-mode', 'per_label',\n",
                "        '--out-dir', str(len256_dir),\n",
                "    ]\n",
                "    print('Running:', ' '.join(cmd))\n",
                "    subprocess.run(cmd, cwd=WORK, check=True)\n",
                "    show_summary(len256_dir)\n",
                "    cue_vs_my_len256 = run_bootstrap(\n",
                "        len256_dir / 'my_tourxlm_r_ml',\n",
                "        len256_dir / 'my_tourxlm_r_ml_cue',\n",
                "        len256_dir / 'bootstrap_cue_vs_my_tourxlm_r_ml.json',\n",
                "    )\n",
                "    print(decision_from_bootstrap(cue_vs_my_len256))\n",
                "else:\n",
                "    print('Skipped. Set RUN_LEN256 = True only after checking Cell 6.')\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Cell 8: Zip reports only back to Drive\n",
                "reports_zip = DRIVE_ROOT / 'p2_multilabel_cue_reports_only.zip'\n",
                "keep = {\n",
                "    'aggregate_summary.json', 'per_seed_summary.csv', 'metrics.json',\n",
                "    'test_predictions.csv', 'natural_audit_predictions.csv',\n",
                "    'bootstrap_cue_vs_my_tourxlm_r_ml.json', 'bootstrap_cue_vs_xlmr_ml_reference.json',\n",
                "    'cue_lexicon.json'\n",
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
        "train_complaint_multilabel_cue_transformer.py",
        "paired_bootstrap_multilabel_ci.py",
    ]:
        copy_file(ROOT / "scripts" / script_name, BUILD_DIR / "scripts" / script_name)

    copy_file(ROOT / "requirements_colab_gpu.txt", BUILD_DIR / "requirements_colab_gpu.txt")
    copy_tree(ROOT / "data" / "complaint_multilabel_round4", BUILD_DIR / "data" / "complaint_multilabel_round4")
    copy_tree(ROOT / "models" / "my_tourxlm_r", BUILD_DIR / "models" / "my_tourxlm_r")

    reference = ROOT / "results" / "p2_multilabel_optimization_reports_only" / "final_5seed_per_label" / "xlmr_ml"
    if reference.exists():
        copy_reference_model_outputs(reference, BUILD_DIR / "reference_results" / "final_5seed_per_label" / "xlmr_ml")

    readme = """# P2 MY-TourXLM-R-ML-Cue Colab Bundle

Upload this zip to:

`/content/drive/MyDrive/mai_tourism_thesis/新的内容放在这/multilabel_cue/`

Then open `p2_multilabel_cue_colab.ipynb` in Colab.

This bundle trains:

- `my_tourxlm_r_ml`: current multi-label model.
- `my_tourxlm_r_ml_cue`: current multi-label model plus symbolic context-cue features.

The model is still multi-label. It does not go back to the old single-label setting.
The final decision is based on paired bootstrap:

- Upgrade if cue vs current MY-TourXLM-R-ML has CI low > 0 and at least 4/5 seed wins.
- Keep current MY-TourXLM-R-ML if cue is only a trend or loses.
"""
    (BUILD_DIR / "README_COLAB.md").write_text(readme, encoding="utf-8")
    (BUILD_DIR / "p2_multilabel_cue_colab.ipynb").write_text(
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
