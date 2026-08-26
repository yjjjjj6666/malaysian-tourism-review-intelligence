"""Build a Colab bundle for Round 5 expanded-1500 multi-label training.

The bundle is designed to be uploaded to Google Drive and run on Colab/A100.
It trains the current P2 model family:

- XLM-R-ML baseline
- MY-TourXLM-R-ML proposed extension

The data source is data/complaint_multilabel_round5_expanded1500, which combines
the first 500 Round 5 multi-label gold rows and the later 1000-row expansion.
"""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BUNDLE_DIR = ROOT / "colab_bundles"
BUNDLE_NAME = "round5_expanded1500_multilabel_colab_bundle.zip"
NOTEBOOK_NAME = "round5_expanded1500_multilabel_colab.ipynb"

DATA_DIR = ROOT / "data" / "complaint_multilabel_round5_expanded1500"
BACKBONE_DIR = ROOT / "models" / "my_tourxlm_r"
REQUIRED_FILES = [
    ROOT / "requirements_colab_gpu.txt",
    ROOT / "scripts" / "train_complaint_multilabel_transformer.py",
    ROOT / "scripts" / "paired_bootstrap_multilabel_ci.py",
    DATA_DIR / "train.csv",
    DATA_DIR / "val.csv",
    DATA_DIR / "test.csv",
    DATA_DIR / "natural_audit.csv",
    DATA_DIR / "round5_expanded1500_data_summary.json",
    BACKBONE_DIR / "model.safetensors",
    BACKBONE_DIR / "config.json",
    BACKBONE_DIR / "tokenizer.json",
    BACKBONE_DIR / "sentencepiece.bpe.model",
    BACKBONE_DIR / "tokenizer_config.json",
    BACKBONE_DIR / "special_tokens_map.json",
]


def markdown_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def build_notebook() -> dict:
    cells = [
        markdown_cell(
            """# Round 5 Expanded-1500 Multi-label Training

This notebook trains the current P2 model after the 1000-row Round 5 expansion.

Upload `round5_expanded1500_multilabel_colab_bundle.zip` to:

`MyDrive/mai_tourism_thesis/新的内容放在这/round5_expanded1500/`
"""
        ),
        code_cell(
            """# Cell 1: Mount Drive and unzip bundle
from google.colab import drive
from pathlib import Path
import json, os, shutil, subprocess, sys, zipfile

drive.mount('/content/drive')

DRIVE_ROOT = Path('/content/drive/MyDrive/mai_tourism_thesis') / '新的内容放在这' / 'round5_expanded1500'
BUNDLE_ZIP = DRIVE_ROOT / 'round5_expanded1500_multilabel_colab_bundle.zip'
WORK = Path('/content/round5_expanded1500_multilabel_colab_bundle')
RESULT_ROOT = DRIVE_ROOT / 'round5_expanded1500_outputs'

print('DRIVE_ROOT:', DRIVE_ROOT)
print('BUNDLE_ZIP:', BUNDLE_ZIP)
if not DRIVE_ROOT.exists():
    raise FileNotFoundError(f'DRIVE_ROOT does not exist: {DRIVE_ROOT}')
if not BUNDLE_ZIP.exists():
    raise FileNotFoundError(f'Bundle zip not found: {BUNDLE_ZIP}')

if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(BUNDLE_ZIP, 'r') as zf:
    zf.extractall(WORK)

required = [
    WORK / 'scripts' / 'train_complaint_multilabel_transformer.py',
    WORK / 'scripts' / 'paired_bootstrap_multilabel_ci.py',
    WORK / 'requirements_colab_gpu.txt',
    WORK / 'models' / 'my_tourxlm_r' / 'model.safetensors',
    WORK / 'data' / 'complaint_multilabel_round5_expanded1500' / 'train.csv',
    WORK / 'data' / 'complaint_multilabel_round5_expanded1500' / 'val.csv',
    WORK / 'data' / 'complaint_multilabel_round5_expanded1500' / 'test.csv',
    WORK / 'data' / 'complaint_multilabel_round5_expanded1500' / 'natural_audit.csv',
]
missing = [str(p) for p in required if not p.exists()]
if missing:
    raise FileNotFoundError('Missing required extracted files:\\n' + '\\n'.join(missing))

RESULT_ROOT.mkdir(parents=True, exist_ok=True)
print('Work dir:', WORK)
print('Result root:', RESULT_ROOT)
"""
        ),
        code_cell(
            """# Cell 2: Install dependencies and check GPU
import subprocess, sys, os, json

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(WORK / 'requirements_colab_gpu.txt')], check=True)

import torch
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
else:
    raise RuntimeError('CUDA GPU is required for this training run.')
"""
        ),
        code_cell(
            """# Cell 3: Inspect data and dry-run loader
from pathlib import Path
import json, pandas as pd, subprocess, sys

DATA_DIR = WORK / 'data' / 'complaint_multilabel_round5_expanded1500'
summary = json.loads((DATA_DIR / 'round5_expanded1500_data_summary.json').read_text(encoding='utf-8'))
print(json.dumps(summary, ensure_ascii=False, indent=2))

for split in ['train', 'val', 'test', 'natural_audit']:
    df = pd.read_csv(DATA_DIR / f'{split}.csv')
    print(split, df.shape)

cmd = [
    sys.executable,
    'scripts/train_complaint_multilabel_transformer.py',
    '--data-dir', str(DATA_DIR),
    '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
    '--seeds', '42',
    '--device', 'cuda',
    '--threshold-mode', 'per_label',
    '--dry-run',
]
print('Running dry-run:', ' '.join(cmd))
subprocess.run(cmd, cwd=WORK, check=True)
"""
        ),
        code_cell(
            """# Cell 4: Helper functions
from pathlib import Path
import json, pandas as pd, subprocess, sys, shutil, zipfile, os

DATA_DIR = WORK / 'data' / 'complaint_multilabel_round5_expanded1500'
SEEDS = ['13', '42', '77', '123', '3407']

def run_cmd(cmd):
    print('Running:', ' '.join(map(str, cmd)))
    subprocess.run([str(x) for x in cmd], cwd=WORK, check=True)

def show_summary(out_dir):
    out_dir = Path(out_dir)
    per_seed = pd.read_csv(out_dir / 'per_seed_summary.csv')
    print('\\nPER-SEED SUMMARY')
    display(per_seed)
    summary = json.loads((out_dir / 'aggregate_summary.json').read_text(encoding='utf-8'))
    print('\\nAGGREGATE SUMMARY')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary

def run_bootstrap(out_dir, split='test'):
    out_dir = Path(out_dir)
    out_json = out_dir / f'bootstrap_my_vs_xlmr_{split}.json'
    cmd = [
        sys.executable,
        'scripts/paired_bootstrap_multilabel_ci.py',
        '--model-a', str(out_dir / 'xlmr_ml'),
        '--model-b', str(out_dir / 'my_tourxlm_r_ml'),
        '--split', split,
        '--out', str(out_json),
    ]
    run_cmd(cmd)
    result = json.loads(out_json.read_text(encoding='utf-8'))
    print(out_json.name)
    print(json.dumps(result['bootstrap']['macro_f1'], indent=2))
    print('seed wins:', result['seed_wins_macro_f1'])
    return result
"""
        ),
        code_cell(
            """# Cell 5: Main run A, max_len=192, epochs=8, per-label thresholds
EXP_A = RESULT_ROOT / 'expanded1500_5seed_len192_per_label'
cmd = [
    sys.executable,
    'scripts/train_complaint_multilabel_transformer.py',
    '--data-dir', str(DATA_DIR),
    '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
    '--seeds', *SEEDS,
    '--device', 'cuda',
    '--threshold-mode', 'per_label',
    '--out-dir', str(EXP_A),
]
run_cmd(cmd)
summary_a = show_summary(EXP_A)
boot_a_test = run_bootstrap(EXP_A, 'test')
boot_a_audit = run_bootstrap(EXP_A, 'natural_audit')
"""
        ),
        code_cell(
            """# Cell 6: Robustness run B, max_len=256, epochs=12, patience=3
# Run this on A100 if time allows. It tests whether longer context helps.
RUN_LEN256_EP12 = True

if RUN_LEN256_EP12:
    EXP_B = RESULT_ROOT / 'expanded1500_5seed_len256_ep12_per_label'
    cmd = [
        sys.executable,
        'scripts/train_complaint_multilabel_transformer.py',
        '--data-dir', str(DATA_DIR),
        '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
        '--seeds', *SEEDS,
        '--device', 'cuda',
        '--max-len', '256',
        '--epochs', '12',
        '--patience', '3',
        '--threshold-mode', 'per_label',
        '--out-dir', str(EXP_B),
    ]
    run_cmd(cmd)
    summary_b = show_summary(EXP_B)
    boot_b_test = run_bootstrap(EXP_B, 'test')
    boot_b_audit = run_bootstrap(EXP_B, 'natural_audit')
else:
    print('Skipped. Set RUN_LEN256_EP12 = True to run the robustness experiment.')
"""
        ),
        code_cell(
            """# Cell 7: Zip reports and one deployable seed_42 model
import zipfile, shutil

REPORT_ZIP = DRIVE_ROOT / 'round5_expanded1500_reports_only.zip'
MODEL_ZIP = DRIVE_ROOT / 'round5_expanded1500_my_tourxlm_r_ml_seed42_model.zip'

def include_report_file(path):
    name = path.name
    if name in {'aggregate_summary.json', 'per_seed_summary.csv'}:
        return True
    if name.startswith('bootstrap_') and name.endswith('.json'):
        return True
    if name in {'metrics.json', 'test_predictions.csv', 'natural_audit_predictions.csv'}:
        return True
    return False

with zipfile.ZipFile(REPORT_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for exp_dir in sorted(RESULT_ROOT.glob('expanded1500_*')):
        if not exp_dir.is_dir():
            continue
        for path in exp_dir.rglob('*'):
            if path.is_file() and include_report_file(path):
                zf.write(path, path.relative_to(RESULT_ROOT))
print('Created reports zip:', REPORT_ZIP, 'size MB:', REPORT_ZIP.stat().st_size / 1024 / 1024)

# Use run A seed_42 by default because it is the primary len192 configuration.
seed42_dir = RESULT_ROOT / 'expanded1500_5seed_len192_per_label' / 'my_tourxlm_r_ml' / 'seed_42'
if not seed42_dir.exists():
    raise FileNotFoundError(f'Missing seed_42 model directory: {seed42_dir}')

with zipfile.ZipFile(MODEL_ZIP, 'w') as zf:
    for path in seed42_dir.rglob('*'):
        if path.is_file():
            zf.write(path, path.relative_to(seed42_dir.parent))
print('Created seed_42 model zip:', MODEL_ZIP, 'size MB:', MODEL_ZIP.stat().st_size / 1024 / 1024)
"""
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def require_files() -> None:
    missing = [path for path in REQUIRED_FILES if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(str(path) for path in missing))


def add_file(zf: zipfile.ZipFile, source: Path, arcname: Path) -> None:
    compress_type = zipfile.ZIP_STORED if source.suffix in {".safetensors", ".pt", ".bin"} else zipfile.ZIP_DEFLATED
    zf.write(source, arcname.as_posix(), compress_type=compress_type)


def add_tree(zf: zipfile.ZipFile, source_dir: Path, arc_prefix: Path) -> None:
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        # Skip cache/runtime files if any exist in the model directory.
        if "__pycache__" in path.parts or path.name.startswith("."):
            continue
        add_file(zf, path, arc_prefix / path.relative_to(source_dir))


def main() -> int:
    require_files()
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    notebook_path = BUNDLE_DIR / NOTEBOOK_NAME
    notebook_path.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=2), encoding="utf-8")

    bundle_path = BUNDLE_DIR / BUNDLE_NAME
    if bundle_path.exists():
        bundle_path.unlink()

    with zipfile.ZipFile(bundle_path, "w") as zf:
        add_file(zf, ROOT / "requirements_colab_gpu.txt", Path("requirements_colab_gpu.txt"))
        add_file(zf, ROOT / "scripts" / "train_complaint_multilabel_transformer.py", Path("scripts/train_complaint_multilabel_transformer.py"))
        add_file(zf, ROOT / "scripts" / "paired_bootstrap_multilabel_ci.py", Path("scripts/paired_bootstrap_multilabel_ci.py"))
        add_tree(zf, DATA_DIR, Path("data/complaint_multilabel_round5_expanded1500"))
        add_tree(zf, BACKBONE_DIR, Path("models/my_tourxlm_r"))
        add_file(zf, notebook_path, Path(NOTEBOOK_NAME))

    size_mb = bundle_path.stat().st_size / 1024 / 1024
    print(f"Wrote notebook: {notebook_path}")
    print(f"Wrote bundle:   {bundle_path}")
    print(f"Bundle size:    {size_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
