"""Build Colab bundle for Round 11 gate + multi-label training."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "colab_bundles"
BUNDLE_NAME = "round11_gate_multilabel_colab_bundle.zip"
NOTEBOOK_NAME = "round11_gate_multilabel_colab.ipynb"

MULTILABEL_DATA = ROOT / "data" / "complaint_multilabel_round11_train_extension"
GATE_DATA = ROOT / "data" / "no_complaint_gate_round11"
BACKBONE_DIR = ROOT / "models" / "my_tourxlm_r"

REQUIRED_FILES = [
    ROOT / "requirements_colab_gpu.txt",
    ROOT / "scripts" / "train_complaint_multilabel_transformer.py",
    ROOT / "scripts" / "train_no_complaint_gate_transformer.py",
    ROOT / "scripts" / "paired_bootstrap_multilabel_ci.py",
    MULTILABEL_DATA / "train.csv",
    MULTILABEL_DATA / "val.csv",
    MULTILABEL_DATA / "test.csv",
    MULTILABEL_DATA / "natural_audit.csv",
    MULTILABEL_DATA / "round11_multilabel_train_extension_summary.json",
    GATE_DATA / "train.csv",
    GATE_DATA / "val.csv",
    GATE_DATA / "test.csv",
    GATE_DATA / "natural_audit.csv",
    GATE_DATA / "round11_no_complaint_gate_summary.json",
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
            """# Round 11 Gate + Multi-label Training Notebook

This notebook trains two components:

1. `no_complaint` gate: decides whether a review should be routed into complaint topic prediction.
2. Round 11 multi-label complaint model: updates only the training split. Round 9 validation, controlled test, and natural audit remain unchanged for comparability.

Upload `round11_gate_multilabel_colab_bundle.zip` to Google Drive and run cells in order.
"""
        ),
        code_cell(
            """# Cell 1: Mount Drive and unzip bundle
from google.colab import drive
from pathlib import Path
import json, shutil, subprocess, sys, zipfile

drive.mount('/content/drive')

BUNDLE_NAME = 'round11_gate_multilabel_colab_bundle.zip'
matches = list(Path('/content/drive/MyDrive').rglob(BUNDLE_NAME))
if not matches:
    raise FileNotFoundError(f'Could not find {BUNDLE_NAME} under /content/drive/MyDrive')

BUNDLE_ZIP = matches[0]
DRIVE_ROOT = BUNDLE_ZIP.parent
WORK = Path('/content/round11_gate_multilabel_colab_bundle')
RESULT_ROOT = DRIVE_ROOT / 'round11_gate_multilabel_outputs'

print('BUNDLE_ZIP:', BUNDLE_ZIP)
print('DRIVE_ROOT:', DRIVE_ROOT)
print('RESULT_ROOT:', RESULT_ROOT)

if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(BUNDLE_ZIP, 'r') as zf:
    zf.extractall(WORK)

required = [
    WORK / 'scripts' / 'train_complaint_multilabel_transformer.py',
    WORK / 'scripts' / 'train_no_complaint_gate_transformer.py',
    WORK / 'scripts' / 'paired_bootstrap_multilabel_ci.py',
    WORK / 'requirements_colab_gpu.txt',
    WORK / 'models' / 'my_tourxlm_r' / 'model.safetensors',
    WORK / 'data' / 'complaint_multilabel_round11_train_extension' / 'train.csv',
    WORK / 'data' / 'no_complaint_gate_round11' / 'train.csv',
]
missing = [str(p) for p in required if not p.exists()]
if missing:
    raise FileNotFoundError('Missing required extracted files:\\n' + '\\n'.join(missing))

RESULT_ROOT.mkdir(parents=True, exist_ok=True)
print('Work dir:', WORK)
"""
        ),
        code_cell(
            """# Cell 2: Install dependencies and check GPU
import subprocess, sys

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(WORK / 'requirements_colab_gpu.txt')], check=True)

import torch
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
else:
    raise RuntimeError('CUDA GPU is required.')
"""
        ),
        code_cell(
            """# Cell 3: Inspect data and dry-run both training scripts
import json, pandas as pd, subprocess, sys

ML_DATA = WORK / 'data' / 'complaint_multilabel_round11_train_extension'
GATE_DATA = WORK / 'data' / 'no_complaint_gate_round11'
print('MULTILABEL SUMMARY')
print((ML_DATA / 'round11_multilabel_train_extension_summary.json').read_text(encoding='utf-8'))
print('GATE SUMMARY')
print((GATE_DATA / 'round11_no_complaint_gate_summary.json').read_text(encoding='utf-8'))

label_cols = ['ml_food','ml_service','ml_facility_condition','ml_cleanliness','ml_value','ml_location_access','ml_other']
for split in ['train', 'val', 'test', 'natural_audit']:
    df = pd.read_csv(ML_DATA / f'{split}.csv')
    print('multilabel', split, df.shape, 'mean label count:', round(df[label_cols].sum(axis=1).mean(), 4))
for split in ['train', 'val', 'test', 'natural_audit']:
    df = pd.read_csv(GATE_DATA / f'{split}.csv')
    print('gate', split, df.shape, df['is_complaint'].value_counts().to_dict())

subprocess.run([
    sys.executable, 'scripts/train_no_complaint_gate_transformer.py',
    '--data-dir', str(GATE_DATA),
    '--models', 'xlmr_gate', 'my_tourxlm_r_gate',
    '--seeds', '42',
    '--device', 'cuda',
    '--dry-run',
], cwd=WORK, check=True)

subprocess.run([
    sys.executable, 'scripts/train_complaint_multilabel_transformer.py',
    '--data-dir', str(ML_DATA),
    '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
    '--seeds', '42',
    '--device', 'cuda',
    '--max-len', '256',
    '--epochs', '12',
    '--patience', '3',
    '--threshold-mode', 'per_label',
    '--dry-run',
], cwd=WORK, check=True)
"""
        ),
        code_cell(
            """# Cell 4: Helper functions
from pathlib import Path
import json, pandas as pd, subprocess, sys, zipfile

ML_DATA = WORK / 'data' / 'complaint_multilabel_round11_train_extension'
GATE_DATA = WORK / 'data' / 'no_complaint_gate_round11'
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

def run_multilabel_bootstrap(out_dir, split='test'):
    out_dir = Path(out_dir)
    out_json = out_dir / f'bootstrap_my_vs_xlmr_{split}.json'
    cmd = [
        sys.executable, 'scripts/paired_bootstrap_multilabel_ci.py',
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
            """# Cell 5: Train no_complaint gate, 5 seeds
GATE_EXP = RESULT_ROOT / 'round11_no_complaint_gate_5seed_len256'
cmd = [
    sys.executable, 'scripts/train_no_complaint_gate_transformer.py',
    '--data-dir', str(GATE_DATA),
    '--models', 'xlmr_gate', 'my_tourxlm_r_gate',
    '--seeds', *SEEDS,
    '--device', 'cuda',
    '--max-len', '256',
    '--epochs', '10',
    '--patience', '3',
    '--out-dir', str(GATE_EXP),
]
run_cmd(cmd)
gate_summary = show_summary(GATE_EXP)
"""
        ),
        code_cell(
            """# Cell 6: Train Round 11 multi-label complaint model, 5 seeds
ML_EXP = RESULT_ROOT / 'round11_multilabel_train_extension_5seed_len256_ep12_per_label'
cmd = [
    sys.executable, 'scripts/train_complaint_multilabel_transformer.py',
    '--data-dir', str(ML_DATA),
    '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
    '--seeds', *SEEDS,
    '--device', 'cuda',
    '--max-len', '256',
    '--epochs', '12',
    '--patience', '3',
    '--threshold-mode', 'per_label',
    '--out-dir', str(ML_EXP),
]
run_cmd(cmd)
ml_summary = show_summary(ML_EXP)
boot_ml_test = run_multilabel_bootstrap(ML_EXP, 'test')
boot_ml_audit = run_multilabel_bootstrap(ML_EXP, 'natural_audit')
"""
        ),
        code_cell(
            """# Cell 7: Zip reports and seed_42 deployable models back to Drive
from pathlib import Path
import zipfile

GATE_EXP = RESULT_ROOT / 'round11_no_complaint_gate_5seed_len256'
ML_EXP = RESULT_ROOT / 'round11_multilabel_train_extension_5seed_len256_ep12_per_label'

reports_zip = DRIVE_ROOT / 'round11_gate_multilabel_reports_only.zip'
if reports_zip.exists():
    reports_zip.unlink()
with zipfile.ZipFile(reports_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for base in [GATE_EXP, ML_EXP]:
        for path in base.rglob('*'):
            if path.is_file() and path.name != 'model_state.pt':
                zf.write(path, path.relative_to(RESULT_ROOT))
print('Created reports zip:', reports_zip)
print('Reports size MB:', reports_zip.stat().st_size / 1024 / 1024)

for model_dir, zip_name in [
    (GATE_EXP / 'my_tourxlm_r_gate' / 'seed_42', 'round11_no_complaint_gate_my_tourxlm_r_seed42_model.zip'),
    (ML_EXP / 'my_tourxlm_r_ml' / 'seed_42', 'round11_multilabel_my_tourxlm_r_ml_seed42_model.zip'),
]:
    out_zip = DRIVE_ROOT / zip_name
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for path in model_dir.rglob('*'):
            if path.is_file():
                zf.write(path, path.relative_to(model_dir.parent))
    print('Created model zip:', out_zip)
    print('Model size MB:', out_zip.stat().st_size / 1024 / 1024)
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


def add_file(zf: zipfile.ZipFile, path: Path, arcname: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    zf.write(path, arcname.as_posix())


def main() -> int:
    missing = [str(path) for path in REQUIRED_FILES if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    notebook_path = BUNDLE_DIR / NOTEBOOK_NAME
    notebook_path.write_text(json.dumps(build_notebook(), indent=2, ensure_ascii=False), encoding="utf-8")

    bundle_path = BUNDLE_DIR / BUNDLE_NAME
    if bundle_path.exists():
        bundle_path.unlink()
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        add_file(zf, ROOT / "requirements_colab_gpu.txt", Path("requirements_colab_gpu.txt"))
        for script in [
            "train_complaint_multilabel_transformer.py",
            "train_no_complaint_gate_transformer.py",
            "paired_bootstrap_multilabel_ci.py",
        ]:
            add_file(zf, ROOT / "scripts" / script, Path("scripts") / script)
        for data_dir in [MULTILABEL_DATA, GATE_DATA]:
            for path in data_dir.glob("*"):
                if path.is_file():
                    add_file(zf, path, Path("data") / data_dir.name / path.name)
        for path in BACKBONE_DIR.rglob("*"):
            if path.is_file():
                add_file(zf, path, Path("models") / "my_tourxlm_r" / path.relative_to(BACKBONE_DIR))

    report = {
        "bundle": str(bundle_path),
        "notebook": str(notebook_path),
        "bundle_size_mb": round(bundle_path.stat().st_size / 1024 / 1024, 3),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
