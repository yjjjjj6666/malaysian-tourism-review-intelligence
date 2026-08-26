"""Build a Colab bundle for Round 6 targeted adjudicated evaluation.

The bundle trains the same multi-label model family as Round 5, but evaluates
on the Round 6 targeted adjudicated test and natural audit labels.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BUNDLE_DIR = ROOT / "colab_bundles"
BUNDLE_NAME = "round6_targeted_eval_colab_bundle.zip"
NOTEBOOK_NAME = "round6_targeted_eval_colab.ipynb"

DATA_DIR = ROOT / "data" / "complaint_multilabel_round6_targeted_eval"
BACKBONE_DIR = ROOT / "models" / "my_tourxlm_r"
REQUIRED_FILES = [
    ROOT / "requirements_colab_gpu.txt",
    ROOT / "scripts" / "train_complaint_multilabel_transformer.py",
    ROOT / "scripts" / "train_complaint_multilabel_cue_transformer.py",
    ROOT / "scripts" / "paired_bootstrap_multilabel_ci.py",
    DATA_DIR / "train.csv",
    DATA_DIR / "val.csv",
    DATA_DIR / "test.csv",
    DATA_DIR / "natural_audit.csv",
    DATA_DIR / "round6_targeted_eval_data_summary.json",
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
            """# Round 6 Targeted Adjudicated Evaluation

This notebook trains and evaluates the P2 multi-label complaint models using
the Round 6 targeted adjudicated test and natural audit labels.

Upload `round6_targeted_eval_colab_bundle.zip` anywhere under Google Drive.
The notebook will search for it automatically.
"""
        ),
        code_cell(
            """# Cell 1: Mount Drive and unzip bundle
from google.colab import drive
from pathlib import Path
import json, os, shutil, subprocess, sys, zipfile

drive.mount('/content/drive')

BUNDLE_NAME = 'round6_targeted_eval_colab_bundle.zip'
matches = list(Path('/content/drive/MyDrive').rglob(BUNDLE_NAME))
if not matches:
    raise FileNotFoundError(f'Could not find {BUNDLE_NAME} under /content/drive/MyDrive')
BUNDLE_ZIP = matches[0]
DRIVE_ROOT = BUNDLE_ZIP.parent
WORK = Path('/content/round6_targeted_eval_colab_bundle')
RESULT_ROOT = DRIVE_ROOT / 'round6_targeted_eval_outputs'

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
    WORK / 'scripts' / 'train_complaint_multilabel_cue_transformer.py',
    WORK / 'scripts' / 'paired_bootstrap_multilabel_ci.py',
    WORK / 'requirements_colab_gpu.txt',
    WORK / 'models' / 'my_tourxlm_r' / 'model.safetensors',
    WORK / 'data' / 'complaint_multilabel_round6_targeted_eval' / 'train.csv',
    WORK / 'data' / 'complaint_multilabel_round6_targeted_eval' / 'val.csv',
    WORK / 'data' / 'complaint_multilabel_round6_targeted_eval' / 'test.csv',
    WORK / 'data' / 'complaint_multilabel_round6_targeted_eval' / 'natural_audit.csv',
]
missing = [str(p) for p in required if not p.exists()]
if missing:
    raise FileNotFoundError('Missing extracted files:\\n' + '\\n'.join(missing))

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
            """# Cell 3: Inspect Round 6 targeted evaluation data
import json, pandas as pd, subprocess, sys

DATA_DIR = WORK / 'data' / 'complaint_multilabel_round6_targeted_eval'
summary = json.loads((DATA_DIR / 'round6_targeted_eval_data_summary.json').read_text(encoding='utf-8'))
print(json.dumps(summary, ensure_ascii=False, indent=2))

for split in ['train', 'val', 'test', 'natural_audit']:
    df = pd.read_csv(DATA_DIR / f'{split}.csv')
    print(split, df.shape, 'mean label count:', round(df[[f'ml_{x}' for x in ['food','service','facility_condition','cleanliness','value','location_access','other']]].sum(axis=1).mean(), 4))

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
print('Running dry run:', ' '.join(cmd))
subprocess.run(cmd, cwd=WORK, check=True)
"""
        ),
        code_cell(
            """# Cell 4: Helpers
from pathlib import Path
import json, pandas as pd, subprocess, sys, zipfile, shutil

DATA_DIR = WORK / 'data' / 'complaint_multilabel_round6_targeted_eval'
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
            """# Cell 5: Main 5-seed run, max_len=192, per-label thresholds
EXP_A = RESULT_ROOT / 'round6_targeted_eval_5seed_len192_per_label'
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
            """# Cell 6: Optional robustness run, max_len=256, epochs=12, patience=3
RUN_LEN256_EP12 = True

if RUN_LEN256_EP12:
    EXP_B = RESULT_ROOT / 'round6_targeted_eval_5seed_len256_ep12_per_label'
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
    print('Skipped robustness run.')
"""
        ),
        code_cell(
            """# Cell 7: Optional cue model check against MY-TourXLM-R-ML
RUN_CUE = False

if RUN_CUE:
    EXP_C = RESULT_ROOT / 'round6_targeted_eval_cue_5seed_len192_per_label'
    cmd = [
        sys.executable,
        'scripts/train_complaint_multilabel_cue_transformer.py',
        '--data-dir', str(DATA_DIR),
        '--models', 'my_tourxlm_r_ml', 'my_tourxlm_r_ml_cue',
        '--seeds', *SEEDS,
        '--device', 'cuda',
        '--threshold-mode', 'per_label',
        '--out-dir', str(EXP_C),
    ]
    run_cmd(cmd)
    summary_c = show_summary(EXP_C)
else:
    print('Skipped cue model check. Set RUN_CUE = True only after the main run finishes.')
"""
        ),
        code_cell(
            """# Cell 8: Zip reports and one deployable seed_42 model
REPORT_ZIP = DRIVE_ROOT / 'round6_targeted_eval_reports_only.zip'
MODEL_ZIP = DRIVE_ROOT / 'round6_targeted_eval_my_tourxlm_r_ml_seed42_model.zip'

def include_report_file(path):
    name = path.name
    if name in {'aggregate_summary.json', 'per_seed_summary.csv'}:
        return True
    if name.startswith('bootstrap_') and name.endswith('.json'):
        return True
    if name in {'metrics.json', 'test_predictions.csv', 'natural_audit_predictions.csv', 'val_predictions.csv'}:
        return True
    return False

with zipfile.ZipFile(REPORT_ZIP, 'w', zipfile.ZIP_DEFLATED) as zf:
    for path in RESULT_ROOT.rglob('*'):
        if path.is_file() and include_report_file(path):
            zf.write(path, path.relative_to(RESULT_ROOT))
print('Created report zip:', REPORT_ZIP, 'MB:', REPORT_ZIP.stat().st_size / 1024 / 1024)

seed42 = RESULT_ROOT / 'round6_targeted_eval_5seed_len192_per_label' / 'my_tourxlm_r_ml' / 'seed_42'
if seed42.exists():
    with zipfile.ZipFile(MODEL_ZIP, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in seed42.rglob('*'):
            if path.is_file():
                zf.write(path, path.relative_to(seed42.parent))
    print('Created model zip:', MODEL_ZIP, 'MB:', MODEL_ZIP.stat().st_size / 1024 / 1024)
else:
    print('Seed 42 model folder not found yet:', seed42)
"""
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def add_file(zf: zipfile.ZipFile, path: Path, arcname: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    zf.write(path, arcname.as_posix())


def build_bundle() -> Path:
    missing = [str(path) for path in REQUIRED_FILES if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = BUNDLE_DIR / BUNDLE_NAME
    notebook_path = BUNDLE_DIR / NOTEBOOK_NAME
    notebook_path.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=2), encoding="utf-8")

    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        add_file(zf, ROOT / "requirements_colab_gpu.txt", Path("requirements_colab_gpu.txt"))
        for script_name in [
            "train_complaint_multilabel_transformer.py",
            "train_complaint_multilabel_cue_transformer.py",
            "paired_bootstrap_multilabel_ci.py",
        ]:
            add_file(zf, ROOT / "scripts" / script_name, Path("scripts") / script_name)
        for data_file in ["train.csv", "val.csv", "test.csv", "natural_audit.csv", "round6_targeted_eval_data_summary.json"]:
            add_file(zf, DATA_DIR / data_file, Path("data") / "complaint_multilabel_round6_targeted_eval" / data_file)
        for model_file in [
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "sentencepiece.bpe.model",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ]:
            add_file(zf, BACKBONE_DIR / model_file, Path("models") / "my_tourxlm_r" / model_file)
        add_file(zf, notebook_path, Path(NOTEBOOK_NAME))
    return bundle_path


def main() -> int:
    bundle_path = build_bundle()
    print(f"Wrote {bundle_path}")
    print(f"Size MB: {bundle_path.stat().st_size / 1024 / 1024:.2f}")
    print(f"Notebook: {BUNDLE_DIR / NOTEBOOK_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
