"""Build a Colab bundle for Round 8 targeted adjudicated evaluation.

Round 8 is an evaluation-label repair set. The bundle keeps train/validation
unchanged and evaluates on Round 8 updated test and natural audit labels.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "colab_bundles"
BUNDLE_NAME = "round8_targeted_eval_colab_bundle.zip"
NOTEBOOK_NAME = "round8_targeted_eval_colab.ipynb"

DATA_DIR = ROOT / "data" / "complaint_multilabel_round8_targeted_eval"
BACKBONE_DIR = ROOT / "models" / "my_tourxlm_r"
REQUIRED_FILES = [
    ROOT / "requirements_colab_gpu.txt",
    ROOT / "scripts" / "train_complaint_multilabel_transformer.py",
    ROOT / "scripts" / "paired_bootstrap_multilabel_ci.py",
    DATA_DIR / "train.csv",
    DATA_DIR / "val.csv",
    DATA_DIR / "test.csv",
    DATA_DIR / "natural_audit.csv",
    DATA_DIR / "round8_targeted_eval_data_summary.json",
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
            """# Round 8 Targeted Evaluation - P2 Training Notebook

This notebook trains `XLM-R-ML` and `MY-TourXLM-R-ML` on the unchanged training split, then evaluates on the Round 8 adjudicated test and natural audit labels.

Upload `round8_targeted_eval_colab_bundle.zip` to Google Drive. The notebook will search for it under `MyDrive`.
"""
        ),
        code_cell(
            """# Cell 1: Mount Drive and unzip bundle
from google.colab import drive
from pathlib import Path
import json, shutil, subprocess, sys, zipfile

drive.mount('/content/drive')

BUNDLE_NAME = 'round8_targeted_eval_colab_bundle.zip'
matches = list(Path('/content/drive/MyDrive').rglob(BUNDLE_NAME))
if not matches:
    raise FileNotFoundError(f'Could not find {BUNDLE_NAME} under /content/drive/MyDrive')

BUNDLE_ZIP = matches[0]
DRIVE_ROOT = BUNDLE_ZIP.parent
WORK = Path('/content/round8_targeted_eval_colab_bundle')
RESULT_ROOT = DRIVE_ROOT / 'round8_targeted_eval_outputs'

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
    WORK / 'scripts' / 'paired_bootstrap_multilabel_ci.py',
    WORK / 'requirements_colab_gpu.txt',
    WORK / 'models' / 'my_tourxlm_r' / 'model.safetensors',
    WORK / 'data' / 'complaint_multilabel_round8_targeted_eval' / 'train.csv',
    WORK / 'data' / 'complaint_multilabel_round8_targeted_eval' / 'val.csv',
    WORK / 'data' / 'complaint_multilabel_round8_targeted_eval' / 'test.csv',
    WORK / 'data' / 'complaint_multilabel_round8_targeted_eval' / 'natural_audit.csv',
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
            """# Cell 3: Inspect data and run loader dry-run
import json, pandas as pd, subprocess, sys

DATA_DIR = WORK / 'data' / 'complaint_multilabel_round8_targeted_eval'
summary = json.loads((DATA_DIR / 'round8_targeted_eval_data_summary.json').read_text(encoding='utf-8'))
print(json.dumps(summary, ensure_ascii=False, indent=2))

label_names = ['food','service','facility_condition','cleanliness','value','location_access','other']
label_cols = [f'ml_{x}' for x in label_names]
for split in ['train', 'val', 'test', 'natural_audit']:
    df = pd.read_csv(DATA_DIR / f'{split}.csv')
    print(split, df.shape, 'mean label count:', round(df[label_cols].sum(axis=1).mean(), 4))

cmd = [
    sys.executable,
    'scripts/train_complaint_multilabel_transformer.py',
    '--data-dir', str(DATA_DIR),
    '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
    '--seeds', '42',
    '--device', 'cuda',
    '--max-len', '256',
    '--epochs', '12',
    '--patience', '3',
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
import json, pandas as pd, subprocess, sys, zipfile

DATA_DIR = WORK / 'data' / 'complaint_multilabel_round8_targeted_eval'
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
            """# Cell 5: Main Round 8 5-seed run, len256 ep12 per-label thresholds
EXP_MAIN = RESULT_ROOT / 'round8_targeted_eval_5seed_len256_ep12_per_label'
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
    '--out-dir', str(EXP_MAIN),
]
run_cmd(cmd)
summary_main = show_summary(EXP_MAIN)
boot_main_test = run_bootstrap(EXP_MAIN, 'test')
boot_main_audit = run_bootstrap(EXP_MAIN, 'natural_audit')
"""
        ),
        code_cell(
            """# Cell 6: Optional comparison run, len192 ep8
RUN_LEN192 = False

if RUN_LEN192:
    EXP_LEN192 = RESULT_ROOT / 'round8_targeted_eval_5seed_len192_per_label'
    cmd = [
        sys.executable,
        'scripts/train_complaint_multilabel_transformer.py',
        '--data-dir', str(DATA_DIR),
        '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
        '--seeds', *SEEDS,
        '--device', 'cuda',
        '--threshold-mode', 'per_label',
        '--out-dir', str(EXP_LEN192),
    ]
    run_cmd(cmd)
    summary_len192 = show_summary(EXP_LEN192)
    boot_len192_test = run_bootstrap(EXP_LEN192, 'test')
    boot_len192_audit = run_bootstrap(EXP_LEN192, 'natural_audit')
else:
    print('Skipped len192 comparison. Set RUN_LEN192 = True only if needed.')
"""
        ),
        code_cell(
            """# Cell 7: Zip reports and seed_42 deployable model back to Drive
from pathlib import Path
import zipfile

EXP_MAIN = RESULT_ROOT / 'round8_targeted_eval_5seed_len256_ep12_per_label'

reports_zip = DRIVE_ROOT / 'round8_targeted_eval_reports_only.zip'
if reports_zip.exists():
    reports_zip.unlink()
with zipfile.ZipFile(reports_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for path in EXP_MAIN.rglob('*'):
        if path.is_file() and path.name != 'model_state.pt':
            zf.write(path, path.relative_to(RESULT_ROOT))
print('Created reports zip:', reports_zip)
print('Reports size MB:', reports_zip.stat().st_size / 1024 / 1024)

seed42_dir = EXP_MAIN / 'my_tourxlm_r_ml' / 'seed_42'
model_zip = DRIVE_ROOT / 'round8_targeted_eval_my_tourxlm_r_ml_seed42_model.zip'
if model_zip.exists():
    model_zip.unlink()
with zipfile.ZipFile(model_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for path in seed42_dir.rglob('*'):
        if path.is_file():
            zf.write(path, Path('seed_42') / path.relative_to(seed42_dir))
print('Created model zip:', model_zip)
print('Model size MB:', model_zip.stat().st_size / 1024 / 1024)
"""
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
            "colab": {"provenance": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def add_file(zipf: zipfile.ZipFile, path: Path, arcname: str | Path | None = None) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    zipf.write(path, arcname or path.relative_to(ROOT))


def main() -> int:
    missing = [str(path) for path in REQUIRED_FILES if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    notebook_path = BUNDLE_DIR / NOTEBOOK_NAME
    notebook = build_notebook()
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")

    bundle_path = BUNDLE_DIR / BUNDLE_NAME
    if bundle_path.exists():
        bundle_path.unlink()
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        for path in REQUIRED_FILES:
            add_file(zipf, path)
        add_file(zipf, notebook_path, NOTEBOOK_NAME)

    manifest = {
        "bundle": str(bundle_path),
        "notebook": str(notebook_path),
        "data_dir": str(DATA_DIR),
        "included_files": [str(path.relative_to(ROOT)) for path in REQUIRED_FILES] + [NOTEBOOK_NAME],
        "leakage_policy": "Round 8 labels update only test/natural_audit. Train and validation are unchanged.",
    }
    (BUNDLE_DIR / "round8_targeted_eval_bundle_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Bundle size MB: {bundle_path.stat().st_size / 1024 / 1024:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
