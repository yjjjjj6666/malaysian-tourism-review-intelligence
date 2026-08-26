#!/usr/bin/env python3
"""Build the self-contained A100 Colab bundle for the Path A/B benchmark."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "colab_bundles"
BUNDLE_NAME = "path_ab_expanded_benchmark_v1_colab_bundle.zip"
NOTEBOOK_NAME = "path_ab_expanded_benchmark_v1_colab.ipynb"
DATA_DIR = ROOT / "data/path_ab_expanded_benchmark_20260806"
BACKBONE_DIR = ROOT / "models/my_tourxlm_r"
SCRIPT_NAMES = [
    "train_complaint_multilabel_transformer.py",
    "train_no_complaint_gate_transformer.py",
    "paired_bootstrap_multilabel_ci.py",
    "predict_multilabel_saved_model.py",
    "evaluate_path_b_two_stage.py",
]


def markdown_cell(text: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(text: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def build_notebook() -> dict[str, object]:
    cells = [
        markdown_cell(
            """# Path A/B Expanded Benchmark v1

This notebook trains and evaluates two linked components on the rebuilt leakage-safe benchmark:

1. A binary no-complaint gate.
2. A seven-topic multi-label complaint model.

The internal train/validation/test split was rebuilt once at normalized-text level. The locked 789-row Path B public-source set is evaluation-only. It is never used for training, validation, threshold selection, TAPT, or error-driven repair.

Upload `path_ab_expanded_benchmark_v1_colab_bundle.zip` to Google Drive, select an A100 GPU, and run every cell in order.
"""
        ),
        code_cell(
            """# Cell 1: Mount Drive and extract the self-contained bundle
from google.colab import drive
from pathlib import Path
import json, shutil, subprocess, sys, zipfile

drive.mount('/content/drive')

BUNDLE_NAME = 'path_ab_expanded_benchmark_v1_colab_bundle.zip'
matches = list(Path('/content/drive/MyDrive').rglob(BUNDLE_NAME))
if not matches:
    raise FileNotFoundError(f'Could not find {BUNDLE_NAME} under MyDrive')

BUNDLE_ZIP = matches[0]
DRIVE_ROOT = BUNDLE_ZIP.parent
WORK = Path('/content/path_ab_expanded_benchmark_v1')
RESULT_ROOT = DRIVE_ROOT / 'path_ab_expanded_benchmark_v1_outputs'

if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(BUNDLE_ZIP, 'r') as archive:
    archive.extractall(WORK)
RESULT_ROOT.mkdir(parents=True, exist_ok=True)

print('Bundle:', BUNDLE_ZIP)
print('Work:', WORK)
print('Results:', RESULT_ROOT)
"""
        ),
        code_cell(
            """# Cell 2: Install dependencies and require CUDA
subprocess.run([
    sys.executable, '-m', 'pip', 'install', '-q', '-r',
    str(WORK / 'requirements_colab_gpu.txt')
], check=True)

import torch
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError('A CUDA GPU is required.')
print('GPU:', torch.cuda.get_device_name(0))
"""
        ),
        code_cell(
            """# Cell 3: Verify the frozen data contract and dry-run both trainers
import pandas as pd

DATA_ROOT = WORK / 'data' / 'path_ab_expanded_benchmark_20260806'
TOPIC_DATA = DATA_ROOT / 'topic_model'
GATE_DATA = DATA_ROOT / 'gate_model'
manifest = json.loads((DATA_ROOT / 'path_ab_expanded_benchmark_manifest.json').read_text(encoding='utf-8'))
print(json.dumps(manifest['leakage_audit'], indent=2))
if manifest['leakage_audit']['status'] != 'passed':
    raise RuntimeError('Leakage audit did not pass.')

labels = ['food','service','facility_condition','cleanliness','value','location_access','other']
label_cols = [f'ml_{label}' for label in labels]
for split in ['train', 'val', 'test', 'natural_audit']:
    topic = pd.read_csv(TOPIC_DATA / f'{split}.csv')
    gate = pd.read_csv(GATE_DATA / f'{split}.csv')
    print('topic', split, topic.shape, topic[label_cols].sum().to_dict())
    print('gate ', split, gate.shape, gate['is_complaint'].value_counts().to_dict())

for command in [
    [sys.executable, 'scripts/train_no_complaint_gate_transformer.py',
     '--data-dir', str(GATE_DATA), '--models', 'xlmr_gate', 'my_tourxlm_r_gate',
     '--seeds', '42', '--device', 'cuda', '--dry-run'],
    [sys.executable, 'scripts/train_complaint_multilabel_transformer.py',
     '--data-dir', str(TOPIC_DATA), '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
     '--seeds', '42', '--device', 'cuda', '--max-len', '256',
     '--epochs', '12', '--patience', '3', '--threshold-mode', 'per_label', '--dry-run'],
]:
    print('Dry run:', ' '.join(map(str, command)))
    subprocess.run(command, cwd=WORK, check=True)
"""
        ),
        code_cell(
            """# Cell 4: Helpers
import pandas as pd

SEEDS = ['13', '42', '77', '123', '3407']

def run_cmd(command):
    print('Running:', ' '.join(map(str, command)))
    subprocess.run([str(value) for value in command], cwd=WORK, check=True)

def show_summary(out_dir):
    out_dir = Path(out_dir)
    summary = pd.read_csv(out_dir / 'per_seed_summary.csv')
    display(summary)
    aggregate = json.loads((out_dir / 'aggregate_summary.json').read_text(encoding='utf-8'))
    print(json.dumps(aggregate, indent=2))
    return aggregate

def run_topic_bootstrap(out_dir, split):
    out_dir = Path(out_dir)
    output = out_dir / f'bootstrap_my_vs_xlmr_{split}.json'
    run_cmd([
        sys.executable, 'scripts/paired_bootstrap_multilabel_ci.py',
        '--model-a', str(out_dir / 'xlmr_ml'),
        '--model-b', str(out_dir / 'my_tourxlm_r_ml'),
        '--split', split,
        '--out', str(output),
    ])
    result = json.loads(output.read_text(encoding='utf-8'))
    print(output.name)
    print(json.dumps(result['bootstrap']['macro_f1'], indent=2))
    print('seed wins:', result['seed_wins_macro_f1'])
    return result
"""
        ),
        code_cell(
            """# Cell 5: Train the no-complaint gate with five seeds
GATE_EXP = RESULT_ROOT / 'gate_5seed_len256'
run_cmd([
    sys.executable, 'scripts/train_no_complaint_gate_transformer.py',
    '--data-dir', str(GATE_DATA),
    '--models', 'xlmr_gate', 'my_tourxlm_r_gate',
    '--seeds', *SEEDS,
    '--device', 'cuda',
    '--max-len', '256',
    '--epochs', '10',
    '--patience', '3',
    '--out-dir', str(GATE_EXP),
])
gate_summary = show_summary(GATE_EXP)
"""
        ),
        code_cell(
            """# Cell 6: Train the seven-topic model with five seeds
TOPIC_EXP = RESULT_ROOT / 'topic_5seed_len256_ep12_per_label'
run_cmd([
    sys.executable, 'scripts/train_complaint_multilabel_transformer.py',
    '--data-dir', str(TOPIC_DATA),
    '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
    '--seeds', *SEEDS,
    '--device', 'cuda',
    '--max-len', '256',
    '--epochs', '12',
    '--patience', '3',
    '--threshold-mode', 'per_label',
    '--out-dir', str(TOPIC_EXP),
])
topic_summary = show_summary(TOPIC_EXP)
bootstrap_internal_test = run_topic_bootstrap(TOPIC_EXP, 'test')
bootstrap_path_b_complaints = run_topic_bootstrap(TOPIC_EXP, 'natural_audit')
"""
        ),
        code_cell(
            """# Cell 7: Run the complete MY-TourXLM-R two-stage pipeline on all 789 Path B rows
E2E_DIR = RESULT_ROOT / 'path_b_two_stage_seed42'
TOPIC_FULL_DIR = E2E_DIR / 'topic_full_inference'
run_cmd([
    sys.executable, 'scripts/predict_multilabel_saved_model.py',
    '--model-dir', str(TOPIC_EXP / 'my_tourxlm_r_ml' / 'seed_42'),
    '--model-key', 'my_tourxlm_r_ml',
    '--data-csv', str(TOPIC_DATA / 'path_b_full_for_end_to_end.csv'),
    '--out-dir', str(TOPIC_FULL_DIR),
    '--device', 'cuda',
])
run_cmd([
    sys.executable, 'scripts/evaluate_path_b_two_stage.py',
    '--gate-predictions', str(GATE_EXP / 'my_tourxlm_r_gate' / 'seed_42' / 'natural_audit_predictions.csv'),
    '--topic-predictions', str(TOPIC_FULL_DIR / 'predictions.csv'),
    '--out-dir', str(E2E_DIR),
])
two_stage = json.loads((E2E_DIR / 'path_b_two_stage_metrics.json').read_text(encoding='utf-8'))
print(json.dumps(two_stage, indent=2))
"""
        ),
        code_cell(
            """# Cell 8: Package reports and seed-42 deployable checkpoints to Drive
reports_zip = DRIVE_ROOT / 'path_ab_expanded_benchmark_v1_reports_only.zip'
if reports_zip.exists():
    reports_zip.unlink()
with zipfile.ZipFile(reports_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for path in RESULT_ROOT.rglob('*'):
        if not path.is_file():
            continue
        relative = path.relative_to(RESULT_ROOT)
        if path.name == 'model_state.pt' or 'tokenizer' in relative.parts:
            continue
        archive.write(path, relative)
    for name in ['path_ab_expanded_benchmark_manifest.json', 'PATH_AB_EXPANDED_BENCHMARK_BUILD_REPORT.md']:
        path = DATA_ROOT / name
        archive.write(path, Path('data_manifest') / name)
print('Created:', reports_zip, 'MB:', round(reports_zip.stat().st_size / 1024 / 1024, 3))

for model_dir, zip_name in [
    (GATE_EXP / 'my_tourxlm_r_gate' / 'seed_42', 'path_ab_expanded_benchmark_v1_gate_seed42_model.zip'),
    (TOPIC_EXP / 'my_tourxlm_r_ml' / 'seed_42', 'path_ab_expanded_benchmark_v1_topic_seed42_model.zip'),
]:
    output = DRIVE_ROOT / zip_name
    if output.exists():
        output.unlink()
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in model_dir.rglob('*'):
            if path.is_file():
                archive.write(path, path.relative_to(model_dir.parent))
    print('Created:', output, 'MB:', round(output.stat().st_size / 1024 / 1024, 3))
"""
        ),
        markdown_cell(
            """## Reporting rule

- The internal controlled test and Path B complaint-only results are separate claims.
- Path B is a same-domain public-source held-out check, not a cross-domain benchmark.
- The full 789-row two-stage score evaluates routing plus topic prediction.
- Path B has one Chinese row and no Chinese complaint-topic row. Do not claim Chinese topic generalisation from Path B.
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


def add_file(archive: zipfile.ZipFile, source: Path, target: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(source)
    archive.write(source, target.as_posix())


def main() -> int:
    required = [
        ROOT / "requirements_colab_gpu.txt",
        DATA_DIR / "path_ab_expanded_benchmark_manifest.json",
        DATA_DIR / "topic_model/train.csv",
        DATA_DIR / "topic_model/val.csv",
        DATA_DIR / "topic_model/test.csv",
        DATA_DIR / "topic_model/natural_audit.csv",
        DATA_DIR / "topic_model/path_b_full_for_end_to_end.csv",
        DATA_DIR / "gate_model/train.csv",
        DATA_DIR / "gate_model/val.csv",
        DATA_DIR / "gate_model/test.csv",
        DATA_DIR / "gate_model/natural_audit.csv",
        BACKBONE_DIR / "model.safetensors",
        *[ROOT / "scripts" / name for name in SCRIPT_NAMES],
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    notebook_path = BUNDLE_DIR / NOTEBOOK_NAME
    notebook_path.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=2), encoding="utf-8")
    bundle_path = BUNDLE_DIR / BUNDLE_NAME
    if bundle_path.exists():
        bundle_path.unlink()
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        add_file(archive, ROOT / "requirements_colab_gpu.txt", Path("requirements_colab_gpu.txt"))
        for name in SCRIPT_NAMES:
            add_file(archive, ROOT / "scripts" / name, Path("scripts") / name)
        for path in DATA_DIR.rglob("*"):
            if path.is_file():
                add_file(archive, path, Path("data") / DATA_DIR.name / path.relative_to(DATA_DIR))
        for path in BACKBONE_DIR.rglob("*"):
            if path.is_file():
                add_file(archive, path, Path("models/my_tourxlm_r") / path.relative_to(BACKBONE_DIR))

    with zipfile.ZipFile(bundle_path, "r") as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt zip member: {bad}")
        member_count = len(archive.namelist())
    report = {
        "bundle": str(bundle_path),
        "notebook": str(notebook_path),
        "bundle_size_mb": round(bundle_path.stat().st_size / 1024 / 1024, 3),
        "zip_members": member_count,
    }
    (BUNDLE_DIR / "path_ab_expanded_benchmark_v1_bundle_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
