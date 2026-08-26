#!/usr/bin/env python3
"""Build the A100 Colab bundle for the native Malay training ablation."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "colab_bundles"
BUNDLE_NAME = "path_ab_native_malay_v2_colab_bundle.zip"
NOTEBOOK_NAME = "path_ab_native_malay_v2_colab.ipynb"
BASE_DATA = ROOT / "data/path_ab_expanded_benchmark_20260806"
AUG_DATA = ROOT / "data/path_ab_native_malay_expanded_benchmark_20260807"
NATIVE_GOLD = ROOT / "data/malay_expansion_2026/native_final_gold_20260807"
BACKBONE_DIR = ROOT / "models/my_tourxlm_r"
SCRIPT_NAMES = [
    "train_complaint_multilabel_transformer.py",
    "train_no_complaint_gate_transformer.py",
    "paired_bootstrap_multilabel_ci.py",
    "paired_bootstrap_binary_ci.py",
    "predict_multilabel_saved_model.py",
    "predict_gate_saved_model.py",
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
            """# Path A/B + Native Malay v2: Five-Seed Controlled Ablation

This notebook tests one controlled question: **does adding adjudicated native Malay training gold improve low-resource Malay performance without changing the frozen validation, test, or Path B evaluation sets?**

- `v1 control`: the existing Path A/B training data.
- `v2 augmented`: the same data plus 482 strict-Malay gate rows and 363 strict-Malay complaint-topic rows in training only.
- `native Malay heldout`: 150 gate rows and 131 complaint-topic rows, permanently excluded from training, validation, threshold tuning, TAPT, and error-driven repair.
- Five paired seeds: 13, 42, 77, 123, 3407.

Upload `path_ab_native_malay_v2_colab_bundle.zip` to Google Drive, select an A100 GPU, and run all cells in order. Do not inspect heldout errors and then retrain on the same heldout.
"""
        ),
        code_cell(
            """# Cell 1: Mount Drive and extract the self-contained bundle
from google.colab import drive
from pathlib import Path
import json, shutil, subprocess, sys, zipfile

drive.mount('/content/drive')

BUNDLE_NAME = 'path_ab_native_malay_v2_colab_bundle.zip'
matches = list(Path('/content/drive/MyDrive').rglob(BUNDLE_NAME))
if not matches:
    raise FileNotFoundError(f'Could not find {BUNDLE_NAME} under MyDrive')

BUNDLE_ZIP = matches[0]
DRIVE_ROOT = BUNDLE_ZIP.parent
WORK = Path('/content/path_ab_native_malay_v2')
RESULT_ROOT = DRIVE_ROOT / 'path_ab_native_malay_v2_outputs'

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
            """# Cell 3: Verify the frozen data contract
import pandas as pd

BASE_ROOT = WORK / 'data' / 'path_ab_expanded_benchmark_20260806'
AUG_ROOT = WORK / 'data' / 'path_ab_native_malay_expanded_benchmark_20260807'
BASE_TOPIC, BASE_GATE = BASE_ROOT / 'topic_model', BASE_ROOT / 'gate_model'
AUG_TOPIC, AUG_GATE = AUG_ROOT / 'topic_model', AUG_ROOT / 'gate_model'

manifest = json.loads((AUG_ROOT / 'path_ab_native_malay_benchmark_manifest.json').read_text(encoding='utf-8'))
print(json.dumps(manifest['leakage_audit'], indent=2))
if manifest['leakage_audit']['status'] != 'passed':
    raise RuntimeError('Leakage audit did not pass.')
if not all(item['byte_identical'] for item in manifest['frozen_evaluation_hashes'].values()):
    raise RuntimeError('A frozen evaluation file differs between v1 and v2.')

labels = ['food','service','facility_condition','cleanliness','value','location_access','other']
label_cols = [f'ml_{label}' for label in labels]
for name, root in [('v1-control', BASE_ROOT), ('v2-augmented', AUG_ROOT)]:
    topic_train = pd.read_csv(root / 'topic_model' / 'train.csv')
    gate_train = pd.read_csv(root / 'gate_model' / 'train.csv')
    print(name, 'topic train', topic_train.shape, topic_train['lang_group_final'].value_counts().to_dict())
    print(name, 'gate train ', gate_train.shape, gate_train['is_complaint'].value_counts().to_dict())

native_topic = pd.read_csv(AUG_TOPIC / 'native_malay_heldout.csv')
native_gate = pd.read_csv(AUG_GATE / 'native_malay_heldout.csv')
print('native topic heldout', native_topic.shape, native_topic[label_cols].sum().to_dict())
print('native gate heldout ', native_gate.shape, native_gate['is_complaint'].value_counts().to_dict())
if native_gate.get('present_in_prior_tapt', pd.Series([0])).sum() != 0:
    raise RuntimeError('Native Malay heldout contains prior TAPT exposure.')

for command in [
    [sys.executable, 'scripts/train_no_complaint_gate_transformer.py',
     '--data-dir', str(AUG_GATE), '--models', 'xlmr_gate', 'my_tourxlm_r_gate',
     '--seeds', '42', '--device', 'cuda', '--max-len', '256', '--dry-run'],
    [sys.executable, 'scripts/train_complaint_multilabel_transformer.py',
     '--data-dir', str(AUG_TOPIC), '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
     '--seeds', '42', '--device', 'cuda', '--max-len', '256',
     '--epochs', '12', '--patience', '3', '--threshold-mode', 'per_label', '--dry-run'],
]:
    subprocess.run(command, cwd=WORK, check=True)
"""
        ),
        code_cell(
            """# Cell 4: Helpers
SEEDS = ['13', '42', '77', '123', '3407']

def run_cmd(command):
    print('Running:', ' '.join(map(str, command)))
    subprocess.run([str(value) for value in command], cwd=WORK, check=True)

def show_summary(out_dir):
    out_dir = Path(out_dir)
    display(pd.read_csv(out_dir / 'per_seed_summary.csv'))
    aggregate = json.loads((out_dir / 'aggregate_summary.json').read_text(encoding='utf-8'))
    print(json.dumps(aggregate, indent=2))
    return aggregate

def predict_topic_external(exp_dir, model_key, data_csv, prefix='native_malay_heldout'):
    for seed in SEEDS:
        model_dir = Path(exp_dir) / model_key / f'seed_{seed}'
        run_cmd([
            sys.executable, 'scripts/predict_multilabel_saved_model.py',
            '--model-dir', str(model_dir), '--model-key', model_key,
            '--data-csv', str(data_csv), '--out-dir', str(model_dir),
            '--output-prefix', prefix, '--device', 'cuda',
        ])

def predict_gate_external(exp_dir, model_key, data_csv, prefix='native_malay_heldout'):
    for seed in SEEDS:
        model_dir = Path(exp_dir) / model_key / f'seed_{seed}'
        run_cmd([
            sys.executable, 'scripts/predict_gate_saved_model.py',
            '--model-dir', str(model_dir), '--model-key', model_key,
            '--data-csv', str(data_csv), '--out-dir', str(model_dir),
            '--output-prefix', prefix, '--device', 'cuda',
        ])

def topic_bootstrap(model_a, model_b, split, output):
    run_cmd([
        sys.executable, 'scripts/paired_bootstrap_multilabel_ci.py',
        '--model-a', str(model_a), '--model-b', str(model_b),
        '--split', split, '--out', str(output),
    ])
    result = json.loads(Path(output).read_text(encoding='utf-8'))
    print(Path(output).name, 'supported labels:', result['supported_labels'])
    print('macro:', json.dumps(result['bootstrap']['macro_f1'], indent=2))
    print('supported macro:', json.dumps(result['bootstrap']['supported_macro_f1'], indent=2))
    return result

def gate_bootstrap(model_a, model_b, split, output):
    run_cmd([
        sys.executable, 'scripts/paired_bootstrap_binary_ci.py',
        '--model-a', str(model_a), '--model-b', str(model_b),
        '--split', split, '--out', str(output),
    ])
    result = json.loads(Path(output).read_text(encoding='utf-8'))
    print(Path(output).name, json.dumps(result['bootstrap']['f1'], indent=2))
    return result
"""
        ),
        code_cell(
            """# Cell 5: Train the frozen v1 MY-TourXLM-R control with five seeds
BASE_GATE_EXP = RESULT_ROOT / 'v1_control_gate_my_5seed'
BASE_TOPIC_EXP = RESULT_ROOT / 'v1_control_topic_my_5seed'

run_cmd([
    sys.executable, 'scripts/train_no_complaint_gate_transformer.py',
    '--data-dir', str(BASE_GATE), '--models', 'my_tourxlm_r_gate',
    '--seeds', *SEEDS, '--device', 'cuda', '--max-len', '256',
    '--epochs', '10', '--patience', '3', '--out-dir', str(BASE_GATE_EXP),
])
base_gate_summary = show_summary(BASE_GATE_EXP)

run_cmd([
    sys.executable, 'scripts/train_complaint_multilabel_transformer.py',
    '--data-dir', str(BASE_TOPIC), '--models', 'my_tourxlm_r_ml',
    '--seeds', *SEEDS, '--device', 'cuda', '--max-len', '256',
    '--epochs', '12', '--patience', '3', '--threshold-mode', 'per_label',
    '--out-dir', str(BASE_TOPIC_EXP),
])
base_topic_summary = show_summary(BASE_TOPIC_EXP)
"""
        ),
        code_cell(
            """# Cell 6: Train the v2 augmented baseline and proposed models with five seeds
AUG_GATE_EXP = RESULT_ROOT / 'v2_augmented_gate_5seed'
AUG_TOPIC_EXP = RESULT_ROOT / 'v2_augmented_topic_5seed'

run_cmd([
    sys.executable, 'scripts/train_no_complaint_gate_transformer.py',
    '--data-dir', str(AUG_GATE), '--models', 'xlmr_gate', 'my_tourxlm_r_gate',
    '--seeds', *SEEDS, '--device', 'cuda', '--max-len', '256',
    '--epochs', '10', '--patience', '3', '--out-dir', str(AUG_GATE_EXP),
])
aug_gate_summary = show_summary(AUG_GATE_EXP)

run_cmd([
    sys.executable, 'scripts/train_complaint_multilabel_transformer.py',
    '--data-dir', str(AUG_TOPIC), '--models', 'xlmr_ml', 'my_tourxlm_r_ml',
    '--seeds', *SEEDS, '--device', 'cuda', '--max-len', '256',
    '--epochs', '12', '--patience', '3', '--threshold-mode', 'per_label',
    '--out-dir', str(AUG_TOPIC_EXP),
])
aug_topic_summary = show_summary(AUG_TOPIC_EXP)
"""
        ),
        code_cell(
            """# Cell 7: Infer on the permanently locked native Malay heldout
predict_gate_external(BASE_GATE_EXP, 'my_tourxlm_r_gate', AUG_GATE / 'native_malay_heldout.csv')
predict_topic_external(BASE_TOPIC_EXP, 'my_tourxlm_r_ml', AUG_TOPIC / 'native_malay_heldout.csv')

for model_key in ['xlmr_gate', 'my_tourxlm_r_gate']:
    predict_gate_external(AUG_GATE_EXP, model_key, AUG_GATE / 'native_malay_heldout.csv')
for model_key in ['xlmr_ml', 'my_tourxlm_r_ml']:
    predict_topic_external(AUG_TOPIC_EXP, model_key, AUG_TOPIC / 'native_malay_heldout.csv')
"""
        ),
        code_cell(
            """# Cell 8: Paired bootstrap tests for architecture and native-Malay data effects
CI_DIR = RESULT_ROOT / 'paired_bootstrap_ci'
CI_DIR.mkdir(parents=True, exist_ok=True)

# Architecture effect within the same v2 augmented data.
for split in ['test', 'natural_audit', 'native_malay_heldout']:
    topic_bootstrap(
        AUG_TOPIC_EXP / 'xlmr_ml', AUG_TOPIC_EXP / 'my_tourxlm_r_ml', split,
        CI_DIR / f'architecture_my_vs_xlmr_topic_{split}.json')
    gate_bootstrap(
        AUG_GATE_EXP / 'xlmr_gate', AUG_GATE_EXP / 'my_tourxlm_r_gate', split,
        CI_DIR / f'architecture_my_vs_xlmr_gate_{split}.json')

# Data effect with the architecture fixed to MY-TourXLM-R.
for split in ['test', 'natural_audit', 'native_malay_heldout']:
    topic_bootstrap(
        BASE_TOPIC_EXP / 'my_tourxlm_r_ml', AUG_TOPIC_EXP / 'my_tourxlm_r_ml', split,
        CI_DIR / f'data_native_aug_vs_v1_topic_{split}.json')
    gate_bootstrap(
        BASE_GATE_EXP / 'my_tourxlm_r_gate', AUG_GATE_EXP / 'my_tourxlm_r_gate', split,
        CI_DIR / f'data_native_aug_vs_v1_gate_{split}.json')
"""
        ),
        code_cell(
            """# Cell 9: Evaluate the augmented MY two-stage system on frozen Path B
E2E_DIR = RESULT_ROOT / 'v2_augmented_path_b_two_stage_seed42'
TOPIC_FULL_DIR = E2E_DIR / 'topic_full_inference'
run_cmd([
    sys.executable, 'scripts/predict_multilabel_saved_model.py',
    '--model-dir', str(AUG_TOPIC_EXP / 'my_tourxlm_r_ml' / 'seed_42'),
    '--model-key', 'my_tourxlm_r_ml',
    '--data-csv', str(AUG_TOPIC / 'path_b_full_for_end_to_end.csv'),
    '--out-dir', str(TOPIC_FULL_DIR), '--device', 'cuda',
])
run_cmd([
    sys.executable, 'scripts/evaluate_path_b_two_stage.py',
    '--gate-predictions', str(AUG_GATE_EXP / 'my_tourxlm_r_gate' / 'seed_42' / 'natural_audit_predictions.csv'),
    '--topic-predictions', str(TOPIC_FULL_DIR / 'predictions.csv'),
    '--out-dir', str(E2E_DIR),
])
print((E2E_DIR / 'PATH_B_TWO_STAGE_EVALUATION.md').read_text(encoding='utf-8'))
"""
        ),
        code_cell(
            """# Cell 10: Package reports and the augmented seed-42 deployable checkpoints
reports_zip = DRIVE_ROOT / 'path_ab_native_malay_v2_reports_only.zip'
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
    for source, target in [
        (AUG_ROOT / 'path_ab_native_malay_benchmark_manifest.json', 'data_manifest/path_ab_native_malay_benchmark_manifest.json'),
        (AUG_ROOT / 'PATH_AB_NATIVE_MALAY_BENCHMARK_BUILD_REPORT.md', 'data_manifest/PATH_AB_NATIVE_MALAY_BENCHMARK_BUILD_REPORT.md'),
    ]:
        archive.write(source, target)
print('Created:', reports_zip, 'MB:', round(reports_zip.stat().st_size / 1024 / 1024, 3))

for model_dir, zip_name in [
    (AUG_GATE_EXP / 'my_tourxlm_r_gate' / 'seed_42', 'path_ab_native_malay_v2_gate_seed42_model.zip'),
    (AUG_TOPIC_EXP / 'my_tourxlm_r_ml' / 'seed_42', 'path_ab_native_malay_v2_topic_seed42_model.zip'),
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
            """## Reporting rules

1. Treat the `data_native_aug_vs_v1_*` confidence intervals as the direct test of the new Malay supervision.
2. Treat the `architecture_my_vs_xlmr_*` confidence intervals as the encoder comparison under identical v2 data.
3. The native Malay heldout has zero `cleanliness` positives. Report fixed seven-label macro-F1 and supported-label macro-F1 together.
4. Do not claim a statistically secure gain when a 95% confidence interval crosses zero.
5. Do not revise labels or thresholds after viewing native heldout errors. Use the locked 60-row reserve only for a separately declared future confirmation, not current tuning.
6. Raw pre-adjudication MASI alpha remains 0.2808; final adjudication is not inter-annotator agreement.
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
        BASE_DATA / "topic_model/train.csv",
        BASE_DATA / "gate_model/train.csv",
        AUG_DATA / "path_ab_native_malay_benchmark_manifest.json",
        AUG_DATA / "topic_model/native_malay_heldout.csv",
        AUG_DATA / "gate_model/native_malay_heldout.csv",
        NATIVE_GOLD / "native_malay_final_gold_manifest.json",
        BACKBONE_DIR / "model.safetensors",
        *[ROOT / "scripts" / name for name in SCRIPT_NAMES],
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    notebook_path = BUNDLE_DIR / NOTEBOOK_NAME
    notebook_path.write_text(
        json.dumps(build_notebook(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    bundle_path = BUNDLE_DIR / BUNDLE_NAME
    if bundle_path.exists():
        bundle_path.unlink()
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        add_file(archive, ROOT / "requirements_colab_gpu.txt", Path("requirements_colab_gpu.txt"))
        add_file(archive, notebook_path, Path(NOTEBOOK_NAME))
        for name in SCRIPT_NAMES:
            add_file(archive, ROOT / "scripts" / name, Path("scripts") / name)
        for data_dir in [BASE_DATA, AUG_DATA]:
            for path in data_dir.rglob("*"):
                if path.is_file():
                    add_file(archive, path, Path("data") / data_dir.name / path.relative_to(data_dir))
        for path in NATIVE_GOLD.rglob("*"):
            if path.is_file():
                add_file(
                    archive,
                    path,
                    Path("data/native_final_gold_20260807") / path.relative_to(NATIVE_GOLD),
                )
        for path in BACKBONE_DIR.rglob("*"):
            if path.is_file():
                add_file(archive, path, Path("models/my_tourxlm_r") / path.relative_to(BACKBONE_DIR))

    with zipfile.ZipFile(bundle_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt zip member: {bad_member}")
        members = archive.namelist()
        duplicate_members = sorted({name for name in members if members.count(name) > 1})
        if duplicate_members:
            raise ValueError(f"Duplicate zip members: {duplicate_members[:10]}")
    report = {
        "bundle": str(bundle_path),
        "notebook": str(notebook_path),
        "bundle_size_mb": round(bundle_path.stat().st_size / 1024 / 1024, 3),
        "zip_members": len(members),
        "zip_test": "passed",
    }
    (BUNDLE_DIR / "path_ab_native_malay_v2_bundle_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
