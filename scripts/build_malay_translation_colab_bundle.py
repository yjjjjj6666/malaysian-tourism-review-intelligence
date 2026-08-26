#!/usr/bin/env python3
"""Build a Drive/Colab bundle for training-only English-to-Malay drafts."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "colab_bundles"
BUNDLE_NAME = "malay_translation_nllb_v1_colab_bundle.zip"
NOTEBOOK_NAME = "malay_translation_nllb_v1_colab.ipynb"
SOURCE = ROOT / "data/malay_expansion_2026/malay_translation_source_420.csv"
TRANSLATOR = ROOT / "scripts/translate_english_gold_to_malay.py"
PROTOCOL = ROOT / "data/malay_expansion_2026/MALAY_EXPANSION_PROTOCOL.md"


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


def notebook() -> dict[str, object]:
    cells = [
        markdown_cell(
            """# Malay Training Augmentation with NLLB

This notebook creates 420 English-to-Malay machine-translation drafts from
English complaint rows in the internal **training split only**. The drafts are
not final gold labels. A bilingual reviewer must verify meaning and label
preservation before use. These rows must never enter validation, test, audit,
threshold selection, or the count of authentic Malay reviews.

Upload `malay_translation_nllb_v1_colab_bundle.zip` to Google Drive, select an
A100 GPU, and run all cells in order.
"""
        ),
        code_cell(
            """# Cell 1: Mount Drive and extract the bundle
from google.colab import drive
from pathlib import Path
import json, shutil, subprocess, sys, zipfile

drive.mount('/content/drive')

BUNDLE_NAME = 'malay_translation_nllb_v1_colab_bundle.zip'
matches = list(Path('/content/drive/MyDrive').rglob(BUNDLE_NAME))
if not matches:
    raise FileNotFoundError(f'Could not find {BUNDLE_NAME} under MyDrive')

BUNDLE_ZIP = matches[0]
DRIVE_ROOT = BUNDLE_ZIP.parent
WORK = Path('/content/malay_translation_nllb_v1')
RESULT_ROOT = DRIVE_ROOT / 'malay_translation_nllb_v1_outputs'
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(BUNDLE_ZIP, 'r') as archive:
    archive.extractall(WORK)
RESULT_ROOT.mkdir(parents=True, exist_ok=True)
print('Bundle:', BUNDLE_ZIP)
print('Results:', RESULT_ROOT)
"""
        ),
        code_cell(
            """# Cell 2: Install translation dependencies and require CUDA
subprocess.run([
    sys.executable, '-m', 'pip', 'install', '-q',
    'transformers>=4.48,<5', 'sentencepiece>=0.2', 'sacremoses>=0.1',
], check=True)

import torch
print('torch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError('Select a GPU runtime before continuing.')
print('GPU:', torch.cuda.get_device_name(0))
"""
        ),
        code_cell(
            """# Cell 3: Verify the source contract
import pandas as pd

source = pd.read_csv(WORK / 'data' / 'malay_translation_source_420.csv')
required = {
    'translation_id', 'text', 'source_language', 'target_language',
    'machine_translation_malay', 'translation_status', 'training_only'
}
missing = sorted(required - set(source.columns))
if missing:
    raise ValueError(f'Missing columns: {missing}')
if len(source) != 420:
    raise ValueError(f'Expected 420 rows, found {len(source)}')
if source['translation_id'].duplicated().any():
    raise ValueError('Duplicate translation_id values found.')
if not source['source_language'].eq('en').all():
    raise ValueError('All source rows must be English.')
if not source['target_language'].eq('ms').all():
    raise ValueError('All target rows must be Malay.')
if not source['training_only'].eq('yes').all():
    raise ValueError('All rows must be training-only.')
print(source[['translation_id', 'source_label_set', 'training_only']].head())
print('Rows:', len(source))
"""
        ),
        code_cell(
            """# Cell 4: Translate English training rows into Malay drafts
OUTPUT = RESULT_ROOT / 'malay_translation_draft_420.csv'
command = [
    sys.executable, str(WORK / 'scripts' / 'translate_english_gold_to_malay.py'),
    '--input-csv', str(WORK / 'data' / 'malay_translation_source_420.csv'),
    '--output-csv', str(OUTPUT),
    '--device', 'cuda',
    '--batch-size', '8',
    '--max-source-length', '768',
    '--max-new-tokens', '768',
    '--num-beams', '4',
    '--resume',
]
print('Running:', ' '.join(command))
subprocess.run(command, check=True)
"""
        ),
        code_cell(
            """# Cell 5: Validate and package the draft for human review
draft = pd.read_csv(OUTPUT, keep_default_na=False)
translated = draft['machine_translation_malay'].str.strip().ne('')
print('Translated:', int(translated.sum()), '/', len(draft))
if not translated.all():
    raise ValueError('Some translation drafts are blank. Re-run Cell 4 with --resume.')

display(draft[[
    'translation_id', 'text', 'machine_translation_malay',
    'source_label_set', 'translation_status'
]].head(10))

review_zip = DRIVE_ROOT / 'malay_translation_draft_420_for_human_review.zip'
if review_zip.exists():
    review_zip.unlink()
with zipfile.ZipFile(review_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    archive.write(OUTPUT, OUTPUT.name)
    archive.write(WORK / 'MALAY_EXPANSION_PROTOCOL.md', 'MALAY_EXPANSION_PROTOCOL.md')
print('Created:', review_zip)
"""
        ),
        markdown_cell(
            """## Required next step

Return `malay_translation_draft_420_for_human_review.zip`. A bilingual reviewer
must fill `human_corrected_malay`, `translation_status`, `meaning_preserved`,
`labels_preserved`, and `reviewer_notes`. Only accepted or corrected rows may be
considered for the training-only ablation.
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


def main() -> int:
    required = [SOURCE, TRANSLATOR, PROTOCOL]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    notebook_path = OUT_DIR / NOTEBOOK_NAME
    notebook_path.write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding="utf-8")

    bundle_path = OUT_DIR / BUNDLE_NAME
    if bundle_path.exists():
        bundle_path.unlink()
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(SOURCE, "data/malay_translation_source_420.csv")
        archive.write(TRANSLATOR, "scripts/translate_english_gold_to_malay.py")
        archive.write(PROTOCOL, "MALAY_EXPANSION_PROTOCOL.md")
    with zipfile.ZipFile(bundle_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise ValueError(f"Corrupt bundle member: {bad_member}")

    manifest = {
        "bundle": str(bundle_path),
        "notebook": str(notebook_path),
        "rows": 420,
        "source_split": "internal_train_only",
        "target_language": "ms",
        "evaluation_use": "prohibited",
        "human_review": "mandatory",
    }
    manifest_path = OUT_DIR / "malay_translation_nllb_v1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
