"""
Build a Google-Drive-friendly Colab bundle for sentiment multi-seed runs.

Main comparison:
1. plain review-level mBERT
2. LAMS-mBERT
3. plain review-level XLM-R
4. Route-B XLM-R + LangGate
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "colab_bundles" / "sentiment_lams_multiseed"
PAYLOAD_ROOT = OUT_DIR / "sentiment_lams_multiseed_bundle"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Use the complaint/theme-enriched sentiment splits prepared for the Route-B
# sentiment experiments. The plain `data/processed/*.csv` files do not contain
# the auxiliary supervision columns required by `47_run_lams_backbone_study.py`.
DATA_FILES = [
    ROOT / "results" / "colab_routeb_mbert_bundle_2026-04-20" / "train.csv",
    ROOT / "results" / "colab_routeb_mbert_bundle_2026-04-20" / "val.csv",
    ROOT / "results" / "colab_routeb_mbert_bundle_2026-04-20" / "test.csv",
]
COMMON_FILES = [
    ROOT / "config.py",
    ROOT / "pipelines" / "__init__.py",
    ROOT / "pipelines" / "common.py",
    ROOT / "pipelines" / "47_run_lams_backbone_study.py",
    ROOT / "scripts" / "run_sentiment_lams_multiseed.py",
]
ANNOTATION_FILES = [
    ROOT / "results" / "annotation_packs" / "theme_routing_supervised_annotation_pack.csv",
    ROOT / "results" / "annotation_packs" / "complaint_state_supervised_annotation_pack.csv",
]
MODEL_FILE_ALLOWLIST = {
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "vocab.txt",
    "merges.txt",
    "added_tokens.json",
}


def nb_cell(source: str, cell_type: str = "code") -> dict:
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
    }
    if cell_type == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    return cell


def rebuild_payload_tree() -> None:
    if PAYLOAD_ROOT.exists():
        shutil.rmtree(PAYLOAD_ROOT)
    (PAYLOAD_ROOT / "scripts").mkdir(parents=True, exist_ok=True)
    (PAYLOAD_ROOT / "pipelines").mkdir(parents=True, exist_ok=True)
    (PAYLOAD_ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (PAYLOAD_ROOT / "results" / "annotation_packs").mkdir(parents=True, exist_ok=True)

    for src in COMMON_FILES:
        rel = src.relative_to(ROOT)
        dst = PAYLOAD_ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    for src in DATA_FILES:
        shutil.copy2(src, PAYLOAD_ROOT / "data" / "processed" / src.name)

    for src in ANNOTATION_FILES:
        shutil.copy2(src, PAYLOAD_ROOT / "results" / "annotation_packs" / src.name)

    for model_dir_name in ["mbert_main_v1", "xlmr_main_v2"]:
        src_dir = ROOT / "models" / model_dir_name
        dst_dir = PAYLOAD_ROOT / "models" / model_dir_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        for item in src_dir.iterdir():
            if item.is_file() and item.name in MODEL_FILE_ALLOWLIST:
                shutil.copy2(item, dst_dir / item.name)


def write_payload_readmes() -> None:
    (PAYLOAD_ROOT / "README.md").write_text(
        "\n".join(
            [
                "# Sentiment LAMS Multi-Seed Bundle",
                "",
                "This bundle runs the thesis sentiment model-selection line on Colab GPU.",
                "",
                "Compared models:",
                "- plain review-level mBERT",
                "- LAMS-mBERT",
                "- plain review-level XLM-R",
                "- Route-B XLM-R + LangGate",
                "",
                "Default seeds:",
                "- 42 123 2024 7 2026",
            ]
        ),
        encoding="utf-8",
    )


def zip_dir(src_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(src_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(src_dir.parent))


def write_notebook() -> Path:
    notebook = {
        "cells": [
            nb_cell(
                """
                # Sentiment LAMS Multi-Seed (Drive)

                This notebook runs:
                - plain review-level mBERT
                - LAMS-mBERT
                - plain review-level XLM-R
                - Route-B XLM-R + LangGate

                across 5 seeds for stability verification.
                """,
                cell_type="markdown",
            ),
            nb_cell(
                """
                # Cell 1: visible dependency setup with one forced restart
                import os, sys, subprocess
                from pathlib import Path
                from importlib.metadata import version, PackageNotFoundError

                MARKER = Path('/content/.sentiment_lams_multiseed_deps_ready')
                PINNED = {
                    'numpy': '1.26.4',
                    'pandas': '2.2.2',
                    'scikit-learn': '1.5.1',
                    'transformers': '4.44.2',
                    'accelerate': '0.33.0',
                    'scipy': '1.14.1',
                    'matplotlib': '3.9.2',
                    'sentencepiece': '0.2.0',
                    'safetensors': '0.4.5',
                }
                PIP_PKGS = [
                    'numpy==1.26.4',
                    'pandas==2.2.2',
                    'scikit-learn==1.5.1',
                    'transformers==4.44.2',
                    'accelerate==0.33.0',
                    'scipy==1.14.1',
                    'matplotlib==3.9.2',
                    'sentencepiece==0.2.0',
                    'safetensors==0.4.5',
                    'tqdm',
                    'tabulate',
                ]

                def installed_version(pkg):
                    try:
                        return version(pkg)
                    except PackageNotFoundError:
                        return None

                def imports_ok():
                    try:
                        import numpy as np
                        import pandas as pd
                        import sklearn
                        import transformers
                        import accelerate
                        import scipy
                        import matplotlib
                        import sentencepiece
                        import safetensors
                        print('Import check OK:', {
                            'numpy': np.__version__,
                            'pandas': pd.__version__,
                            'scikit-learn': sklearn.__version__,
                            'transformers': transformers.__version__,
                            'accelerate': accelerate.__version__,
                            'scipy': scipy.__version__,
                            'matplotlib': matplotlib.__version__,
                            'sentencepiece': sentencepiece.__version__,
                            'safetensors': safetensors.__version__,
                        })
                        return True
                    except Exception as e:
                        print('Import check failed:', repr(e))
                        return False

                current = {pkg: installed_version(pkg) for pkg in PINNED}
                print('Current package versions:', current)
                versions_ok = all(current[pkg] == want for pkg, want in PINNED.items())

                if versions_ok and imports_ok():
                    MARKER.write_text('ready', encoding='utf-8')
                    print('Dependencies already fixed. Continue to Cell 2.')
                else:
                    print('Installing pinned dependencies.')
                    cmd = [
                        sys.executable, '-m', 'pip', 'install',
                        '--force-reinstall', '--no-cache-dir', '--progress-bar', 'on',
                        *PIP_PKGS,
                    ]
                    print('Running:', ' '.join(cmd))
                    subprocess.run(cmd, check=True)
                    MARKER.write_text('ready', encoding='utf-8')
                    print('Dependencies installed. Runtime will restart once now.')
                    print('After Colab reconnects, click Runtime -> Run all again.')
                    os.kill(os.getpid(), 9)
                """
            ),
            nb_cell(
                """
                # Cell 2: mount Google Drive and extract the bundle
                from google.colab import drive
                from pathlib import Path
                import zipfile, shutil

                drive.mount('/content/drive')

                BUNDLE_ZIP = Path('/content/drive/MyDrive/sentiment_lams_multiseed_bundle.zip')
                WORK = Path('/content/sentiment_lams_multiseed_bundle')

                if WORK.exists():
                    shutil.rmtree(WORK)

                if not BUNDLE_ZIP.exists():
                    raise FileNotFoundError(
                        f'Cannot find {BUNDLE_ZIP}. Upload sentiment_lams_multiseed_bundle.zip to MyDrive root.'
                    )

                with zipfile.ZipFile(BUNDLE_ZIP, 'r') as zf:
                    zf.extractall('/content')

                print('Extracted to:', WORK)
                """
            ),
            nb_cell(
                """
                # Cell 3: configure the run
                from pathlib import Path
                import datetime

                WORK = Path('/content/sentiment_lams_multiseed_bundle')
                SCRIPT = WORK / 'scripts' / 'run_sentiment_lams_multiseed.py'
                SEEDS = [42, 123, 2024, 7, 2026]
                PHASE_A_MODELS = ['plain_mbert', 'lams_mbert']
                PHASE_B_MODELS = ['plain_xlmr', 'xlmr_langgate']

                DRIVE_ROOT = Path('/content/drive/MyDrive')
                RESUME_LATEST = True

                existing_runs = sorted(
                    DRIVE_ROOT.glob('sentiment_lams_multiseed_results_*'),
                    key=lambda p: p.stat().st_mtime
                )
                if RESUME_LATEST and existing_runs:
                    OUT_DIR = existing_runs[-1]
                    print('Resuming latest existing OUT_DIR =', OUT_DIR)
                else:
                    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                    OUT_DIR = DRIVE_ROOT / f'sentiment_lams_multiseed_results_{stamp}'
                    print('Creating new OUT_DIR =', OUT_DIR)

                def run_phase(models, seeds):
                    import subprocess, sys
                    cmd = [
                        sys.executable, str(SCRIPT),
                        '--device', 'cuda',
                        '--out-dir', str(OUT_DIR),
                        '--models', *models,
                        '--seeds', *[str(x) for x in seeds],
                    ]
                    print('Running command:')
                    print(' '.join(cmd))
                    subprocess.run(cmd, check=True, cwd=str(WORK))

                print('SCRIPT =', SCRIPT)
                print('SEEDS =', SEEDS)
                print('PHASE_A_MODELS =', PHASE_A_MODELS)
                print('PHASE_B_MODELS =', PHASE_B_MODELS)
                print('OUT_DIR =', OUT_DIR)
                """
            ),
            nb_cell(
                """
                # Cell 4A: run Phase A (mBERT family)
                run_phase(PHASE_A_MODELS, SEEDS)
                """
            ),
            nb_cell(
                """
                # Cell 4B: run Phase B (XLM-R family)
                run_phase(PHASE_B_MODELS, SEEDS)
                """
            ),
            nb_cell(
                """
                # Cell 4C: optional retry / partial resume
                # Example:
                # RETRY_MODELS = PHASE_A_MODELS
                # RETRY_SEEDS = [2024, 7]
                # run_phase(RETRY_MODELS, RETRY_SEEDS)
                """
            ),
            nb_cell(
                """
                # Cell 5: inspect outputs
                import pandas as pd

                display(pd.read_csv(OUT_DIR / 'aggregate_summary.csv'))
                display(pd.read_csv(OUT_DIR / 'per_seed_summary.csv'))
                print((OUT_DIR / 'final_report.md').read_text(encoding='utf-8'))
                """
            ),
            nb_cell(
                """
                # Cell 6: zip the result directory and download it
                from pathlib import Path
                import shutil
                from google.colab import files

                result_dir = Path(OUT_DIR)
                zip_path = result_dir.parent / f'{result_dir.name}.zip'

                if zip_path.exists():
                    zip_path.unlink()

                shutil.make_archive(
                    base_name=str(zip_path.with_suffix('')),
                    format='zip',
                    root_dir=str(result_dir.parent),
                    base_dir=result_dir.name,
                )

                print('Created:', zip_path)
                files.download(str(zip_path))
                """
            ),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook_path = OUT_DIR / "sentiment_lams_multiseed_drive_colab.ipynb"
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    return notebook_path


def write_top_level_readmes() -> None:
    (OUT_DIR / "README.md").write_text(
        "\n".join(
            [
                "# Sentiment LAMS Multi-Seed Colab Package",
                "",
                "Files:",
                "- `sentiment_lams_multiseed_bundle.zip`",
                "- `sentiment_lams_multiseed_drive_colab.ipynb`",
                "",
                "Usage:",
                "1. Upload `sentiment_lams_multiseed_bundle.zip` to `MyDrive` root.",
                "2. Open `sentiment_lams_multiseed_drive_colab.ipynb` in Colab (GPU).",
                "3. Run all, allow one runtime restart, then run all again.",
                "4. Training is split into Phase A (mBERT family) and Phase B (XLM-R family).",
                "5. If Colab disconnects, reconnect and rerun the unfinished phase cell. The runner resumes completed seeds.",
                "",
                "Expected outputs:",
                "- `aggregate_summary.csv`",
                "- `per_seed_summary.csv`",
                "- `paired_bootstrap_lams_vs_plain_summary.json`",
                "- `final_report.md`",
            ]
        ),
        encoding="utf-8",
    )


def write_upload_bundle(bundle_zip: Path, notebook_path: Path) -> Path:
    upload_zip = OUT_DIR / "sentiment_lams_multiseed_google_drive_upload_bundle.zip"
    if upload_zip.exists():
        upload_zip.unlink()
    with zipfile.ZipFile(upload_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(bundle_zip, bundle_zip.name)
        zf.write(notebook_path, notebook_path.name)
        for name in ["README.md"]:
            zf.write(OUT_DIR / name, name)
    return upload_zip


def main() -> int:
    rebuild_payload_tree()
    write_payload_readmes()
    bundle_zip = OUT_DIR / "sentiment_lams_multiseed_bundle.zip"
    zip_dir(PAYLOAD_ROOT, bundle_zip)
    notebook_path = write_notebook()
    write_top_level_readmes()
    upload_zip = write_upload_bundle(bundle_zip, notebook_path)
    print("Created:")
    print(" -", bundle_zip)
    print(" -", notebook_path)
    print(" -", upload_zip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
