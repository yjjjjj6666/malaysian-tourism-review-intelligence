"""
Build the journal GPU Colab artifacts for G1 -> G3 -> G2.

Outputs:
    colab_bundles/journal_gpu_master/journal_complaint_gpu_bundle.zip
    colab_bundles/journal_gpu_master/journal_gpu_master_drive_colab.ipynb

Upload those two files plus:
    colab_bundles/sentiment_lams_multiseed/sentiment_lams_multiseed_bundle.zip
to Google Drive MyDrive root.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "colab_bundles" / "journal_gpu_master"
PAYLOAD_ROOT = OUT_DIR / "journal_complaint_gpu_bundle"
DATA_DIR = ROOT / "data" / "complaint_gold_round4"
BASELINE_ROOT = (
    ROOT
    / "results"
    / "complaint_topic_training_round4"
    / "complaint_topic_round4_multiseed_results_20260424_060226"
)
BASELINE_PAYLOAD_NAME = "multiseed_run_xlmr_baseline_reference"

COMPLAINT_SCRIPTS = [
    ROOT / "scripts" / "run_complaint_topic_round4_multiseed.py",
    ROOT / "scripts" / "train_complaint_topic_round4_domain_gated.py",
    ROOT / "scripts" / "paired_bootstrap_ci.py",
]
DATA_FILES = [
    "complaint_gold_neg_only_train.csv",
    "complaint_gold_neg_only_val.csv",
    "complaint_gold_neg_only_test.csv",
    "complaint_gold_natural_audit_neg_only.csv",
    "SUMMARY.md",
    "MERGE_AUDIT.json",
]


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


def copy_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def rebuild_payload_tree() -> None:
    if PAYLOAD_ROOT.exists():
        shutil.rmtree(PAYLOAD_ROOT)
    (PAYLOAD_ROOT / "scripts").mkdir(parents=True, exist_ok=True)
    (PAYLOAD_ROOT / "data" / "complaint_gold_round4").mkdir(parents=True, exist_ok=True)

    for script in COMPLAINT_SCRIPTS:
        copy_file(script, PAYLOAD_ROOT / "scripts" / script.name)

    for name in DATA_FILES:
        copy_file(DATA_DIR / name, PAYLOAD_ROOT / "data" / "complaint_gold_round4" / name)

    # Include the existing XLM-R baseline seed predictions and metrics so G3 can
    # run paired comparisons without re-training XLM-R baseline in Colab.
    src_model = BASELINE_ROOT / "xlmr_baseline"
    dst_model = (
        PAYLOAD_ROOT
        / "results"
        / "complaint_topic_training_round4"
        / BASELINE_PAYLOAD_NAME
        / "xlmr_baseline"
    )
    if not src_model.exists():
        raise FileNotFoundError(f"Missing baseline model directory: {src_model}")
    for seed_dir in sorted(src_model.glob("seed_*")):
        if not seed_dir.is_dir():
            continue
        for name in ["metrics.json", "test_predictions.csv"]:
            copy_file(seed_dir / name, dst_model / seed_dir.name / name)

    for name in ["aggregate_summary.csv", "per_seed_summary.csv", "final_report.md"]:
        src = BASELINE_ROOT / name
        if src.exists():
            copy_file(
                src,
                PAYLOAD_ROOT
                / "results"
                / "complaint_topic_training_round4"
                / BASELINE_PAYLOAD_NAME
                / name,
            )

    (PAYLOAD_ROOT / "README.md").write_text(
        "\n".join(
            [
                "# Journal Complaint GPU Bundle",
                "",
                "This bundle supports the thesis/journal GPU sequence:",
                "- G1: mBERT Round-4 complaint topic, 5 seeds",
                "- G3: Domain-Gated XLM-R Round-4 complaint topic, 5 seeds",
                "- paired bootstrap CI against an included XLM-R baseline reference",
                "",
                "Run it via `journal_gpu_master_drive_colab.ipynb`.",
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
                # Journal GPU Master: G1 -> G3 -> G2

                Upload these three files to Google Drive `MyDrive` root before running:

                - `journal_complaint_gpu_bundle.zip`
                - `sentiment_lams_multiseed_bundle.zip`
                - this notebook: `journal_gpu_master_drive_colab.ipynb`

                Runtime: Colab T4 GPU. Run all cells. If Colab restarts after dependency install,
                run all cells again.
                """,
                cell_type="markdown",
            ),
            nb_cell(
                """
                # Cell 1: install pinned dependencies and restart once if needed
                import os
                import subprocess
                import sys
                from pathlib import Path
                from importlib.metadata import PackageNotFoundError, version

                MARKER = Path('/content/.journal_gpu_deps_ready')
                PINNED = {
                    'numpy': '1.26.4',
                    'pandas': '2.2.2',
                    'scikit-learn': '1.5.1',
                    'transformers': '4.44.2',
                    'huggingface-hub': '0.34.4',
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
                    'huggingface-hub==0.34.4',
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
                        import accelerate
                        import matplotlib
                        import numpy as np
                        import pandas as pd
                        import safetensors
                        import scipy
                        import sentencepiece
                        import sklearn
                        import transformers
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
                    except Exception as exc:
                        print('Import check failed:', repr(exc))
                        return False

                current = {pkg: installed_version(pkg) for pkg in PINNED}
                print('Current package versions:', current)
                versions_ok = all(current[pkg] == want for pkg, want in PINNED.items())

                if versions_ok and imports_ok():
                    MARKER.write_text('ready', encoding='utf-8')
                    print('Dependencies ready. Continue.')
                else:
                    cmd = [
                        sys.executable,
                        '-m',
                        'pip',
                        'install',
                        '--force-reinstall',
                        '--no-cache-dir',
                        '--progress-bar',
                        'on',
                        *PIP_PKGS,
                    ]
                    print('Installing pinned dependencies:')
                    print(' '.join(cmd))
                    subprocess.run(cmd, check=True)
                    MARKER.write_text('ready', encoding='utf-8')
                    print('Dependencies installed. Runtime will restart once now.')
                    print('After Colab reconnects, run all cells again.')
                    os.kill(os.getpid(), 9)
                """
            ),
            nb_cell(
                """
                # Cell 2: mount Drive, extract complaint bundle, and create result root
                from google.colab import drive
                from pathlib import Path
                import shutil
                import zipfile

                drive.mount('/content/drive')

                DRIVE_ROOT = Path('/content/drive/MyDrive')
                RESULT_ROOT = DRIVE_ROOT / 'journal_gpu_results'
                RESULT_ROOT.mkdir(parents=True, exist_ok=True)

                COMPLAINT_ZIP = DRIVE_ROOT / 'journal_complaint_gpu_bundle.zip'
                COMPLAINT_WORK = Path('/content/journal_complaint_gpu_bundle')

                if not COMPLAINT_ZIP.exists():
                    raise FileNotFoundError(f'Missing {COMPLAINT_ZIP}. Upload it to MyDrive root.')
                if COMPLAINT_WORK.exists():
                    shutil.rmtree(COMPLAINT_WORK)
                with zipfile.ZipFile(COMPLAINT_ZIP, 'r') as zf:
                    zf.extractall('/content')

                print('Complaint bundle extracted:', COMPLAINT_WORK)
                print('Results will be saved under:', RESULT_ROOT)
                """
            ),
            nb_cell(
                """
                # Cell 3: shared configuration
                from pathlib import Path
                import subprocess
                import sys

                SEEDS_COMPLAINT = [13, 42, 77, 123, 3407]
                SEEDS_SENTIMENT = [42, 123, 2024, 7, 2026]

                G1_OUT = RESULT_ROOT / 'G1_mbert_complaint_round4_5seed'
                G3_OUT = RESULT_ROOT / 'G3_domain_gated_xlmr_round4_5seed'
                G2_OUT = RESULT_ROOT / 'G2_sentiment_lams_multiseed'

                COMPLAINT_SCRIPT = COMPLAINT_WORK / 'scripts' / 'run_complaint_topic_round4_multiseed.py'
                GATED_SCRIPT = COMPLAINT_WORK / 'scripts' / 'train_complaint_topic_round4_domain_gated.py'
                BOOTSTRAP_SCRIPT = COMPLAINT_WORK / 'scripts' / 'paired_bootstrap_ci.py'
                BASELINE_XLMR_DIR = (
                    COMPLAINT_WORK
                    / 'results'
                    / 'complaint_topic_training_round4'
                    / 'multiseed_run_xlmr_baseline_reference'
                    / 'xlmr_baseline'
                )

                def run_cmd(cmd, cwd):
                    print('Running:')
                    print(' '.join(str(x) for x in cmd))
                    from collections import deque
                    tail = deque(maxlen=120)
                    proc = subprocess.Popen(
                        [str(x) for x in cmd],
                        cwd=str(cwd),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        print(line, end='')
                        tail.append(line)
                    rc = proc.wait()
                    if rc != 0:
                        print('\\nCommand failed. Last log lines:')
                        print(''.join(tail))
                        raise RuntimeError(f'Command failed with exit code {rc}')

                print('G1_OUT =', G1_OUT)
                print('G3_OUT =', G3_OUT)
                print('G2_OUT =', G2_OUT)
                print('BASELINE_XLMR_DIR =', BASELINE_XLMR_DIR)
                """
            ),
            nb_cell(
                """
                # Cell 4: G1 - mBERT Round-4 complaint topic, 5 seeds
                cmd = [
                    sys.executable,
                    COMPLAINT_SCRIPT,
                    '--models',
                    'mbert_baseline',
                    '--seeds',
                    *[str(x) for x in SEEDS_COMPLAINT],
                    '--device',
                    'cuda',
                    '--out-dir',
                    G1_OUT,
                    '--resume',
                ]
                run_cmd(cmd, COMPLAINT_WORK)
                """
            ),
            nb_cell(
                """
                # Cell 5: G3 - Domain-Gated XLM-R Round-4 complaint topic, 5 seeds
                cmd = [
                    sys.executable,
                    GATED_SCRIPT,
                    '--seeds',
                    *[str(x) for x in SEEDS_COMPLAINT],
                    '--device',
                    'cuda',
                    '--out-dir',
                    G3_OUT,
                    '--resume',
                ]
                run_cmd(cmd, COMPLAINT_WORK)
                """
            ),
            nb_cell(
                """
                # Cell 6: paired bootstrap CI - Domain-Gated XLM-R vs existing XLM-R baseline
                BOOTSTRAP_OUT = RESULT_ROOT / 'G3_domain_gated_vs_xlmr_paired_bootstrap.json'
                cmd = [
                    sys.executable,
                    BOOTSTRAP_SCRIPT,
                    '--model-a',
                    BASELINE_XLMR_DIR,
                    '--model-b',
                    G3_OUT / 'xlmr_domain_gated',
                    '--out',
                    BOOTSTRAP_OUT,
                    '--n-resamples',
                    '1000',
                ]
                run_cmd(cmd, COMPLAINT_WORK)
                print('Bootstrap output:', BOOTSTRAP_OUT)
                """
            ),
            nb_cell(
                """
                # Cell 7: extract sentiment bundle for G2
                SENTIMENT_ZIP = DRIVE_ROOT / 'sentiment_lams_multiseed_bundle.zip'
                SENTIMENT_WORK = Path('/content/sentiment_lams_multiseed_bundle')
                if not SENTIMENT_ZIP.exists():
                    raise FileNotFoundError(f'Missing {SENTIMENT_ZIP}. Upload it to MyDrive root.')
                if SENTIMENT_WORK.exists():
                    shutil.rmtree(SENTIMENT_WORK)
                with zipfile.ZipFile(SENTIMENT_ZIP, 'r') as zf:
                    zf.extractall('/content')

                SENTIMENT_SCRIPT = SENTIMENT_WORK / 'scripts' / 'run_sentiment_lams_multiseed.py'
                print('Sentiment bundle extracted:', SENTIMENT_WORK)
                print('SENTIMENT_SCRIPT =', SENTIMENT_SCRIPT)
                """
            ),
            nb_cell(
                """
                # Cell 8: G2 Phase A - plain mBERT + LAMS-mBERT
                cmd = [
                    sys.executable,
                    SENTIMENT_SCRIPT,
                    '--device',
                    'cuda',
                    '--out-dir',
                    G2_OUT,
                    '--models',
                    'plain_mbert',
                    'lams_mbert',
                    '--seeds',
                    *[str(x) for x in SEEDS_SENTIMENT],
                ]
                run_cmd(cmd, SENTIMENT_WORK)
                """
            ),
            nb_cell(
                """
                # Cell 9: G2 Phase B - plain XLM-R + XLM-R LangGate
                cmd = [
                    sys.executable,
                    SENTIMENT_SCRIPT,
                    '--device',
                    'cuda',
                    '--out-dir',
                    G2_OUT,
                    '--models',
                    'plain_xlmr',
                    'xlmr_langgate',
                    '--seeds',
                    *[str(x) for x in SEEDS_SENTIMENT],
                    '--batch-size',
                    '8',
                    '--grad-accum-steps',
                    '4',
                ]
                run_cmd(cmd, SENTIMENT_WORK)
                """
            ),
            nb_cell(
                """
                # Cell 10: G2 final aggregation/resume across all four sentiment models
                # This call should skip completed raw runs and rebuild aggregate_summary.csv for all 4 models.
                cmd = [
                    sys.executable,
                    SENTIMENT_SCRIPT,
                    '--device',
                    'cuda',
                    '--out-dir',
                    G2_OUT,
                    '--models',
                    'plain_mbert',
                    'lams_mbert',
                    'plain_xlmr',
                    'xlmr_langgate',
                    '--seeds',
                    *[str(x) for x in SEEDS_SENTIMENT],
                    '--batch-size',
                    '8',
                    '--grad-accum-steps',
                    '4',
                ]
                run_cmd(cmd, SENTIMENT_WORK)
                """
            ),
            nb_cell(
                """
                # Cell 11: display key summaries
                import json
                import pandas as pd

                def show_csv(path):
                    path = Path(path)
                    if path.exists():
                        print('\\n===', path, '===')
                        display(pd.read_csv(path))
                    else:
                        print('Missing:', path)

                def show_text(path, max_chars=6000):
                    path = Path(path)
                    if path.exists():
                        print('\\n===', path, '===')
                        print(path.read_text(encoding='utf-8')[:max_chars])
                    else:
                        print('Missing:', path)

                show_csv(G1_OUT / 'aggregate_summary.csv')
                show_csv(G3_OUT / 'aggregate_summary.csv')
                show_csv(G2_OUT / 'aggregate_summary.csv')
                show_text(G3_OUT / 'final_report.md')
                show_text(G2_OUT / 'final_report.md')

                if BOOTSTRAP_OUT.exists():
                    print('\\n=== Bootstrap overall ===')
                    boot = json.loads(BOOTSTRAP_OUT.read_text(encoding='utf-8'))
                    print(json.dumps(boot.get('overall', {}), ensure_ascii=False, indent=2))
                """
            ),
            nb_cell(
                """
                # Cell 12: create full and reports-only zip archives in Drive
                from pathlib import Path
                import shutil
                import zipfile

                FULL_ZIP = DRIVE_ROOT / 'journal_gpu_results_FULL.zip'
                REPORTS_ZIP = DRIVE_ROOT / 'journal_gpu_results_REPORTS.zip'

                for path in [FULL_ZIP, REPORTS_ZIP]:
                    if path.exists():
                        path.unlink()

                shutil.make_archive(
                    base_name=str(FULL_ZIP.with_suffix('')),
                    format='zip',
                    root_dir=str(RESULT_ROOT.parent),
                    base_dir=RESULT_ROOT.name,
                )

                report_suffixes = {'.csv', '.json', '.md', '.txt', '.png', '.jpg', '.jpeg', '.svg'}
                with zipfile.ZipFile(REPORTS_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
                    for path in sorted(RESULT_ROOT.rglob('*')):
                        if path.is_file() and path.suffix.lower() in report_suffixes:
                            zf.write(path, path.relative_to(RESULT_ROOT.parent))

                print('Created full archive:', FULL_ZIP)
                print('Created reports archive:', REPORTS_ZIP)
                print('If browser download is needed, download journal_gpu_results_REPORTS.zip from Google Drive.')
                """
            ),
        ],
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = OUT_DIR / "journal_gpu_master_drive_colab.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_readme() -> None:
    (OUT_DIR / "README_CN.md").write_text(
        "\n".join(
            [
                "# Journal GPU Master Colab Upload",
                "",
                "Upload exactly these files to Google Drive MyDrive root:",
                "",
                "1. `journal_complaint_gpu_bundle.zip`",
                "2. `sentiment_lams_multiseed_bundle.zip`",
                "3. `journal_gpu_master_drive_colab.ipynb`",
                "",
                "Open `journal_gpu_master_drive_colab.ipynb` in Colab, select T4 GPU, then Run all.",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rebuild_payload_tree()
    zip_path = OUT_DIR / "journal_complaint_gpu_bundle.zip"
    zip_dir(PAYLOAD_ROOT, zip_path)
    notebook_path = write_notebook()
    write_readme()
    print("Created:", zip_path)
    print("Created:", notebook_path)
    print("Use existing sentiment bundle:")
    print(ROOT / "colab_bundles" / "sentiment_lams_multiseed" / "sentiment_lams_multiseed_bundle.zip")


if __name__ == "__main__":
    main()
