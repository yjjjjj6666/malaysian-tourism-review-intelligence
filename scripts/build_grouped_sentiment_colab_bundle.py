from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import nbformat


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "colab_bundles" / "grouped_sentiment_v1_colab_bundle"
ZIP_PATH = ROOT / "colab_bundles" / "grouped_sentiment_v1_colab_bundle.zip"
NOTEBOOK_PATH = ROOT / "colab_bundles" / "grouped_sentiment_v1_colab.ipynb"
DATA_DIR = ROOT / "data" / "sentiment_grouped_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_bundle_files() -> None:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    (BUNDLE_DIR / "data" / "sentiment_grouped_v1").mkdir(parents=True)
    (BUNDLE_DIR / "scripts").mkdir(parents=True)
    (BUNDLE_DIR / "pipelines").mkdir(parents=True)

    for name in (
        "train.csv",
        "val.csv",
        "test.csv",
        "master_deduplicated.csv",
        "label_conflict_rows.csv",
        "manifest.json",
        "AUDIT_REPORT.md",
    ):
        shutil.copy2(DATA_DIR / name, BUNDLE_DIR / "data" / "sentiment_grouped_v1" / name)
    shutil.copy2(
        ROOT / "scripts" / "train_grouped_sentiment_benchmark.py",
        BUNDLE_DIR / "scripts" / "train_grouped_sentiment_benchmark.py",
    )
    shutil.copy2(
        ROOT / "pipelines" / "transformer_training.py",
        BUNDLE_DIR / "pipelines" / "transformer_training.py",
    )
    shutil.copy2(ROOT / "pipelines" / "__init__.py", BUNDLE_DIR / "pipelines" / "__init__.py")
    shutil.copy2(
        ROOT / "software_testing" / "GROUPED_SENTIMENT_SPLIT_TEST_REPORT.md",
        BUNDLE_DIR / "GROUPED_SENTIMENT_SPLIT_TEST_REPORT.md",
    )
    shutil.copy2(
        ROOT / "software_testing" / "grouped_sentiment_split_test_results.json",
        BUNDLE_DIR / "grouped_sentiment_split_test_results.json",
    )

    requirements = "\n".join(
        [
            "pandas",
            "numpy",
            "scikit-learn",
            "joblib",
            "torch",
            "transformers",
            "accelerate",
            "sentencepiece",
            "pyarrow",
        ]
    )
    (BUNDLE_DIR / "requirements_colab.txt").write_text(requirements + "\n", encoding="utf-8")
    readme = """# Grouped Sentiment Benchmark Colab Bundle

This bundle retrains the sentiment benchmark after exact standardized-text grouping and deduplication.

## Data protocol

- Normalization: Unicode NFKC, Unicode casefold, whitespace collapse, and trim.
- One representative row is kept for each nonempty standardized text.
- Every standardized-text group with conflicting sentiment labels is excluded.
- The new split is stratified by sentiment label and language.
- Train, validation, and test normalized-text overlap is zero.
- Split rows: 10,517 / 2,254 / 2,254.

## Models

- TF-IDF with LinearSVC.
- TF-IDF with MultinomialNB as a secondary classical reference.
- mBERT with five random seeds.
- XLM-R with five random seeds.

The two transformers use identical settings and class-weighted cross-entropy. The run keeps final weights for seed 42 and keeps metrics and predictions for every seed.

## Reporting rule

The historical mBERT macro-F1 of 0.7668 belongs to the old row-level split. Do not compare or combine it directly with the grouped benchmark results. The complaint-topic results are unaffected by this sentiment-only correction.
"""
    (BUNDLE_DIR / "README.md").write_text(readme, encoding="utf-8")


def build_notebook() -> None:
    nb = nbformat.v4.new_notebook()
    nb["metadata"] = {
        "accelerator": "GPU",
        "colab": {"name": NOTEBOOK_PATH.name, "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    }
    nb["cells"] = [
        nbformat.v4.new_markdown_cell(
            "# Leakage-safe grouped sentiment benchmark\n\n"
            "Retrain TF-IDF, mBERT, and XLM-R on the deduplicated 70/15/15 split. "
            "Use an A100 GPU when available. Run every cell in order."
        ),
        nbformat.v4.new_code_cell(
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "from pathlib import Path\n"
            "DRIVE_ROOT = Path('/content/drive/MyDrive')"
        ),
        nbformat.v4.new_code_cell(
            "import shutil\n"
            "candidates = list(DRIVE_ROOT.rglob('grouped_sentiment_v1_colab_bundle.zip'))\n"
            "if not candidates:\n"
            "    raise FileNotFoundError('Upload grouped_sentiment_v1_colab_bundle.zip anywhere under MyDrive.')\n"
            "ZIP_PATH = candidates[0]\n"
            "WORK_DIR = Path('/content/grouped_sentiment_v1_colab_bundle')\n"
            "if WORK_DIR.exists():\n"
            "    shutil.rmtree(WORK_DIR)\n"
            "shutil.unpack_archive(str(ZIP_PATH), str(WORK_DIR))\n"
            "print('Bundle:', ZIP_PATH)\n"
            "print('Work directory:', WORK_DIR)"
        ),
        nbformat.v4.new_code_cell(
            "import subprocess, sys\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(WORK_DIR / 'requirements_colab.txt')], check=True)\n"
            "print('Dependencies installed.')"
        ),
        nbformat.v4.new_code_cell(
            "import torch\n"
            "if not torch.cuda.is_available():\n"
            "    raise RuntimeError('GPU is not enabled. Select an A100 or another GPU runtime.')\n"
            "print('GPU:', torch.cuda.get_device_name(0))\n"
            "print('CUDA:', torch.version.cuda)"
        ),
        nbformat.v4.new_code_cell(
            "import json, pandas as pd\n"
            "DATA_DIR = WORK_DIR / 'data' / 'sentiment_grouped_v1'\n"
            "manifest = json.loads((DATA_DIR / 'manifest.json').read_text(encoding='utf-8'))\n"
            "print(json.dumps({\n"
            "    'rows': manifest['distributions'],\n"
            "    'old_overlap': manifest['old_split_normalized_text_overlap'],\n"
            "    'new_overlap': manifest['new_split_normalized_text_overlap'],\n"
            "}, indent=2))\n"
            "assert not any(manifest['new_split_normalized_text_overlap'].values())"
        ),
        nbformat.v4.new_code_cell(
            "RESULT_ROOT = ZIP_PATH.parent / 'grouped_sentiment_v1_outputs'\n"
            "RESULT_ROOT.mkdir(parents=True, exist_ok=True)\n"
            "cmd = [\n"
            "    sys.executable, str(WORK_DIR / 'scripts' / 'train_grouped_sentiment_benchmark.py'),\n"
            "    '--data-dir', str(DATA_DIR),\n"
            "    '--output-dir', str(RESULT_ROOT),\n"
            "    '--models', 'tfidf_svm', 'tfidf_nb', 'mbert', 'xlmr',\n"
            "    '--seeds', '13', '42', '77', '123', '3407',\n"
            "    '--epochs', '6', '--patience', '2',\n"
            "    '--learning-rate', '2e-5', '--max-length', '256',\n"
            "    '--train-batch-size', '16', '--eval-batch-size', '32',\n"
            "    '--gradient-accumulation', '2',\n"
            "    '--bootstrap-resamples', '2000',\n"
            "    '--keep-model-seeds', '42',\n"
            "]\n"
            "print('Running:', ' '.join(cmd))\n"
            "subprocess.run(cmd, cwd=str(WORK_DIR), check=True)"
        ),
        nbformat.v4.new_code_cell(
            "summary = pd.read_csv(RESULT_ROOT / 'aggregate_summary.csv')\n"
            "display(summary)\n"
            "display(pd.read_csv(RESULT_ROOT / 'per_run_summary.csv'))\n"
            "bootstrap_path = RESULT_ROOT / 'paired_bootstrap_mbert_minus_xlmr.json'\n"
            "if bootstrap_path.exists():\n"
            "    print(bootstrap_path.read_text(encoding='utf-8'))"
        ),
        nbformat.v4.new_code_cell(
            "import zipfile\n"
            "reports_zip = ZIP_PATH.parent / 'grouped_sentiment_v1_reports_only.zip'\n"
            "with zipfile.ZipFile(reports_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:\n"
            "    for path in RESULT_ROOT.rglob('*'):\n"
            "        if path.is_file() and path.suffix.lower() in {'.csv', '.json', '.md'}:\n"
            "            archive.write(path, path.relative_to(RESULT_ROOT))\n"
            "for model in ('mbert', 'xlmr'):\n"
            "    model_dir = RESULT_ROOT / model / 'seed_42'\n"
            "    if model_dir.exists():\n"
            "        archive_base = ZIP_PATH.parent / f'grouped_sentiment_v1_{model}_seed42_model'\n"
            "        shutil.make_archive(str(archive_base), 'zip', model_dir)\n"
            "print('Reports:', reports_zip)\n"
            "print('Output directory:', RESULT_ROOT)"
        ),
        nbformat.v4.new_markdown_cell(
            "## Files to return\n\n"
            "After the run, download these three files from the folder containing the uploaded bundle:\n\n"
            "- `grouped_sentiment_v1_reports_only.zip`\n"
            "- `grouped_sentiment_v1_mbert_seed42_model.zip`\n"
            "- `grouped_sentiment_v1_xlmr_seed42_model.zip`"
        ),
    ]
    nbformat.write(nb, NOTEBOOK_PATH)


def build_zip_and_manifest() -> None:
    files = [path for path in BUNDLE_DIR.rglob("*") if path.is_file()]
    manifest = {
        "bundle": ZIP_PATH.name,
        "files": [
            {
                "path": str(path.relative_to(BUNDLE_DIR)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in sorted(files)
        ],
    }
    (BUNDLE_DIR / "bundle_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in BUNDLE_DIR.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(BUNDLE_DIR))


def main() -> int:
    copy_bundle_files()
    build_notebook()
    build_zip_and_manifest()
    print(f"Bundle: {ZIP_PATH}")
    print(f"Notebook: {NOTEBOOK_PATH}")
    print(f"Bundle size MB: {ZIP_PATH.stat().st_size / 1024 / 1024:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
