"""
Build a Google-Drive-friendly Colab bundle for Round-4 multi-seed complaint-topic runs.

Outputs under:
    colab_bundles/complaint_topic_round4_multiseed/

Main artifacts:
    - complaint_topic_round4_multiseed_bundle.zip
      Contains the runnable script plus Round-4 split files.
    - complaint_topic_round4_multiseed_drive_colab.ipynb
      Colab notebook that mounts Drive, extracts the bundle, and runs multi-seed training.
    - complaint_topic_round4_multiseed_google_drive_upload_bundle.zip
      Convenience package that groups the notebook, bundle zip, and readmes together.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "complaint_gold_round4"
SCRIPT_PATH = ROOT / "scripts" / "run_complaint_topic_round4_multiseed.py"
OUT_DIR = ROOT / "colab_bundles" / "complaint_topic_round4_multiseed"
PAYLOAD_ROOT = OUT_DIR / "complaint_topic_round4_multiseed_bundle"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
    (PAYLOAD_ROOT / "data" / "complaint_gold_round4").mkdir(parents=True, exist_ok=True)

    shutil.copy2(SCRIPT_PATH, PAYLOAD_ROOT / "scripts" / SCRIPT_PATH.name)

    for name in [
        "complaint_gold_neg_only_train.csv",
        "complaint_gold_neg_only_val.csv",
        "complaint_gold_neg_only_test.csv",
        "complaint_gold_natural_audit_neg_only.csv",
        "SUMMARY.md",
        "MERGE_AUDIT.json",
    ]:
        shutil.copy2(DATA_DIR / name, PAYLOAD_ROOT / "data" / "complaint_gold_round4" / name)


def write_payload_readmes() -> None:
    readme = f"""# Round-4 Multi-Seed Bundle

This bundle contains everything needed to run the Round-4 multi-seed comparison
between `xlmr_baseline` and `xlmr_focal`.

Structure:

- `scripts/run_complaint_topic_round4_multiseed.py`
- `data/complaint_gold_round4/complaint_gold_neg_only_train.csv`
- `data/complaint_gold_round4/complaint_gold_neg_only_val.csv`
- `data/complaint_gold_round4/complaint_gold_neg_only_test.csv`
- `data/complaint_gold_round4/complaint_gold_natural_audit_neg_only.csv`
- `data/complaint_gold_round4/SUMMARY.md`

Default experimental behavior:

- models: `xlmr_baseline`, `xlmr_focal`
- seeds: `13 42 77 123 3407`
- output: timestamped run directory under the path you pass with `--out-dir`

The provided Colab notebook will extract this bundle and run the script on GPU.
"""
    readme_cn = """# Round-4 Multi-Seed 运行包

这个包用于在 Colab GPU 上做 Round-4 的多随机种子实验，核心目标是验证：

- `xlmr_baseline`
- `xlmr_focal`

谁在多次随机种子下更稳定。

里面已经包含：

- 运行脚本 `run_complaint_topic_round4_multiseed.py`
- Round-4 的 train / val / test / natural audit 数据
- 数据说明文件

默认设置：

- 模型：`xlmr_baseline`、`xlmr_focal`
- seeds：`13 42 77 123 3407`

建议：

- 不要再改数据和切分
- 直接用这个包做稳定性验证
- 跑完后把结果目录带回来继续做论文分析
"""
    (PAYLOAD_ROOT / "README.md").write_text(readme, encoding="utf-8")
    (PAYLOAD_ROOT / "README_CN.md").write_text(readme_cn, encoding="utf-8")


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
                # Complaint Topic Round-4 Multi-Seed (Drive)

                This notebook runs the Round-4 multi-seed comparison on Colab GPU.

                Default models:
                - `xlmr_baseline`
                - `xlmr_focal`

                Default seeds:
                - `13, 42, 77, 123, 3407`
                """,
                cell_type="markdown",
            ),
            nb_cell(
                """
                # Cell 1: visible dependency setup with one forced restart
                import os, sys, subprocess
                from pathlib import Path
                from importlib.metadata import version, PackageNotFoundError

                MARKER = Path('/content/.complaint_topic_multiseed_deps_ready')
                PINNED = {
                    'numpy': '1.26.4',
                    'pandas': '2.2.2',
                    'scikit-learn': '1.5.1',
                    'transformers': '4.44.2',
                    'accelerate': '0.33.0',
                }
                PIP_PKGS = [
                    'numpy==1.26.4',
                    'pandas==2.2.2',
                    'scikit-learn==1.5.1',
                    'transformers==4.44.2',
                    'accelerate==0.33.0',
                    'tqdm',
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
                        print('Import check OK:', {
                            'numpy': np.__version__,
                            'pandas': pd.__version__,
                            'scikit-learn': sklearn.__version__,
                            'transformers': transformers.__version__,
                            'accelerate': accelerate.__version__,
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
                    print('Installing pinned dependencies. Colab will show pip progress below.')
                    cmd = [
                        sys.executable, '-m', 'pip', 'install',
                        '--force-reinstall', '--no-cache-dir', '--progress-bar', 'on',
                        *PIP_PKGS,
                    ]
                    print('Running:', ' '.join(cmd))
                    subprocess.run(cmd, check=True)
                    MARKER.write_text('ready', encoding='utf-8')
                    print('Dependencies installed. Runtime will restart once now.')
                    print('After Colab reconnects, click Runtime -> Run all again. Cell 1 should then skip installation.')
                    os.kill(os.getpid(), 9)
                """
            ),
            nb_cell(
                """
                # Cell 2: mount Google Drive and extract the multiseed bundle
                from google.colab import drive
                from pathlib import Path
                import zipfile, shutil

                drive.mount('/content/drive')

                # Put complaint_topic_round4_multiseed_bundle.zip in MyDrive root.
                BUNDLE_ZIP = Path('/content/drive/MyDrive/complaint_topic_round4_multiseed_bundle.zip')
                WORK = Path('/content/complaint_topic_round4_multiseed_bundle')

                if WORK.exists():
                    shutil.rmtree(WORK)

                if not BUNDLE_ZIP.exists():
                    raise FileNotFoundError(
                        f'Cannot find {BUNDLE_ZIP}. Upload complaint_topic_round4_multiseed_bundle.zip to MyDrive root '
                        'or edit BUNDLE_ZIP in this cell.'
                    )

                print('Using bundle zip:', BUNDLE_ZIP)
                with zipfile.ZipFile(BUNDLE_ZIP, 'r') as zf:
                    zf.extractall('/content')

                print('Extracted to:', WORK)
                print('Files:')
                for p in sorted(WORK.rglob('*')):
                    if p.is_file():
                        print(' ', p.relative_to(WORK))
                """
            ),
            nb_cell(
                """
                # Cell 3: configure the run
                from pathlib import Path
                import datetime

                WORK = Path('/content/complaint_topic_round4_multiseed_bundle')
                SCRIPT = WORK / 'scripts' / 'run_complaint_topic_round4_multiseed.py'

                MODELS = ['xlmr_baseline', 'xlmr_focal']
                SEEDS = [13, 42, 77, 123, 3407]

                stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                OUT_DIR = Path('/content/drive/MyDrive') / f'complaint_topic_round4_multiseed_results_{stamp}'

                print('SCRIPT =', SCRIPT)
                print('MODELS =', MODELS)
                print('SEEDS =', SEEDS)
                print('OUT_DIR =', OUT_DIR)
                """
            ),
            nb_cell(
                """
                # Cell 4: run multi-seed training
                import subprocess, sys

                cmd = [
                    sys.executable, str(SCRIPT),
                    '--device', 'cuda',
                    '--out-dir', str(OUT_DIR),
                    '--models', *MODELS,
                    '--seeds', *[str(x) for x in SEEDS],
                ]
                print('Running command:')
                print(' '.join(cmd))
                subprocess.run(cmd, check=True)
                """
            ),
            nb_cell(
                """
                # Cell 5: inspect outputs
                import pandas as pd
                from pathlib import Path

                agg_csv = OUT_DIR / 'aggregate_summary.csv'
                per_seed_csv = OUT_DIR / 'per_seed_summary.csv'
                final_report = OUT_DIR / 'final_report.md'

                print('aggregate_summary.csv')
                display(pd.read_csv(agg_csv))

                print('\\nper_seed_summary.csv')
                display(pd.read_csv(per_seed_csv))

                print('\\nfinal_report.md')
                print(final_report.read_text(encoding='utf-8'))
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
    notebook_path = OUT_DIR / "complaint_topic_round4_multiseed_drive_colab.ipynb"
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    return notebook_path


def write_top_level_readmes() -> None:
    readme = """# Complaint Topic Round-4 Multi-Seed Colab Package

This folder contains:

- `complaint_topic_round4_multiseed_bundle.zip`
  Upload this zip to Google Drive (`MyDrive` root).
- `complaint_topic_round4_multiseed_drive_colab.ipynb`
  Upload this notebook to Colab and run it with GPU.

The notebook will:

1. Mount Google Drive
2. Extract the multiseed bundle
3. Install pinned dependencies and restart once automatically on the first run
4. Run `xlmr_baseline` and `xlmr_focal` across 5 seeds
5. Save results back to Google Drive
"""
    readme_cn = """# Complaint Topic Round-4 Multi-Seed Colab 包

你要用到的文件有两个：

1. `complaint_topic_round4_multiseed_bundle.zip`
   把它上传到 Google Drive 的 `MyDrive` 根目录
2. `complaint_topic_round4_multiseed_drive_colab.ipynb`
   把它上传到 Colab，然后用 GPU 运行

运行流程：

1. 在 Colab 里选 GPU
2. Run all
3. 第一次会安装依赖并自动重启一次
4. 重连后再次 Run all
5. Notebook 会自动挂载 Drive、解压 bundle、跑 5 个 seed
6. 结果会保存回你的 Google Drive

这一步的目标不是再刷单次最好分数，而是验证：

- `xlmr_baseline`
- `xlmr_focal`

谁在多随机种子下更稳定。
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    (OUT_DIR / "README_CN.md").write_text(readme_cn, encoding="utf-8")


def build_final_upload_zip(notebook_path: Path, payload_zip: Path) -> Path:
    final_zip = OUT_DIR / "complaint_topic_round4_multiseed_google_drive_upload_bundle.zip"
    if final_zip.exists():
        final_zip.unlink()
    with zipfile.ZipFile(final_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in [
            notebook_path,
            payload_zip,
            OUT_DIR / "README.md",
            OUT_DIR / "README_CN.md",
        ]:
            zf.write(path, path.name)
    return final_zip


def main() -> None:
    rebuild_payload_tree()
    write_payload_readmes()
    payload_zip = OUT_DIR / "complaint_topic_round4_multiseed_bundle.zip"
    zip_dir(PAYLOAD_ROOT, payload_zip)
    notebook_path = write_notebook()
    write_top_level_readmes()
    final_zip = build_final_upload_zip(notebook_path, payload_zip)

    print("Built:")
    print(" ", payload_zip)
    print(" ", notebook_path)
    print(" ", final_zip)


if __name__ == "__main__":
    main()
