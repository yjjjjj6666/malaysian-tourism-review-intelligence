"""
Build a single-file Colab notebook for Round-4 complaint-topic neural training.

Unlike complaint_topic_round4_neural_selfcontained.ipynb, this notebook embeds
the small data zip as base64, so the user only uploads one .ipynb file to Colab.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

from build_complaint_topic_colab_bundle import (
    CONFIG,
    DATA_UTILS,
    DOWNLOAD,
    MODEL_CODE,
    RUN,
    OUT_DIR,
    nb_cell,
    write_data_zip,
)


INSTALL = r"""
# Cell 1: fix Colab numpy/pandas ABI conflict, then restart once.
import os, sys, subprocess, importlib
from pathlib import Path

MARKER = Path('/content/.complaint_topic_deps_ready')

def deps_ok():
    try:
        import numpy as np
        import pandas as pd
        return np.__version__ == '1.26.4' and pd.__version__ == '2.2.2'
    except Exception as e:
        print('Dependency check failed:', repr(e))
        return False

if MARKER.exists() and deps_ok():
    print('Dependencies already fixed. Continue to next cells.')
else:
    pkgs = [
        'numpy==1.26.4',
        'pandas==2.2.2',
        'scikit-learn==1.5.1',
        'transformers==4.44.2',
        'accelerate==0.33.0',
        'tqdm',
    ]
    subprocess.check_call([
        sys.executable, '-m', 'pip', 'install',
        '--force-reinstall', '--no-cache-dir', '-q',
        *pkgs
    ])
    MARKER.write_text('ready', encoding='utf-8')
    print('Dependencies installed. Runtime will restart now.')
    print('After Colab reconnects, click Runtime -> Run all again. Cell 1 will skip install.')
    os.kill(os.getpid(), 9)
"""


def make_extract_cell(encoded_zip: str) -> str:
    return f"""
# Cell 2: extract embedded Round-4 data. No extra upload needed.
from pathlib import Path
import base64, zipfile, shutil

WORK = Path('/content/complaint_topic_round4')
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, exist_ok=True)

zip_bytes = base64.b64decode({encoded_zip!r})
zip_path = Path('/content/complaint_topic_round4_data.zip')
zip_path.write_bytes(zip_bytes)

with zipfile.ZipFile(zip_path, 'r') as zf:
    zf.extractall(WORK)

print('Embedded data extracted:')
for p in sorted(WORK.rglob('*')):
    print(' ', p.relative_to(WORK))
"""


def main() -> None:
    data_zip = write_data_zip()
    encoded = base64.b64encode(data_zip.read_bytes()).decode("ascii")

    cells = [
        nb_cell(
            "# Complaint Topic Round 4 One-File Colab Notebook\n\n"
            "This notebook embeds the data and runs mBERT, XLM-R, and XLM-R+focal-loss. "
            "The first run may restart the runtime to fix Colab numpy/pandas ABI conflicts. "
            "After reconnecting, click **Runtime -> Run all** once more.",
            "markdown",
        ),
        nb_cell(INSTALL),
        nb_cell(make_extract_cell(encoded)),
        nb_cell(CONFIG),
        nb_cell(DATA_UTILS),
        nb_cell(MODEL_CODE),
        nb_cell(RUN),
        nb_cell(DOWNLOAD),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = OUT_DIR / "complaint_topic_round4_oneclick_colab.ipynb"
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[oneclick] {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
