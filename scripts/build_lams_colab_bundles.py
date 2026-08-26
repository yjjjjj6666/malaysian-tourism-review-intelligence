from __future__ import annotations

import argparse
import json
import shutil
import textwrap
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
STAMP = datetime.now().strftime("%Y-%m-%d")

LAMS_DATA_ROOT = RESULTS_DIR / "colab_lams_selected_backbone_pack_2026-04-19_v2"
COMPLAINT_SCORE_SOURCE = RESULTS_DIR / "upgrade_app_reviews_enriched.csv"
COMPLAINT_SCORE_COLUMNS = [
    "review_id",
    "complaint_state",
    "complaint_score",
    "unresolved_score",
    "escalation_score",
    "broad_theme",
    "topic_confidence",
]

COMMON_FILES = [
    PROJECT_ROOT / "config.py",
    PROJECT_ROOT / "pipelines" / "__init__.py",
    PROJECT_ROOT / "pipelines" / "common.py",
    PROJECT_ROOT / "pipelines" / "47_run_lams_backbone_study.py",
]
ANNOTATION_FILES = [
    PROJECT_ROOT / "results" / "annotation_packs" / "theme_routing_supervised_annotation_pack.csv",
    PROJECT_ROOT / "results" / "annotation_packs" / "complaint_state_supervised_annotation_pack.csv",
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

BACKBONE_SPECS = {
    "mbert": {
        "label": "mBERT",
        "model_dir": PROJECT_ROOT / "models" / "mbert_main_v1",
        "bundle_name": f"colab_routec_mbert_bundle_{STAMP}",
        "model_rel": Path("models") / "mbert_main_v1",
        "output_dir_name": "colab_outputs_routec_mbert",
    },
    "xlmr": {
        "label": "XLM-R",
        "model_dir": PROJECT_ROOT / "models" / "xlmr_main_v2",
        "bundle_name": f"colab_routec_xlmr_bundle_{STAMP}",
        "model_rel": Path("models") / "xlmr_main_v2",
        "output_dir_name": "colab_outputs_routec_xlmr",
    },
}


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def build_requirements_text() -> str:
    return textwrap.dedent(
        """
        transformers
        accelerate
        pandas
        numpy
        scikit-learn
        scipy
        matplotlib
        sentencepiece
        safetensors
        """
    ).strip()


def build_notebook(*, backbone: str, model_rel: Path, output_dir_name: str) -> dict:
    cells: list[dict] = []
    cells.append(
        markdown_cell(
            textwrap.dedent(
                f"""
                # LAMS Colab Run: {BACKBONE_SPECS[backbone]['label']}

                This bundle runs the stronger Route-C backbone study on a single backbone package.

                It will compare:
                1. plain backbone reference
                2. Route-B weak-only Tri-Task + LangGate
                3. Route-C Tri-Task + Gold Refine
                4. Route-C Tri-Task + LangGate + Gold Refine
                """
            ).strip()
        )
    )
    cells.append(code_cell("from google.colab import drive\ndrive.mount('/content/drive', force_remount=True)"))
    cells.append(
        code_cell(
            textwrap.dedent(
                f"""
                from pathlib import Path
                import os

                def find_bundle_root():
                    search_roots = [
                        Path('/content/drive/MyDrive'),
                        Path('/content/drive/Shareddrives'),
                    ]
                    candidates = []
                    for root in search_roots:
                        if not root.exists():
                            continue
                        for path in root.rglob('bundle_manifest.json'):
                            parent = path.parent
                            needed = {{
                                parent / 'bundle_manifest.json',
                                parent / 'pipelines' / '47_run_lams_backbone_study.py',
                                parent / 'train.csv',
                                parent / 'val.csv',
                                parent / 'test.csv',
                                parent / 'annotation_packs' / 'theme_routing_supervised_annotation_pack.csv',
                                parent / 'annotation_packs' / 'complaint_state_supervised_annotation_pack.csv',
                                parent / '{model_rel.as_posix()}' / 'config.json',
                            }}
                            if all(item.exists() for item in needed):
                                candidates.append(parent)
                    candidates = sorted(set(candidates), key=lambda p: len(str(p)))
                    if not candidates:
                        raise FileNotFoundError('Could not find the uploaded LAMS bundle in Google Drive.')
                    return candidates[0]

                PROJECT_ROOT = find_bundle_root()
                os.chdir(PROJECT_ROOT)
                print("PROJECT_ROOT =", PROJECT_ROOT)
                """
            ).strip()
        )
    )
    cells.append(code_cell("!nvidia-smi"))
    cells.append(code_cell("!pip install -q -r requirements_lams_colab.txt"))
    cells.append(
        code_cell(
            textwrap.dedent(
                f"""
                BACKBONE = "{backbone}"
                MODEL_DIR = "{model_rel.as_posix()}"
                OUTPUT_DIR = "{output_dir_name}"

                cmd = (
                    "python pipelines/47_run_lams_backbone_study.py "
                    f"--backbone {{BACKBONE}} "
                    "--suite routec "
                    f"--model-dir {{MODEL_DIR}} "
                    "--train-path train.csv "
                    "--val-path val.csv "
                    "--test-path test.csv "
                    "--gold-theme-pack annotation_packs/theme_routing_supervised_annotation_pack.csv "
                    "--gold-complaint-pack annotation_packs/complaint_state_supervised_annotation_pack.csv "
                    f"--output-dir {{OUTPUT_DIR}}"
                )
                print(cmd)
                !$cmd
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                f"""
                from pathlib import Path
                out = Path("{output_dir_name}")
                print("Output exists:", out.exists())
                if out.exists():
                    for p in sorted(out.iterdir()):
                        print(p)
                """
            ).strip()
        )
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_readme(*, backbone: str, bundle_name: str, output_dir_name: str) -> str:
    label = BACKBONE_SPECS[backbone]["label"]
    return textwrap.dedent(
        f"""
        Colab Route-C bundle for {label}.

        Usage:
        1. Upload the whole extracted folder `{bundle_name}` to Google Drive.
        2. Open `RUN_IN_COLAB.ipynb` with GPU runtime.
        3. Run all cells.

        Main outputs after execution:
        - `{output_dir_name}/lams_summary.csv`
        - `{output_dir_name}/lams_by_language.csv`
        - `{output_dir_name}/lams_significance_summary.json`
        - `{output_dir_name}/lams_comparison.png`
        - per-variant folders under `{output_dir_name}/`

        This package uses:
        - the backbone-specific final model files only
        - complaint-enriched and theme-enriched train/val/test splits for weakly supervised stage-1 training
        - reviewed gold complaint-state and broad-theme annotation packs for stage-2 refinement
        - the generic runner `pipelines/47_run_lams_backbone_study.py`
        """
    ).strip()


def copy_common_files(bundle_dir: Path) -> None:
    for src in COMMON_FILES:
        if not src.exists():
            raise FileNotFoundError(f"Missing required common file: {src}")
        rel = src.relative_to(PROJECT_ROOT)
        dst = bundle_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def copy_annotation_files(bundle_dir: Path) -> None:
    annotation_dir = bundle_dir / "annotation_packs"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    for src in ANNOTATION_FILES:
        if not src.exists():
            raise FileNotFoundError(f"Missing annotation file: {src}")
        shutil.copy2(src, annotation_dir / src.name)


def load_complaint_score_metadata() -> pd.DataFrame:
    if not COMPLAINT_SCORE_SOURCE.exists():
        raise FileNotFoundError(f"Missing complaint score source: {COMPLAINT_SCORE_SOURCE}")
    metadata = pd.read_csv(COMPLAINT_SCORE_SOURCE, usecols=lambda name: name in COMPLAINT_SCORE_COLUMNS)
    metadata = metadata.dropna(subset=["review_id"]).drop_duplicates(subset=["review_id"])
    return metadata


def copy_data_files(bundle_dir: Path) -> None:
    metadata = load_complaint_score_metadata()
    for name in ["train.csv", "val.csv", "test.csv"]:
        src = LAMS_DATA_ROOT / name
        if not src.exists():
            raise FileNotFoundError(f"Missing LAMS data file: {src}")
        split_df = pd.read_csv(src)
        split_df = split_df.merge(metadata, on="review_id", how="left", suffixes=("", "_meta"))
        for column in ["complaint_state", "complaint_score", "unresolved_score", "escalation_score"]:
            meta_column = f"{column}_meta"
            if meta_column in split_df.columns:
                if column in split_df.columns:
                    split_df[column] = split_df[column].combine_first(split_df[meta_column])
                else:
                    split_df[column] = split_df[meta_column]
                split_df.drop(columns=[meta_column], inplace=True)
        if split_df["complaint_state"].isna().any():
            missing = int(split_df["complaint_state"].isna().sum())
            raise ValueError(f"{name} still has {missing} rows without complaint_state after score enrichment.")
        split_df.to_csv(bundle_dir / name, index=False, encoding="utf-8-sig")


def copy_model_files(bundle_dir: Path, *, backbone: str) -> None:
    spec = BACKBONE_SPECS[backbone]
    model_dir = spec["model_dir"]
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing model directory: {model_dir}")
    dst_dir = bundle_dir / spec["model_rel"]
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in model_dir.iterdir():
        if item.is_file() and item.name in MODEL_FILE_ALLOWLIST:
            shutil.copy2(item, dst_dir / item.name)


def write_bundle_files(bundle_dir: Path, *, backbone: str) -> None:
    spec = BACKBONE_SPECS[backbone]
    (bundle_dir / "requirements_lams_colab.txt").write_text(build_requirements_text(), encoding="utf-8")
    (bundle_dir / "bundle_manifest.json").write_text(
        json.dumps(
            {
                "bundle_name": spec["bundle_name"],
                "backbone": backbone,
                "label": spec["label"],
                "suite": "routec",
                "output_dir_name": spec["output_dir_name"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (bundle_dir / "RUN_IN_COLAB.ipynb").write_text(
        json.dumps(
            build_notebook(
                backbone=backbone,
                model_rel=spec["model_rel"],
                output_dir_name=spec["output_dir_name"],
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (bundle_dir / "README_UPLOAD_AND_RUN.txt").write_text(
        build_readme(
            backbone=backbone,
            bundle_name=spec["bundle_name"],
            output_dir_name=spec["output_dir_name"],
        ),
        encoding="utf-8",
    )


def zip_bundle(bundle_dir: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in bundle_dir.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(bundle_dir.parent))


def build_bundle(backbone: str) -> tuple[Path, Path]:
    spec = BACKBONE_SPECS[backbone]
    bundle_dir = RESULTS_DIR / spec["bundle_name"]
    zip_path = RESULTS_DIR / f"{spec['bundle_name']}.zip"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    copy_common_files(bundle_dir)
    copy_annotation_files(bundle_dir)
    copy_data_files(bundle_dir)
    copy_model_files(bundle_dir, backbone=backbone)
    write_bundle_files(bundle_dir, backbone=backbone)
    zip_bundle(bundle_dir, zip_path)
    return bundle_dir, zip_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", nargs="*", choices=["mbert", "xlmr"], default=["mbert", "xlmr"])
    args = parser.parse_args()
    outputs = {}
    for backbone in args.backbones:
        bundle_dir, zip_path = build_bundle(backbone)
        outputs[backbone] = {"bundle_dir": str(bundle_dir), "zip_path": str(zip_path)}
        print(f"{backbone} bundle folder created: {bundle_dir}")
        print(f"{backbone} bundle zip created: {zip_path}")
    print(json.dumps(outputs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
