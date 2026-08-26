from __future__ import annotations

import json
import shutil
from pathlib import Path
from textwrap import dedent


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text,
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code,
    }


def build_notebook() -> dict:
    cells: list[dict] = []

    cells.append(
        md_cell(
            dedent(
                """
                # WQF7007 Task 2 One-Click (Same-Family Baseline vs Improved)

                This notebook is designed for your group project requirement:
                - Baseline: `XLM-R + class-weighted CE`
                - Improved: `XLM-R + focal loss` (same model family)

                ## How to use
                1. Upload the provided zip to Colab.
                2. Extract it.
                3. Open this notebook from the extracted folder.
                4. Runtime -> GPU -> Run all.
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                import os, sys, subprocess, importlib
                from pathlib import Path

                os.environ["WANDB_DISABLED"] = "true"

                required = {
                    "numpy": "1.26.4",
                    "pandas": "2.2.2",
                    "scipy": "1.11.4",
                    "scikit-learn": "1.5.1",
                    "transformers": "4.44.2",
                    "accelerate": "0.33.0",
                    "torch": None,
                    "tqdm": None,
                }

                def need_install(pkg, ver):
                    try:
                        mod = importlib.import_module(pkg.replace("-", "_"))
                        if ver is None:
                            return False
                        return getattr(mod, "__version__", None) != ver
                    except Exception:
                        return True

                to_install = []
                for p, v in required.items():
                    if need_install(p, v):
                        to_install.append(f"{p}=={v}" if v else p)

                if to_install:
                    print("Installing packages:", to_install)
                    subprocess.check_call([
                        sys.executable, "-m", "pip", "install",
                        "--no-cache-dir", "--force-reinstall", *to_install
                    ])
                    print("Dependencies installed. Runtime will restart now. Re-run all cells after reconnect.")
                    os.kill(os.getpid(), 9)
                else:
                    print("Dependencies already satisfied.")
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                import random, time, json, shutil
                import numpy as np
                import pandas as pd
                import torch
                import torch.nn as nn
                from pathlib import Path
                from sklearn.metrics import f1_score, classification_report
                from sklearn.utils.class_weight import compute_class_weight
                from torch.utils.data import Dataset
                from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

                SEED = 42
                random.seed(SEED)
                np.random.seed(SEED)
                torch.manual_seed(SEED)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(SEED)

                print("CUDA available:", torch.cuda.is_available())
                if torch.cuda.is_available():
                    print("GPU:", torch.cuda.get_device_name(0))
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                # Auto-detect bundle root
                candidates = [
                    Path("/content/wqf7007_task2_oneclick_bundle"),
                    Path("/content"),
                    Path("."),
                ]

                bundle_root = None
                for c in candidates:
                    p = c / "data" / "complaint_gold_neg_only_train.csv"
                    if p.exists():
                        bundle_root = c
                        break
                if bundle_root is None:
                    raise FileNotFoundError("Cannot find data/complaint_gold_neg_only_train.csv. Please check extraction path.")

                print("Bundle root:", bundle_root.resolve())
                data_dir = bundle_root / "data"

                train_path = data_dir / "complaint_gold_neg_only_train.csv"
                val_path = data_dir / "complaint_gold_neg_only_val.csv"
                test_path = data_dir / "complaint_gold_neg_only_test.csv"

                train_df = pd.read_csv(train_path)
                val_df = pd.read_csv(val_path)
                test_df = pd.read_csv(test_path)

                TEXT_COL = "text"
                LABEL_COL = "verified_complaint_topic"
                LANG_COL = "complaint_lang_group"

                for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
                    before = len(df)
                    df.dropna(subset=[TEXT_COL, LABEL_COL], inplace=True)
                    after = len(df)
                    print(f"{name}: {before} -> {after}")

                labels = sorted(train_df[LABEL_COL].unique().tolist())
                label2id = {l: i for i, l in enumerate(labels)}
                id2label = {i: l for l, i in label2id.items()}
                num_labels = len(labels)

                for df in [train_df, val_df, test_df]:
                    df["label_id"] = df[LABEL_COL].map(label2id)

                print("num_labels:", num_labels)
                print("labels:", labels)
                print("split sizes:", len(train_df), len(val_df), len(test_df))
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                MODEL_NAME = "xlm-roberta-base"
                MAX_LEN = 192

                tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

                class TopicDataset(Dataset):
                    def __init__(self, df):
                        self.texts = df[TEXT_COL].astype(str).tolist()
                        self.labels = df["label_id"].astype(int).tolist()

                    def __len__(self):
                        return len(self.texts)

                    def __getitem__(self, idx):
                        enc = tokenizer(
                            self.texts[idx],
                            truncation=True,
                            padding="max_length",
                            max_length=MAX_LEN,
                            return_tensors="pt",
                        )
                        item = {k: v.squeeze(0) for k, v in enc.items()}
                        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
                        return item

                train_ds = TopicDataset(train_df)
                val_ds = TopicDataset(val_df)
                test_ds = TopicDataset(test_df)

                def compute_metrics(eval_pred):
                    logits, labels_np = eval_pred
                    preds = np.argmax(logits, axis=1)
                    return {
                        "macro_f1": f1_score(labels_np, preds, average="macro"),
                        "weighted_f1": f1_score(labels_np, preds, average="weighted"),
                    }
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                class WeightedCETrainer(Trainer):
                    def __init__(self, class_weights=None, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.class_weights = class_weights

                    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                        labels = inputs.get("labels")
                        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
                        logits = outputs.logits
                        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
                        loss = loss_fct(logits, labels)
                        return (loss, outputs) if return_outputs else loss

                cw = compute_class_weight(
                    class_weight="balanced",
                    classes=np.arange(num_labels),
                    y=train_df["label_id"].values
                )
                class_weights = torch.tensor(cw, dtype=torch.float)
                print("class_weights:", class_weights.tolist())

                baseline_model = AutoModelForSequenceClassification.from_pretrained(
                    MODEL_NAME, num_labels=num_labels, id2label=id2label, label2id=label2id
                )

                base_args = TrainingArguments(
                    output_dir="/content/baseline_xlmr",
                    learning_rate=2e-5,
                    per_device_train_batch_size=16,
                    per_device_eval_batch_size=16,
                    num_train_epochs=3,
                    weight_decay=0.01,
                    evaluation_strategy="epoch",
                    save_strategy="epoch",
                    load_best_model_at_end=True,
                    metric_for_best_model="macro_f1",
                    greater_is_better=True,
                    save_total_limit=1,
                    fp16=torch.cuda.is_available(),
                    seed=SEED,
                    logging_steps=20,
                    report_to=[],
                )

                baseline_trainer = WeightedCETrainer(
                    model=baseline_model,
                    args=base_args,
                    train_dataset=train_ds,
                    eval_dataset=val_ds,
                    tokenizer=tokenizer,
                    compute_metrics=compute_metrics,
                    class_weights=class_weights,
                )

                baseline_trainer.train()
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                class FocalLoss(nn.Module):
                    def __init__(self, alpha=None, gamma=1.5):
                        super().__init__()
                        self.alpha = alpha
                        self.gamma = gamma

                    def forward(self, logits, targets):
                        alpha = self.alpha.to(logits.device) if self.alpha is not None else None
                        ce = nn.functional.cross_entropy(logits, targets, weight=alpha, reduction="none")
                        pt = torch.exp(-ce)
                        return (((1 - pt) ** self.gamma) * ce).mean()

                class FocalTrainer(Trainer):
                    def __init__(self, focal_alpha=None, gamma=1.5, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.focal = FocalLoss(alpha=focal_alpha, gamma=gamma)

                    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                        labels = inputs.get("labels")
                        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
                        logits = outputs.logits
                        loss = self.focal(logits, labels)
                        return (loss, outputs) if return_outputs else loss

                improved_model = AutoModelForSequenceClassification.from_pretrained(
                    MODEL_NAME, num_labels=num_labels, id2label=id2label, label2id=label2id
                )

                improved_args = TrainingArguments(
                    output_dir="/content/improved_xlmr_focal",
                    learning_rate=2e-5,
                    per_device_train_batch_size=16,
                    per_device_eval_batch_size=16,
                    num_train_epochs=3,
                    weight_decay=0.01,
                    evaluation_strategy="epoch",
                    save_strategy="epoch",
                    load_best_model_at_end=True,
                    metric_for_best_model="macro_f1",
                    greater_is_better=True,
                    save_total_limit=1,
                    fp16=torch.cuda.is_available(),
                    seed=SEED,
                    logging_steps=20,
                    report_to=[],
                )

                improved_trainer = FocalTrainer(
                    model=improved_model,
                    args=improved_args,
                    train_dataset=train_ds,
                    eval_dataset=val_ds,
                    tokenizer=tokenizer,
                    compute_metrics=compute_metrics,
                    focal_alpha=class_weights.to(torch.float),
                    gamma=1.5,
                )

                improved_trainer.train()
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                def evaluate(trainer, name):
                    pred = trainer.predict(test_ds)
                    y_true = pred.label_ids
                    y_pred = np.argmax(pred.predictions, axis=1)
                    macro = f1_score(y_true, y_pred, average="macro")
                    weighted = f1_score(y_true, y_pred, average="weighted")
                    print(f"{name}: test macro_f1={macro:.4f}, weighted_f1={weighted:.4f}")
                    print(classification_report(y_true, y_pred, target_names=labels, digits=4))
                    out = test_df.copy()
                    out["pred_id"] = y_pred
                    out["pred_label"] = out["pred_id"].map(id2label)
                    return out, macro, weighted

                baseline_out, baseline_macro, baseline_weighted = evaluate(baseline_trainer, "baseline_xlmr_weighted_ce")
                improved_out, improved_macro, improved_weighted = evaluate(improved_trainer, "improved_xlmr_focal")

                def per_lang_macro(df):
                    rows = []
                    if LANG_COL not in df.columns:
                        return pd.DataFrame()
                    for lang, g in df.groupby(LANG_COL):
                        rows.append({
                            "lang": lang,
                            "macro_f1": f1_score(g["label_id"], g["pred_id"], average="macro"),
                            "n": len(g),
                        })
                    return pd.DataFrame(rows).sort_values("lang")

                baseline_lang = per_lang_macro(baseline_out)
                improved_lang = per_lang_macro(improved_out)

                print("\nBaseline per-language:")
                display(baseline_lang)
                print("\nImproved per-language:")
                display(improved_lang)
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_dir = Path(f"/content/wqf7007_task2_outputs_{ts}")
                out_dir.mkdir(parents=True, exist_ok=True)

                summary = pd.DataFrame([
                    {"model": "baseline_xlmr_weighted_ce", "macro_f1": baseline_macro, "weighted_f1": baseline_weighted},
                    {"model": "improved_xlmr_focal", "macro_f1": improved_macro, "weighted_f1": improved_weighted},
                ])
                summary.to_csv(out_dir / "task2_model_summary.csv", index=False)
                baseline_out.to_csv(out_dir / "task2_test_predictions_baseline.csv", index=False)
                improved_out.to_csv(out_dir / "task2_test_predictions_improved.csv", index=False)
                baseline_lang.to_csv(out_dir / "task2_per_lang_baseline.csv", index=False)
                improved_lang.to_csv(out_dir / "task2_per_lang_improved.csv", index=False)

                with open(out_dir / "task2_result_note.txt", "w", encoding="utf-8") as f:
                    f.write("Compare same-family models only: XLM-R baseline vs XLM-R focal improved.\n")
                    f.write(f"baseline_macro_f1={baseline_macro:.6f}\n")
                    f.write(f"improved_macro_f1={improved_macro:.6f}\n")

                zip_path = shutil.make_archive(str(out_dir), "zip", root_dir=out_dir)
                print("Saved output folder:", out_dir)
                print("Saved output zip:", zip_path)
                summary
                """
            ).strip()
        )
    )

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_bundle(root: Path) -> Path:
    src_data = root / "data" / "complaint_gold_round2"
    needed = [
        "complaint_gold_neg_only_train.csv",
        "complaint_gold_neg_only_val.csv",
        "complaint_gold_neg_only_test.csv",
    ]
    for f in needed:
        p = src_data / f
        if not p.exists():
            raise FileNotFoundError(f"Missing required dataset file: {p}")

    bundle_dir = root / "colab_bundles" / "wqf7007_task2_oneclick_bundle"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    (bundle_dir / "data").mkdir(parents=True, exist_ok=True)

    # copy data
    for f in needed:
        shutil.copy2(src_data / f, bundle_dir / "data" / f)

    # notebook
    nb = build_notebook()
    nb_path = bundle_dir / "WQF7007_Task2_OneClick_Colab.ipynb"
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")

    # readme
    readme = dedent(
        """
        # WQF7007 Task2 OneClick Bundle

        ## Files
        - `WQF7007_Task2_OneClick_Colab.ipynb`
        - `data/complaint_gold_neg_only_train.csv`
        - `data/complaint_gold_neg_only_val.csv`
        - `data/complaint_gold_neg_only_test.csv`

        ## Colab usage
        1. Upload this zip file to Colab (`/content`).
        2. Run:
           ```python
           import zipfile
           zip_path = "/content/wqf7007_task2_oneclick_bundle.zip"
           with zipfile.ZipFile(zip_path, "r") as zf:
               zf.extractall("/content/wqf7007_task2_oneclick_bundle")
           ```
        3. Open:
           `/content/wqf7007_task2_oneclick_bundle/WQF7007_Task2_OneClick_Colab.ipynb`
        4. Runtime -> GPU -> Run all.
        5. Final outputs will be generated under `/content/wqf7007_task2_outputs_YYYYMMDD_HHMMSS`.
        """
    ).strip()
    (bundle_dir / "README.txt").write_text(readme, encoding="utf-8")

    zip_base = root / "colab_bundles" / "wqf7007_task2_oneclick_bundle"
    zip_path = Path(shutil.make_archive(str(zip_base), "zip", root_dir=bundle_dir))
    return zip_path


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    out_zip = build_bundle(repo_root)
    print(f"Bundle ready: {out_zip}")
