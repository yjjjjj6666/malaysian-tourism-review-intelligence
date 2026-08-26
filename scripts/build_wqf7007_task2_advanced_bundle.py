from __future__ import annotations

import json
import shutil
from pathlib import Path
from textwrap import dedent


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code}


def build_notebook() -> dict:
    cells: list[dict] = []

    cells.append(
        md_cell(
            dedent(
                """
                # WQF7007 Task 2 Advanced XLM-R Improvement Sweep

                This notebook keeps the comparison within the same model family:

                - Baseline: `XLM-R + class-weighted cross-entropy`
                - Improved candidates: `XLM-R + focal loss`, `XLM-R + class oversampling`, and `XLM-R + oversampling + focal loss`

                The final model is selected by validation macro-F1, then evaluated on the test set.
                This avoids selecting a worse variant blindly.
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                import os, sys, subprocess, importlib

                os.environ["WANDB_DISABLED"] = "true"

                required = [
                    ("numpy", "numpy", "1.26.4"),
                    ("pandas", "pandas", "2.2.2"),
                    ("scipy", "scipy", "1.11.4"),
                    ("sklearn", "scikit-learn", "1.5.1"),
                    ("transformers", "transformers", "4.44.2"),
                    ("accelerate", "accelerate", "0.33.0"),
                    ("tqdm", "tqdm", None),
                ]

                to_install = []
                for import_name, pip_name, version in required:
                    try:
                        mod = importlib.import_module(import_name)
                        if version is not None and getattr(mod, "__version__", None) != version:
                            to_install.append(f"{pip_name}=={version}")
                    except Exception:
                        to_install.append(f"{pip_name}=={version}" if version else pip_name)

                if to_install:
                    print("Installing:", to_install)
                    subprocess.check_call([
                        sys.executable, "-m", "pip", "install",
                        "--no-cache-dir", "--force-reinstall", *to_install
                    ])
                    print("Dependencies installed. Runtime will restart. Re-run all cells after reconnect.")
                    os.kill(os.getpid(), 9)
                else:
                    print("Dependencies already OK.")
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                import gc, json, random, shutil, time
                from pathlib import Path

                import numpy as np
                import pandas as pd
                import torch
                import torch.nn as nn
                from sklearn.metrics import accuracy_score, classification_report, f1_score
                from sklearn.utils.class_weight import compute_class_weight
                from torch.utils.data import Dataset
                from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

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
                # Find data automatically in Colab /content or Google Drive.
                try:
                    from google.colab import drive
                    drive.mount("/content/drive")
                except Exception as e:
                    print("Drive mount skipped:", repr(e))

                def find_data_dir():
                    roots = [
                        Path("/content"),
                        Path("/content/drive/MyDrive/07"),
                        Path("/content/drive/MyDrive"),
                        Path("."),
                    ]
                    for root in roots:
                        if not root.exists():
                            continue
                        for p in root.rglob("complaint_gold_neg_only_train.csv"):
                            d = p.parent
                            if (d / "complaint_gold_neg_only_val.csv").exists() and (d / "complaint_gold_neg_only_test.csv").exists():
                                return d
                    return None

                data_dir = find_data_dir()
                if data_dir is None:
                    raise FileNotFoundError("Cannot find train/val/test CSV files.")

                print("Using data_dir:", data_dir)
                train_df = pd.read_csv(data_dir / "complaint_gold_neg_only_train.csv")
                val_df = pd.read_csv(data_dir / "complaint_gold_neg_only_val.csv")
                test_df = pd.read_csv(data_dir / "complaint_gold_neg_only_test.csv")

                TEXT_COL = "text"
                LABEL_COL = "verified_complaint_topic"
                LANG_COL = "complaint_lang_group"

                for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
                    before = len(df)
                    df.dropna(subset=[TEXT_COL, LABEL_COL], inplace=True)
                    after = len(df)
                    print(f"{name}: {before} -> {after}")

                labels = sorted(train_df[LABEL_COL].unique().tolist())
                label2id = {label: idx for idx, label in enumerate(labels)}
                id2label = {idx: label for label, idx in label2id.items()}
                num_labels = len(labels)

                for df in [train_df, val_df, test_df]:
                    df["label_id"] = df[LABEL_COL].map(label2id)

                print("labels:", labels)
                print("split sizes:", len(train_df), len(val_df), len(test_df))
                print("train distribution:")
                print(train_df[LABEL_COL].value_counts())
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
                EPOCHS = 4
                BATCH_SIZE = 16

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

                def make_oversampled_df(df):
                    max_count = df[LABEL_COL].value_counts().max()
                    parts = []
                    for _, g in df.groupby(LABEL_COL):
                        parts.append(g.sample(n=max_count, replace=True, random_state=SEED))
                    return pd.concat(parts).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

                oversampled_train_df = make_oversampled_df(train_df)
                print("oversampled train size:", len(oversampled_train_df))
                print(oversampled_train_df[LABEL_COL].value_counts())

                val_ds = TopicDataset(val_df)
                test_ds = TopicDataset(test_df)

                class_weights_np = compute_class_weight(
                    class_weight="balanced",
                    classes=np.arange(num_labels),
                    y=train_df["label_id"].values,
                )
                class_weights = torch.tensor(class_weights_np, dtype=torch.float)
                print("class weights:", class_weights.tolist())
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

                class FlexibleTrainer(Trainer):
                    def __init__(self, loss_type="weighted_ce", class_weights=None, gamma=1.5, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.loss_type = loss_type
                        self.class_weights = class_weights
                        self.gamma = gamma

                    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                        labels_batch = inputs.get("labels")
                        outputs = model(**{k: v for k, v in inputs.items() if k != "labels"})
                        logits = outputs.logits

                        if self.loss_type == "ce":
                            loss = nn.functional.cross_entropy(logits, labels_batch)
                        elif self.loss_type == "weighted_ce":
                            weight = self.class_weights.to(logits.device)
                            loss = nn.functional.cross_entropy(logits, labels_batch, weight=weight)
                        elif self.loss_type == "focal":
                            weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
                            loss = FocalLoss(alpha=weight, gamma=self.gamma)(logits, labels_batch)
                        else:
                            raise ValueError(f"Unknown loss_type: {self.loss_type}")

                        return (loss, outputs) if return_outputs else loss

                def compute_metrics(eval_pred):
                    logits, y_true = eval_pred
                    y_pred = np.argmax(logits, axis=1)
                    return {
                        "accuracy": accuracy_score(y_true, y_pred),
                        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
                    }

                def predict_to_df(trainer, dataset, base_df):
                    pred = trainer.predict(dataset)
                    y_pred = np.argmax(pred.predictions, axis=1)
                    out = base_df.copy()
                    out["pred_id"] = y_pred
                    out["pred_label"] = out["pred_id"].map(id2label)
                    return out

                def metric_row(model_name, split, df):
                    return {
                        "model": model_name,
                        "split": split,
                        "accuracy": accuracy_score(df["label_id"], df["pred_id"]),
                        "macro_f1": f1_score(df["label_id"], df["pred_id"], average="macro", zero_division=0),
                        "weighted_f1": f1_score(df["label_id"], df["pred_id"], average="weighted", zero_division=0),
                    }

                def per_class_df(model_name, split, df):
                    rep = classification_report(
                        df["label_id"], df["pred_id"],
                        labels=list(range(num_labels)),
                        target_names=labels,
                        output_dict=True,
                        zero_division=0,
                    )
                    rows = []
                    for label in labels:
                        rows.append({
                            "model": model_name,
                            "split": split,
                            "class": label,
                            "precision": rep[label]["precision"],
                            "recall": rep[label]["recall"],
                            "f1": rep[label]["f1-score"],
                            "support": int(rep[label]["support"]),
                        })
                    return pd.DataFrame(rows)

                def per_lang_df(model_name, split, df):
                    rows = []
                    if LANG_COL not in df.columns:
                        return pd.DataFrame(rows)
                    for lang, g in df.groupby(LANG_COL):
                        rows.append({
                            "model": model_name,
                            "split": split,
                            "lang": lang,
                            "macro_f1": f1_score(g["label_id"], g["pred_id"], average="macro", zero_division=0),
                            "weighted_f1": f1_score(g["label_id"], g["pred_id"], average="weighted", zero_division=0),
                            "n": len(g),
                        })
                    return pd.DataFrame(rows)
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                variants = [
                    {
                        "name": "baseline_weighted_ce",
                        "train_df": train_df,
                        "loss_type": "weighted_ce",
                        "class_weights": class_weights,
                        "gamma": None,
                    },
                    {
                        "name": "focal_g0_5_weighted",
                        "train_df": train_df,
                        "loss_type": "focal",
                        "class_weights": class_weights,
                        "gamma": 0.5,
                    },
                    {
                        "name": "focal_g1_0_weighted",
                        "train_df": train_df,
                        "loss_type": "focal",
                        "class_weights": class_weights,
                        "gamma": 1.0,
                    },
                    {
                        "name": "focal_g2_0_weighted",
                        "train_df": train_df,
                        "loss_type": "focal",
                        "class_weights": class_weights,
                        "gamma": 2.0,
                    },
                    {
                        "name": "oversample_ce",
                        "train_df": oversampled_train_df,
                        "loss_type": "ce",
                        "class_weights": None,
                        "gamma": None,
                    },
                    {
                        "name": "oversample_focal_g1_0",
                        "train_df": oversampled_train_df,
                        "loss_type": "focal",
                        "class_weights": None,
                        "gamma": 1.0,
                    },
                ]

                all_metric_rows = []
                all_per_class = []
                all_per_lang = []
                prediction_files = []

                run_root = Path(f"/content/wqf7007_task2_advanced_{time.strftime('%Y%m%d_%H%M%S')}")
                run_root.mkdir(parents=True, exist_ok=True)

                for cfg in variants:
                    name = cfg["name"]
                    print(f"\n===== Training {name} =====")
                    random.seed(SEED)
                    np.random.seed(SEED)
                    torch.manual_seed(SEED)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(SEED)

                    train_ds = TopicDataset(cfg["train_df"])
                    model = AutoModelForSequenceClassification.from_pretrained(
                        MODEL_NAME,
                        num_labels=num_labels,
                        id2label=id2label,
                        label2id=label2id,
                    )

                    args = TrainingArguments(
                        output_dir=str(run_root / f"ckpt_{name}"),
                        learning_rate=2e-5,
                        per_device_train_batch_size=BATCH_SIZE,
                        per_device_eval_batch_size=BATCH_SIZE,
                        num_train_epochs=EPOCHS,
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

                    trainer = FlexibleTrainer(
                        model=model,
                        args=args,
                        train_dataset=train_ds,
                        eval_dataset=val_ds,
                        tokenizer=tokenizer,
                        compute_metrics=compute_metrics,
                        loss_type=cfg["loss_type"],
                        class_weights=cfg["class_weights"],
                        gamma=cfg["gamma"] if cfg["gamma"] is not None else 1.5,
                    )

                    trainer.train()

                    val_pred_df = predict_to_df(trainer, val_ds, val_df)
                    test_pred_df = predict_to_df(trainer, test_ds, test_df)

                    all_metric_rows.append(metric_row(name, "val", val_pred_df))
                    all_metric_rows.append(metric_row(name, "test", test_pred_df))
                    all_per_class.append(per_class_df(name, "val", val_pred_df))
                    all_per_class.append(per_class_df(name, "test", test_pred_df))
                    all_per_lang.append(per_lang_df(name, "val", val_pred_df))
                    all_per_lang.append(per_lang_df(name, "test", test_pred_df))

                    pred_path = run_root / f"test_predictions_{name}.csv"
                    test_pred_df.to_csv(pred_path, index=False)
                    prediction_files.append(pred_path)

                    del trainer, model, train_ds
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                summary = pd.DataFrame(all_metric_rows)
                per_class = pd.concat(all_per_class, ignore_index=True)
                per_lang = pd.concat(all_per_lang, ignore_index=True) if all_per_lang else pd.DataFrame()

                summary.to_csv(run_root / "advanced_model_summary.csv", index=False)
                per_class.to_csv(run_root / "advanced_per_class.csv", index=False)
                per_lang.to_csv(run_root / "advanced_per_language.csv", index=False)

                val_summary = summary[summary["split"] == "val"].sort_values(["macro_f1", "weighted_f1"], ascending=False)
                best_name = val_summary.iloc[0]["model"]
                baseline_val = summary[(summary["model"] == "baseline_weighted_ce") & (summary["split"] == "val")].iloc[0]
                best_val = summary[(summary["model"] == best_name) & (summary["split"] == "val")].iloc[0]
                best_test = summary[(summary["model"] == best_name) & (summary["split"] == "test")].iloc[0]
                baseline_test = summary[(summary["model"] == "baseline_weighted_ce") & (summary["split"] == "test")].iloc[0]

                decision = {
                    "selection_metric": "validation_macro_f1",
                    "selected_model": best_name,
                    "baseline_val_macro_f1": float(baseline_val["macro_f1"]),
                    "selected_val_macro_f1": float(best_val["macro_f1"]),
                    "baseline_test_macro_f1": float(baseline_test["macro_f1"]),
                    "selected_test_macro_f1": float(best_test["macro_f1"]),
                    "selected_test_accuracy": float(best_test["accuracy"]),
                    "selected_test_weighted_f1": float(best_test["weighted_f1"]),
                }
                (run_root / "advanced_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

                report = f'''# Advanced XLM-R Model Selection Report

Selection metric: validation macro-F1

Selected model: {best_name}

Baseline validation macro-F1: {baseline_val['macro_f1']:.4f}
Selected validation macro-F1: {best_val['macro_f1']:.4f}

Baseline test macro-F1: {baseline_test['macro_f1']:.4f}
Selected test macro-F1: {best_test['macro_f1']:.4f}
Selected test accuracy: {best_test['accuracy']:.4f}
Selected test weighted-F1: {best_test['weighted_f1']:.4f}

Interpretation:
The model is selected using validation macro-F1 to avoid choosing an improved variant that is worse than the baseline on the development criterion. If the selected model is not an improved variant, the baseline should remain the final deployed model and the other variants should be reported as ablation studies.
'''
                (run_root / "ADVANCED_MODEL_SELECTION_REPORT.md").write_text(report, encoding="utf-8")

                zip_path = shutil.make_archive(str(run_root), "zip", root_dir=run_root)
                print("\n===== Summary =====")
                display(summary.sort_values(["split", "macro_f1"], ascending=[True, False]))
                print("Selected model:", best_name)
                print("Output folder:", run_root)
                print("Output zip:", zip_path)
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
    for filename in needed:
        if not (src_data / filename).exists():
            raise FileNotFoundError(src_data / filename)

    bundle_dir = root / "colab_bundles" / "wqf7007_task2_advanced_xlmr_bundle"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    (bundle_dir / "data").mkdir(parents=True, exist_ok=True)

    for filename in needed:
        shutil.copy2(src_data / filename, bundle_dir / "data" / filename)

    notebook = build_notebook()
    (bundle_dir / "WQF7007_Task2_Advanced_XLMR_Colab.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    readme = dedent(
        """
        # WQF7007 Task 2 Advanced XLM-R Bundle

        This bundle runs multiple same-family XLM-R variants and selects the best one by validation macro-F1.

        ## Use in Colab

        1. Upload this zip to Colab or Google Drive.
        2. Extract it.
        3. Open `WQF7007_Task2_Advanced_XLMR_Colab.ipynb`.
        4. Runtime -> GPU -> Run all.
        5. Send back the generated `wqf7007_task2_advanced_*.zip`.

        ## Main comparison

        - Baseline: XLM-R + class-weighted cross-entropy
        - Improved candidates:
          - XLM-R + focal loss gamma sweep
          - XLM-R + class oversampling
          - XLM-R + oversampling + focal loss
        """
    ).strip()
    (bundle_dir / "README.txt").write_text(readme, encoding="utf-8")

    zip_path = Path(shutil.make_archive(str(bundle_dir), "zip", root_dir=bundle_dir))
    return zip_path


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    out = build_bundle(repo_root)
    print(f"Bundle ready: {out}")
