from __future__ import annotations

import json
import shutil
from pathlib import Path
from textwrap import dedent

import pandas as pd


LABELS = [
    "cleanliness",
    "facility_condition",
    "food",
    "location_access",
    "other",
    "service",
    "value",
]


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code_cell(code: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code}


def prepare_weak_training_file(root: Path, out_path: Path) -> pd.DataFrame:
    weak_path = root / "data" / "complaint_weak" / "complaint_weak_train_round1.csv"
    if not weak_path.exists():
        raise FileNotFoundError(weak_path)

    weak = pd.read_csv(weak_path)
    weak = weak.dropna(subset=["text", "complaint_topic_weak"]).copy()
    weak = weak[weak["weak_sent"].eq("neg")]
    weak = weak[weak["complaint_topic_weak"].isin(LABELS)]

    parts = []
    for label in LABELS:
        g = weak[weak["complaint_topic_weak"].eq(label)].copy()
        if label != "other":
            g = g[g["rule_hit_count"].fillna(0).astype(int) >= 1]
            cap = 250
            sample_weight = 0.35
        else:
            # Weak "other" is noisier because it is often a fallback class.
            cap = 80
            sample_weight = 0.15
        if len(g) > cap:
            g = g.sample(n=cap, random_state=42)
        g["topic_label"] = g["complaint_topic_weak"]
        g["source_group"] = "weak_rule_label"
        g["sample_weight"] = sample_weight
        keep_cols = [
            "text",
            "topic_label",
            "sample_weight",
            "source_group",
            "lang_group_final",
            "domain",
            "source",
            "item_name",
            "rule_hit_count",
        ]
        parts.append(g[keep_cols])

    weak_balanced = pd.concat(parts, ignore_index=True)
    weak_balanced = weak_balanced.sample(frac=1.0, random_state=42).reset_index(drop=True)
    weak_balanced.to_csv(out_path, index=False)
    return weak_balanced


def build_notebook() -> dict:
    cells: list[dict] = []

    cells.append(
        md_cell(
            dedent(
                """
                # WQF7007 Task 2: Gold-Only vs Weak-Expanded XLM-R

                This notebook keeps the model family consistent:

                - Baseline: XLM-R trained only on manually verified gold labels.
                - Improved candidates: the same XLM-R backbone trained with additional weak-labelled data.

                The weak-labelled data is used only for training with lower sample weights.
                Validation and test evaluation remain strictly on manually verified gold data.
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
                from sklearn.metrics import accuracy_score, f1_score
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
                try:
                    from google.colab import drive
                    drive.mount("/content/drive")
                except Exception as e:
                    print("Drive mount skipped:", repr(e))

                def find_bundle_data_dir():
                    roots = [
                        Path("/content"),
                        Path("/content/drive/MyDrive/07"),
                        Path("/content/drive/MyDrive"),
                        Path("."),
                    ]
                    for root in roots:
                        if not root.exists():
                            continue
                        for p in root.rglob("weak_balanced_training.csv"):
                            d = p.parent
                            needed = [
                                d / "complaint_gold_neg_only_train.csv",
                                d / "complaint_gold_neg_only_val.csv",
                                d / "complaint_gold_neg_only_test.csv",
                            ]
                            if all(x.exists() for x in needed):
                                return d
                    return None

                data_dir = find_bundle_data_dir()
                if data_dir is None:
                    raise FileNotFoundError("Cannot find bundle data folder with gold train/val/test and weak_balanced_training.csv.")

                print("Using data_dir:", data_dir)

                gold_train = pd.read_csv(data_dir / "complaint_gold_neg_only_train.csv")
                gold_val = pd.read_csv(data_dir / "complaint_gold_neg_only_val.csv")
                gold_test = pd.read_csv(data_dir / "complaint_gold_neg_only_test.csv")
                weak_train = pd.read_csv(data_dir / "weak_balanced_training.csv")

                TEXT_COL = "text"
                LABEL_COL = "topic_label"
                LANG_COL = "complaint_lang_group"

                def standardize_gold(df):
                    out = df.copy()
                    out[LABEL_COL] = out["verified_complaint_topic"]
                    out["source_group"] = "gold"
                    out["sample_weight"] = 1.0
                    if LANG_COL not in out.columns:
                        out[LANG_COL] = out.get("lang_group_final", "unknown")
                    return out

                gold_train = standardize_gold(gold_train)
                gold_val = standardize_gold(gold_val)
                gold_test = standardize_gold(gold_test)
                weak_train[LANG_COL] = weak_train.get("lang_group_final", "weak")

                labels = sorted(gold_train[LABEL_COL].dropna().unique().tolist())
                label2id = {label: idx for idx, label in enumerate(labels)}
                id2label = {idx: label for label, idx in label2id.items()}
                num_labels = len(labels)

                def attach_label_id(df):
                    out = df.dropna(subset=[TEXT_COL, LABEL_COL]).copy()
                    out = out[out[LABEL_COL].isin(labels)]
                    out["label_id"] = out[LABEL_COL].map(label2id).astype(int)
                    out["sample_weight"] = out["sample_weight"].astype(float)
                    return out

                gold_train = attach_label_id(gold_train)
                gold_val = attach_label_id(gold_val)
                gold_test = attach_label_id(gold_test)
                weak_train = attach_label_id(weak_train)

                print("labels:", labels)
                print("gold split sizes:", len(gold_train), len(gold_val), len(gold_test))
                print("weak training rows:", len(weak_train))
                print("\nGold train distribution:")
                print(gold_train[LABEL_COL].value_counts())
                print("\nWeak train distribution:")
                print(weak_train[LABEL_COL].value_counts())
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
                        self.sample_weights = df["sample_weight"].astype(float).tolist()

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
                        item["sample_weight"] = torch.tensor(self.sample_weights[idx], dtype=torch.float)
                        return item

                val_ds = TopicDataset(gold_val)
                test_ds = TopicDataset(gold_test)

                class_weights_np = compute_class_weight(
                    class_weight="balanced",
                    classes=np.array(range(num_labels)),
                    y=gold_train["label_id"].values,
                )
                class_weights = torch.tensor(class_weights_np, dtype=torch.float)
                print("class weights:", dict(zip(labels, class_weights_np.round(3))))

                def compute_metrics(eval_pred):
                    logits, y_true = eval_pred
                    y_pred = np.argmax(logits, axis=1)
                    return {
                        "accuracy": accuracy_score(y_true, y_pred),
                        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
                        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
                    }

                class WeightedTrainer(Trainer):
                    def __init__(self, loss_type="weighted_ce", gamma=1.0, class_weights=None, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.loss_type = loss_type
                        self.gamma = gamma
                        self.class_weights = class_weights

                    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                        sample_weight = inputs.pop("sample_weight").to(model.device)
                        labels_tensor = inputs.pop("labels").to(model.device)
                        inputs = {k: v.to(model.device) for k, v in inputs.items()}
                        outputs = model(**inputs)
                        logits = outputs.logits
                        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
                        per_item = nn.functional.cross_entropy(logits, labels_tensor, weight=weight, reduction="none")
                        if self.loss_type == "focal":
                            pt = torch.exp(-per_item)
                            per_item = ((1 - pt) ** self.gamma) * per_item
                        loss = (per_item * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)
                        return (loss, outputs) if return_outputs else loss

                def predict_to_df(trainer, dataset, source_df):
                    pred = trainer.predict(dataset)
                    y_true = pred.label_ids
                    y_pred = pred.predictions.argmax(axis=1)
                    out = source_df.copy()
                    out["true_label"] = [id2label[int(i)] for i in y_true]
                    out["pred_label"] = [id2label[int(i)] for i in y_pred]
                    out["correct"] = out["true_label"].eq(out["pred_label"])
                    return out

                def metric_row(model_name, split, pred_df):
                    y_true = pred_df["true_label"]
                    y_pred = pred_df["pred_label"]
                    return {
                        "model": model_name,
                        "split": split,
                        "n": len(pred_df),
                        "accuracy": accuracy_score(y_true, y_pred),
                        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
                        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
                    }

                def per_class_df(model_name, split, pred_df):
                    rows = []
                    for label in labels:
                        y_true = pred_df["true_label"].eq(label).astype(int)
                        y_pred = pred_df["pred_label"].eq(label).astype(int)
                        rows.append({
                            "model": model_name,
                            "split": split,
                            "class": label,
                            "f1": f1_score(y_true, y_pred, zero_division=0),
                            "support": int(y_true.sum()),
                        })
                    return pd.DataFrame(rows)

                def per_lang_df(model_name, split, pred_df):
                    rows = []
                    for lang, g in pred_df.groupby(LANG_COL, dropna=False):
                        rows.append({
                            "model": model_name,
                            "split": split,
                            "language_group": lang,
                            "n": len(g),
                            "accuracy": accuracy_score(g["true_label"], g["pred_label"]),
                            "macro_f1": f1_score(g["true_label"], g["pred_label"], average="macro", labels=labels, zero_division=0),
                            "weighted_f1": f1_score(g["true_label"], g["pred_label"], average="weighted", labels=labels, zero_division=0),
                        })
                    return pd.DataFrame(rows)

                def bootstrap_ci(pred_df, metric="macro_f1", n_boot=1000, seed=42):
                    rng = np.random.default_rng(seed)
                    idx = np.arange(len(pred_df))
                    vals = []
                    for _ in range(n_boot):
                        sample_idx = rng.choice(idx, size=len(idx), replace=True)
                        y_true = pred_df.iloc[sample_idx]["true_label"]
                        y_pred = pred_df.iloc[sample_idx]["pred_label"]
                        if metric == "accuracy":
                            vals.append(accuracy_score(y_true, y_pred))
                        elif metric == "weighted_f1":
                            vals.append(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0))
                        else:
                            vals.append(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0))
                    return np.percentile(vals, [2.5, 97.5]).tolist()
                """
            ).strip()
        )
    )

    cells.append(
        code_cell(
            dedent(
                r"""
                def make_variant_train_df(mode, weak_weight=None):
                    if mode == "gold":
                        return gold_train.copy()
                    weak = weak_train.copy()
                    if weak_weight is not None:
                        weak["sample_weight"] = weak["topic_label"].map(lambda x: 0.15 if x == "other" else weak_weight)
                    return pd.concat([gold_train, weak], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

                variants = [
                    {
                        "name": "gold_only_weighted_ce",
                        "mode": "gold",
                        "weak_weight": None,
                        "loss_type": "weighted_ce",
                        "gamma": 1.0,
                    },
                    {
                        "name": "gold_plus_weak_w0_25_ce",
                        "mode": "expanded",
                        "weak_weight": 0.25,
                        "loss_type": "weighted_ce",
                        "gamma": 1.0,
                    },
                    {
                        "name": "gold_plus_weak_w0_35_ce",
                        "mode": "expanded",
                        "weak_weight": 0.35,
                        "loss_type": "weighted_ce",
                        "gamma": 1.0,
                    },
                    {
                        "name": "gold_plus_weak_w0_35_focal_g1",
                        "mode": "expanded",
                        "weak_weight": 0.35,
                        "loss_type": "focal",
                        "gamma": 1.0,
                    },
                ]

                all_metric_rows = []
                all_ci_rows = []
                all_per_class = []
                all_per_lang = []
                run_root = Path(f"/content/wqf7007_task2_weak_expansion_{time.strftime('%Y%m%d_%H%M%S')}")
                run_root.mkdir(parents=True, exist_ok=True)

                for cfg in variants:
                    name = cfg["name"]
                    print(f"\n===== Training {name} =====")
                    random.seed(SEED)
                    np.random.seed(SEED)
                    torch.manual_seed(SEED)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(SEED)

                    train_df_variant = make_variant_train_df(cfg["mode"], cfg["weak_weight"])
                    print("train size:", len(train_df_variant))
                    print(train_df_variant.groupby(["source_group", LABEL_COL]).size())

                    train_ds = TopicDataset(train_df_variant)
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

                    trainer = WeightedTrainer(
                        model=model,
                        args=args,
                        train_dataset=train_ds,
                        eval_dataset=val_ds,
                        tokenizer=tokenizer,
                        compute_metrics=compute_metrics,
                        loss_type=cfg["loss_type"],
                        gamma=cfg["gamma"],
                        class_weights=class_weights,
                    )

                    trainer.train()

                    val_pred_df = predict_to_df(trainer, val_ds, gold_val)
                    test_pred_df = predict_to_df(trainer, test_ds, gold_test)

                    for split_name, pred_df in [("val", val_pred_df), ("test", test_pred_df)]:
                        all_metric_rows.append(metric_row(name, split_name, pred_df))
                        if split_name == "test":
                            for metric in ["accuracy", "macro_f1", "weighted_f1"]:
                                lo, hi = bootstrap_ci(pred_df, metric=metric, n_boot=1000, seed=SEED)
                                all_ci_rows.append({
                                    "model": name,
                                    "split": split_name,
                                    "metric": metric,
                                    "ci_low": lo,
                                    "ci_high": hi,
                                })

                    all_per_class.append(per_class_df(name, "val", val_pred_df))
                    all_per_class.append(per_class_df(name, "test", test_pred_df))
                    all_per_lang.append(per_lang_df(name, "val", val_pred_df))
                    all_per_lang.append(per_lang_df(name, "test", test_pred_df))

                    test_pred_df.to_csv(run_root / f"test_predictions_{name}.csv", index=False)

                    del trainer, model, train_ds
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                summary = pd.DataFrame(all_metric_rows)
                ci = pd.DataFrame(all_ci_rows)
                per_class = pd.concat(all_per_class, ignore_index=True)
                per_lang = pd.concat(all_per_lang, ignore_index=True)

                summary.to_csv(run_root / "weak_expansion_model_summary.csv", index=False)
                ci.to_csv(run_root / "weak_expansion_bootstrap_ci.csv", index=False)
                per_class.to_csv(run_root / "weak_expansion_per_class.csv", index=False)
                per_lang.to_csv(run_root / "weak_expansion_per_language.csv", index=False)

                val_summary = summary[summary["split"].eq("val")].sort_values(["macro_f1", "weighted_f1"], ascending=False)
                selected_model = val_summary.iloc[0]["model"]
                baseline_val = summary[(summary["model"].eq("gold_only_weighted_ce")) & (summary["split"].eq("val"))].iloc[0]
                baseline_test = summary[(summary["model"].eq("gold_only_weighted_ce")) & (summary["split"].eq("test"))].iloc[0]
                selected_val = summary[(summary["model"].eq(selected_model)) & (summary["split"].eq("val"))].iloc[0]
                selected_test = summary[(summary["model"].eq(selected_model)) & (summary["split"].eq("test"))].iloc[0]

                decision = {
                    "selection_metric": "validation_macro_f1",
                    "baseline_model": "gold_only_weighted_ce",
                    "selected_model": selected_model,
                    "baseline_val_macro_f1": float(baseline_val["macro_f1"]),
                    "selected_val_macro_f1": float(selected_val["macro_f1"]),
                    "baseline_test_macro_f1": float(baseline_test["macro_f1"]),
                    "selected_test_macro_f1": float(selected_test["macro_f1"]),
                    "selected_test_accuracy": float(selected_test["accuracy"]),
                    "selected_test_weighted_f1": float(selected_test["weighted_f1"]),
                    "interpretation_rule": "If selected_model is an expanded variant, report it as weak-label data expansion. If selected_model remains the baseline, report weak expansion as an ablation that did not improve validation macro-F1.",
                }
                (run_root / "weak_expansion_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

                report = f'''# WQF7007 Weak-Expansion Model Selection Report

Selection metric: validation macro-F1

Baseline model: gold_only_weighted_ce
Selected model: {selected_model}

Baseline validation macro-F1: {baseline_val["macro_f1"]:.4f}
Selected validation macro-F1: {selected_val["macro_f1"]:.4f}

Baseline test macro-F1: {baseline_test["macro_f1"]:.4f}
Selected test macro-F1: {selected_test["macro_f1"]:.4f}
Selected test accuracy: {selected_test["accuracy"]:.4f}
Selected test weighted-F1: {selected_test["weighted_f1"]:.4f}

Method:
The baseline and improved candidates all use the same XLM-R backbone.
The improvement axis is data-centric: weak-labelled complaint-topic examples are added to training with lower sample weights, while validation and test remain manually verified gold data.

Interpretation:
Do not claim improvement blindly. If the selected model is an expanded variant, it can be described as a weak-label expansion improvement selected on validation macro-F1. If the selected model is the baseline, the weak expansion should be reported as an ablation and the baseline should remain the final model.
'''
                (run_root / "WEAK_EXPANSION_REPORT.md").write_text(report, encoding="utf-8")

                zip_path = shutil.make_archive(str(run_root), "zip", root_dir=run_root)
                print("\n===== Summary =====")
                display(summary.sort_values(["split", "macro_f1"], ascending=[True, False]))
                print("Selected model:", selected_model)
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
    gold_dir = root / "data" / "complaint_gold_round2"
    needed = [
        "complaint_gold_neg_only_train.csv",
        "complaint_gold_neg_only_val.csv",
        "complaint_gold_neg_only_test.csv",
    ]
    for filename in needed:
        if not (gold_dir / filename).exists():
            raise FileNotFoundError(gold_dir / filename)

    bundle_dir = root / "colab_bundles" / "wqf7007_task2_weak_expansion_bundle"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    data_dir = bundle_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    for filename in needed:
        shutil.copy2(gold_dir / filename, data_dir / filename)

    weak_balanced = prepare_weak_training_file(root, data_dir / "weak_balanced_training.csv")

    notebook = build_notebook()
    (bundle_dir / "WQF7007_Task2_Weak_Expansion_Colab.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    distribution = weak_balanced["topic_label"].value_counts().to_dict()
    readme = dedent(
        f"""
        # WQF7007 Task 2 Weak-Expansion Bundle

        This bundle compares same-family XLM-R models:

        - Baseline: XLM-R trained on manually verified gold data only.
        - Improved candidates: XLM-R trained on gold data plus weak-labelled data with lower sample weights.

        The validation and test sets are unchanged and manually verified.

        ## Weak data policy

        Weak labels are used only for training, not for validation or testing.
        The weak file is class-capped and lower-weighted to reduce noise.

        Weak rows included: {len(weak_balanced)}
        Weak label distribution: {distribution}

        ## Use in Colab

        1. Upload and extract this zip.
        2. Open `WQF7007_Task2_Weak_Expansion_Colab.ipynb`.
        3. Runtime -> GPU -> Run all.
        4. Send back the generated `wqf7007_task2_weak_expansion_*.zip`.
        """
    ).strip()
    (bundle_dir / "README.txt").write_text(readme, encoding="utf-8")

    zip_path = Path(shutil.make_archive(str(bundle_dir), "zip", root_dir=bundle_dir))
    return zip_path


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    out = build_bundle(repo_root)
    print(f"Bundle ready: {out}")
