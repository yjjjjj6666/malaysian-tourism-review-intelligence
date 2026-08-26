from __future__ import annotations

import json
import shutil
import textwrap
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
PACK_DIR = RESULTS_DIR / "colab_mbert_experiment_pack_2026-04-19"
ZIP_PATH = RESULTS_DIR / "colab_mbert_experiment_pack_2026-04-19.zip"

DATA_FILES = [
    PROJECT_ROOT / "data" / "processed" / "train.csv",
    PROJECT_ROOT / "data" / "processed" / "val.csv",
    PROJECT_ROOT / "data" / "processed" / "test.csv",
    PROJECT_ROOT / "data" / "processed" / "train_language_balanced.csv",
]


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


def build_notebook() -> dict:
    cells: list[dict] = []
    cells.append(
        markdown_cell(
            textwrap.dedent(
                """
                # Colab GPU Pack: Multilingual mBERT Baseline vs Enhanced Training

                This notebook runs two experiments for the Malaysian tourism sentiment task:

                1. **Baseline**: plain review-level mBERT trained on `train.csv`
                2. **Enhanced**: mBERT trained on `train_language_balanced.csv` with slightly stronger neutral emphasis

                It saves:
                - model metrics
                - validation and test predictions
                - by-language summary
                - a final comparison figure

                Run the notebook with **Runtime -> Change runtime type -> GPU** and then **Run all**.
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                !pip -q install transformers accelerate scikit-learn pandas pyarrow matplotlib
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                import json
                import os
                import random
                from pathlib import Path

                import matplotlib.pyplot as plt
                import numpy as np
                import pandas as pd
                import torch
                from sklearn.metrics import accuracy_score, classification_report, f1_score
                from sklearn.utils.class_weight import compute_class_weight
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                    DataCollatorWithPadding,
                    EarlyStoppingCallback,
                    Trainer,
                    TrainingArguments,
                    set_seed,
                )

                print("torch version:", torch.__version__)
                print("cuda available:", torch.cuda.is_available())
                if torch.cuda.is_available():
                    print("gpu:", torch.cuda.get_device_name(0))
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                from google.colab import drive
                drive.mount('/content/drive', force_remount=True)
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                def find_pack_root():
                    candidates = []
                    for base in [Path('/content'), Path('/content/drive/MyDrive')]:
                        if not base.exists():
                            continue
                        for path in base.rglob('train.csv'):
                            parent = path.parent
                            needed = {
                                parent / 'train.csv',
                                parent / 'val.csv',
                                parent / 'test.csv',
                                parent / 'train_language_balanced.csv',
                            }
                            if all(item.exists() for item in needed):
                                candidates.append(parent)
                    candidates = sorted(set(candidates), key=lambda p: len(str(p)))
                    if not candidates:
                        raise FileNotFoundError('Could not find the pack folder with train.csv, val.csv, test.csv, and train_language_balanced.csv.')
                    return candidates[0]

                PACK_ROOT = find_pack_root()
                OUTPUT_DIR = PACK_ROOT / 'colab_outputs'
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

                print('PACK_ROOT =', PACK_ROOT)
                print('OUTPUT_DIR =', OUTPUT_DIR)
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                LABEL_ORDER = ['neg', 'neu', 'pos']
                LABEL_TO_ID = {label: idx for idx, label in enumerate(LABEL_ORDER)}
                ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}
                MODEL_NAME = 'bert-base-multilingual-cased'
                SEED = 42

                baseline_config = {
                    'run_name': 'mbert_baseline_plain',
                    'train_file': 'train.csv',
                    'neutral_weight_factor': 1.0,
                    'label_smoothing': 0.0,
                    'num_train_epochs': 3,
                    'learning_rate': 2e-5,
                    'train_batch_size': 8,
                    'eval_batch_size': 16,
                    'gradient_accumulation_steps': 2,
                    'max_length': 160,
                }

                enhanced_config = {
                    'run_name': 'mbert_enhanced_language_balanced',
                    'train_file': 'train_language_balanced.csv',
                    'neutral_weight_factor': 1.15,
                    'label_smoothing': 0.05,
                    'num_train_epochs': 3,
                    'learning_rate': 2e-5,
                    'train_batch_size': 8,
                    'eval_batch_size': 16,
                    'gradient_accumulation_steps': 2,
                    'max_length': 160,
                }

                print(json.dumps({'baseline': baseline_config, 'enhanced': enhanced_config}, indent=2))
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                def sanitize_split(df):
                    out = df.copy()
                    out = out.dropna(subset=['text', 'label']).reset_index(drop=True)
                    out['text'] = out['text'].astype(str).str.strip()
                    out = out[out['text'].str.len() > 0].reset_index(drop=True)
                    out['label'] = out['label'].astype(str).str.strip().str.lower()
                    out = out[out['label'].isin(LABEL_ORDER)].reset_index(drop=True)
                    out['label_id'] = out['label'].map(LABEL_TO_ID).astype(int)
                    out['final_lang'] = out.get('final_lang', pd.Series(['unknown'] * len(out))).fillna('unknown').astype(str)
                    return out

                train_df = sanitize_split(pd.read_csv(PACK_ROOT / baseline_config['train_file']))
                balanced_train_df = sanitize_split(pd.read_csv(PACK_ROOT / enhanced_config['train_file']))
                val_df = sanitize_split(pd.read_csv(PACK_ROOT / 'val.csv'))
                test_df = sanitize_split(pd.read_csv(PACK_ROOT / 'test.csv'))

                for name, df in [('train', train_df), ('train_language_balanced', balanced_train_df), ('val', val_df), ('test', test_df)]:
                    print('\\n###', name)
                    print('rows =', len(df))
                    print('label distribution =', df['label'].value_counts().to_dict())
                    print('language distribution =', df['final_lang'].value_counts().to_dict())
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                class TextClassificationDataset(torch.utils.data.Dataset):
                    def __init__(self, encodings, labels):
                        self.encodings = encodings
                        self.labels = labels

                    def __len__(self):
                        return len(self.labels)

                    def __getitem__(self, idx):
                        item = {key: torch.tensor(value[idx]) for key, value in self.encodings.items()}
                        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
                        return item


                class WeightedTrainer(Trainer):
                    def __init__(self, *args, class_weights=None, label_smoothing=0.0, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.class_weights = class_weights
                        self.label_smoothing = float(label_smoothing)

                    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                        labels = inputs.pop('labels')
                        outputs = model(**inputs)
                        logits = outputs.logits
                        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
                        loss_fct = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=self.label_smoothing)
                        loss = loss_fct(logits, labels.to(logits.device).long())
                        return (loss, outputs) if return_outputs else loss


                def encode_split(df, tokenizer, max_length):
                    encodings = tokenizer(
                        df['text'].tolist(),
                        truncation=True,
                        padding=False,
                        max_length=max_length,
                    )
                    return TextClassificationDataset(encodings, df['label_id'].tolist())


                def compute_metrics(eval_pred):
                    logits, labels = eval_pred
                    preds = np.argmax(logits, axis=-1)
                    return {
                        'accuracy': accuracy_score(labels, preds),
                        'macro_f1': f1_score(labels, preds, average='macro', zero_division=0),
                        'weighted_f1': f1_score(labels, preds, average='weighted', zero_division=0),
                    }


                def prediction_frame(source_df, prediction_output):
                    probs = torch.softmax(torch.tensor(prediction_output.predictions), dim=1).numpy()
                    pred_ids = probs.argmax(axis=1)
                    out = source_df.copy().reset_index(drop=True)
                    out['true_label'] = out['label'].astype(str)
                    out['pred_id'] = pred_ids
                    out['pred_label'] = [ID_TO_LABEL[int(pred)] for pred in pred_ids]
                    out['prob_neg'] = probs[:, 0]
                    out['prob_neu'] = probs[:, 1]
                    out['prob_pos'] = probs[:, 2]
                    out['confidence'] = probs.max(axis=1)
                    return out


                def metrics_payload(val_predictions, test_predictions):
                    val_report = classification_report(val_predictions['true_label'], val_predictions['pred_label'], labels=LABEL_ORDER, output_dict=True, zero_division=0)
                    test_report = classification_report(test_predictions['true_label'], test_predictions['pred_label'], labels=LABEL_ORDER, output_dict=True, zero_division=0)
                    return {
                        'validation_accuracy': float(accuracy_score(val_predictions['true_label'], val_predictions['pred_label'])),
                        'validation_macro_f1': float(f1_score(val_predictions['true_label'], val_predictions['pred_label'], average='macro', zero_division=0)),
                        'validation_weighted_f1': float(f1_score(val_predictions['true_label'], val_predictions['pred_label'], average='weighted', zero_division=0)),
                        'test_accuracy': float(accuracy_score(test_predictions['true_label'], test_predictions['pred_label'])),
                        'test_macro_f1': float(f1_score(test_predictions['true_label'], test_predictions['pred_label'], average='macro', zero_division=0)),
                        'test_weighted_f1': float(f1_score(test_predictions['true_label'], test_predictions['pred_label'], average='weighted', zero_division=0)),
                        'validation_report': val_report,
                        'test_report': test_report,
                    }


                def by_language_metrics(prediction_df, model_variant, split_name):
                    rows = []
                    for language, subset in prediction_df.groupby('final_lang', dropna=False):
                        if subset.empty:
                            continue
                        rows.append({
                            'Model_Variant': model_variant,
                            'Split': split_name,
                            'Language': str(language or 'unknown'),
                            'Support': int(len(subset)),
                            'Accuracy': float(accuracy_score(subset['true_label'], subset['pred_label'])),
                            'Macro_F1': float(f1_score(subset['true_label'], subset['pred_label'], average='macro', zero_division=0)),
                            'Weighted_F1': float(f1_score(subset['true_label'], subset['pred_label'], average='weighted', zero_division=0)),
                            'Neutral_F1': float(classification_report(subset['true_label'], subset['pred_label'], labels=LABEL_ORDER, output_dict=True, zero_division=0)['neu']['f1-score']),
                        })
                    return rows


                def train_one_run(config):
                    set_seed(SEED)
                    run_dir = OUTPUT_DIR / config['run_name']
                    run_dir.mkdir(parents=True, exist_ok=True)

                    train_source = sanitize_split(pd.read_csv(PACK_ROOT / config['train_file']))
                    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                    model = AutoModelForSequenceClassification.from_pretrained(
                        MODEL_NAME,
                        num_labels=3,
                        id2label=ID_TO_LABEL,
                        label2id=LABEL_TO_ID,
                    )

                    train_dataset = encode_split(train_source, tokenizer, config['max_length'])
                    val_dataset = encode_split(val_df, tokenizer, config['max_length'])
                    test_dataset = encode_split(test_df, tokenizer, config['max_length'])

                    class_weights = compute_class_weight(
                        class_weight='balanced',
                        classes=np.array([0, 1, 2]),
                        y=train_source['label_id'].to_numpy(),
                    )
                    class_weights = torch.tensor(class_weights, dtype=torch.float32)
                    class_weights[1] = class_weights[1] * config['neutral_weight_factor']

                    training_args = TrainingArguments(
                        output_dir=str(run_dir / 'checkpoints'),
                        eval_strategy='epoch',
                        save_strategy='epoch',
                        logging_strategy='steps',
                        logging_steps=100,
                        learning_rate=config['learning_rate'],
                        per_device_train_batch_size=config['train_batch_size'],
                        per_device_eval_batch_size=config['eval_batch_size'],
                        gradient_accumulation_steps=config['gradient_accumulation_steps'],
                        num_train_epochs=config['num_train_epochs'],
                        weight_decay=0.01,
                        load_best_model_at_end=True,
                        metric_for_best_model='macro_f1',
                        greater_is_better=True,
                        save_total_limit=2,
                        fp16=torch.cuda.is_available(),
                        report_to='none',
                        seed=SEED,
                    )

                    trainer = WeightedTrainer(
                        model=model,
                        args=training_args,
                        train_dataset=train_dataset,
                        eval_dataset=val_dataset,
                        processing_class=tokenizer,
                        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
                        compute_metrics=compute_metrics,
                        callbacks=[EarlyStoppingCallback(early_stopping_patience=1)],
                        class_weights=class_weights,
                        label_smoothing=config['label_smoothing'],
                    )

                    trainer.train()
                    trainer.save_model(str(run_dir / 'model'))
                    tokenizer.save_pretrained(str(run_dir / 'model'))

                    val_output = trainer.predict(val_dataset)
                    test_output = trainer.predict(test_dataset)
                    val_predictions = prediction_frame(val_df, val_output)
                    test_predictions = prediction_frame(test_df, test_output)
                    metrics = metrics_payload(val_predictions, test_predictions)

                    val_predictions.to_csv(run_dir / 'val_predictions.csv', index=False)
                    test_predictions.to_csv(run_dir / 'test_predictions.csv', index=False)
                    (run_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')

                    return {
                        'config': config,
                        'metrics': metrics,
                        'val_predictions': val_predictions,
                        'test_predictions': test_predictions,
                    }
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                baseline_result = train_one_run(baseline_config)
                enhanced_result = train_one_run(enhanced_config)
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                summary_rows = []
                by_language_rows = []
                for name, result in [('Baseline plain mBERT', baseline_result), ('Enhanced balanced mBERT', enhanced_result)]:
                    metrics = result['metrics']
                    summary_rows.append({
                        'Model_Variant': name,
                        'Val_Accuracy': metrics['validation_accuracy'],
                        'Val_Macro_F1': metrics['validation_macro_f1'],
                        'Val_Weighted_F1': metrics['validation_weighted_f1'],
                        'Val_Neutral_F1': metrics['validation_report']['neu']['f1-score'],
                        'Test_Accuracy': metrics['test_accuracy'],
                        'Test_Macro_F1': metrics['test_macro_f1'],
                        'Test_Weighted_F1': metrics['test_weighted_f1'],
                        'Test_Neutral_F1': metrics['test_report']['neu']['f1-score'],
                    })
                    by_language_rows.extend(by_language_metrics(result['val_predictions'], name, 'Validation'))
                    by_language_rows.extend(by_language_metrics(result['test_predictions'], name, 'Test'))

                summary_df = pd.DataFrame(summary_rows)
                by_language_df = pd.DataFrame(by_language_rows)
                summary_df.to_csv(OUTPUT_DIR / 'colab_mbert_baseline_vs_enhanced_summary.csv', index=False)
                by_language_df.to_csv(OUTPUT_DIR / 'colab_mbert_baseline_vs_enhanced_by_language.csv', index=False)
                print(summary_df.to_string(index=False))
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                fig, ax = plt.subplots(figsize=(10, 6))
                metrics = ['Test_Accuracy', 'Test_Macro_F1', 'Test_Neutral_F1']
                labels = ['Accuracy', 'Macro-F1', 'Neutral F1']
                x = np.arange(len(metrics))
                width = 0.32

                baseline_vals = [float(summary_df.loc[summary_df['Model_Variant'] == 'Baseline plain mBERT', col].iloc[0]) for col in metrics]
                enhanced_vals = [float(summary_df.loc[summary_df['Model_Variant'] == 'Enhanced balanced mBERT', col].iloc[0]) for col in metrics]

                ax.bar(x - width/2, baseline_vals, width=width, label='Baseline plain mBERT', color='#2563EB')
                ax.bar(x + width/2, enhanced_vals, width=width, label='Enhanced balanced mBERT', color='#059669')

                for xi, v in zip(x - width/2, baseline_vals):
                    ax.text(xi, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
                for xi, v in zip(x + width/2, enhanced_vals):
                    ax.text(xi, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)

                ax.set_xticks(x)
                ax.set_xticklabels(labels)
                ax.set_ylim(0, 1.02)
                ax.set_ylabel('Score')
                ax.set_title('Colab GPU: Baseline vs Enhanced mBERT')
                ax.legend(frameon=False)
                ax.grid(axis='y', linestyle='--', alpha=0.25)
                fig.tight_layout()
                fig.savefig(OUTPUT_DIR / 'colab_mbert_baseline_vs_enhanced.png', dpi=220, bbox_inches='tight')
                plt.show()
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                summary_md = OUTPUT_DIR / 'README_RESULTS.txt'
                summary_md.write_text(
                    '\\n'.join([
                        'Please send these files back to Codex after the run:',
                        '- colab_mbert_baseline_vs_enhanced_summary.csv',
                        '- colab_mbert_baseline_vs_enhanced_by_language.csv',
                        '- colab_mbert_baseline_vs_enhanced.png',
                        '- mbert_baseline_plain/metrics.json',
                        '- mbert_enhanced_language_balanced/metrics.json',
                        '- mbert_baseline_plain/test_predictions.csv',
                        '- mbert_enhanced_language_balanced/test_predictions.csv',
                    ]),
                    encoding='utf-8',
                )
                print('Outputs saved to', OUTPUT_DIR)
                print(summary_md.read_text(encoding='utf-8'))
                """
            ).strip()
        )
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_readme() -> str:
    return textwrap.dedent(
        """
        Colab GPU Pack: Multilingual mBERT Baseline vs Enhanced Training

        What this pack contains:
        - colab_mbert_baseline_vs_enhanced.ipynb
        - train.csv
        - val.csv
        - test.csv
        - train_language_balanced.csv

        What to do:
        1. Upload this entire pack to Google Drive or Colab.
        2. Open the notebook in Google Colab.
        3. Change runtime to GPU.
        4. Run all cells.
        5. After training finishes, send the following files back:
           - colab_outputs/colab_mbert_baseline_vs_enhanced_summary.csv
           - colab_outputs/colab_mbert_baseline_vs_enhanced_by_language.csv
           - colab_outputs/colab_mbert_baseline_vs_enhanced.png
           - colab_outputs/mbert_baseline_plain/metrics.json
           - colab_outputs/mbert_enhanced_language_balanced/metrics.json
           - colab_outputs/mbert_baseline_plain/test_predictions.csv
           - colab_outputs/mbert_enhanced_language_balanced/test_predictions.csv

        Notes:
        - The notebook will automatically search for the folder that contains all four CSV files.
        - The baseline run uses plain review-level mBERT trained on train.csv.
        - The enhanced run uses train_language_balanced.csv and a slightly stronger neutral emphasis.
        - The notebook saves every output into a folder named colab_outputs.
        """
    ).strip()


def main() -> None:
    if PACK_DIR.exists():
        shutil.rmtree(PACK_DIR)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    notebook = build_notebook()
    (PACK_DIR / "colab_mbert_baseline_vs_enhanced.ipynb").write_text(
        json.dumps(notebook, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (PACK_DIR / "README.txt").write_text(build_readme(), encoding="utf-8")

    for src in DATA_FILES:
        shutil.copy2(src, PACK_DIR / src.name)

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in PACK_DIR.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(PACK_DIR.parent))

    print(f"Pack directory created: {PACK_DIR}")
    print(f"Zip package created: {ZIP_PATH}")


if __name__ == "__main__":
    main()
