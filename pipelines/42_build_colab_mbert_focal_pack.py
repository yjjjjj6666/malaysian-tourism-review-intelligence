from __future__ import annotations

import json
import shutil
import textwrap
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
PACK_DIR = RESULTS_DIR / "colab_mbert_focal_pack_2026-04-19"
ZIP_PATH = RESULTS_DIR / "colab_mbert_focal_pack_2026-04-19.zip"

DATA_FILES = [
    PROJECT_ROOT / "data" / "processed" / "train.csv",
    PROJECT_ROOT / "data" / "processed" / "val.csv",
    PROJECT_ROOT / "data" / "processed" / "test.csv",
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
                # Colab GPU Pack: mBERT Focal-Loss Enhancement Study

                This notebook runs a stronger sentiment-layer study for the Malaysian tourism review task.

                It compares three variants under the same split:

                1. **Plain review-level mBERT**: weighted cross-entropy reference
                2. **Neutral-aware focal-loss mBERT**: focuses more on hard and minority cases
                3. **Language-tag + focal-loss mBERT**: combines explicit language cues with focal-loss training

                This is a training-level enhancement study, not just an inference trick.
                """
            ).strip()
        )
    )
    cells.append(code_cell("!pip -q install transformers accelerate scikit-learn pandas pyarrow matplotlib"))
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                import json
                from pathlib import Path

                import matplotlib.pyplot as plt
                import numpy as np
                import pandas as pd
                import torch
                import torch.nn.functional as F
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
                            }
                            if all(item.exists() for item in needed):
                                candidates.append(parent)
                    candidates = sorted(set(candidates), key=lambda p: len(str(p)))
                    if not candidates:
                        raise FileNotFoundError('Could not find the pack folder with train.csv, val.csv, and test.csv.')
                    return candidates[0]

                PACK_ROOT = find_pack_root()
                OUTPUT_DIR = PACK_ROOT / 'colab_outputs_focal'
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

                configs = [
                    {
                        'run_name': 'mbert_plain_reference',
                        'display_name': 'Plain review-level mBERT',
                        'prefix_mode': 'none',
                        'loss_mode': 'weighted_ce',
                        'neutral_weight_factor': 1.0,
                        'focal_gamma': 0.0,
                        'num_train_epochs': 3,
                        'learning_rate': 2e-5,
                        'train_batch_size': 4,
                        'eval_batch_size': 8,
                        'gradient_accumulation_steps': 4,
                        'max_length': 128,
                        'logging_steps': 50,
                    },
                    {
                        'run_name': 'mbert_focal_neutral',
                        'display_name': 'Neutral-aware focal-loss mBERT',
                        'prefix_mode': 'none',
                        'loss_mode': 'focal',
                        'neutral_weight_factor': 1.25,
                        'focal_gamma': 2.0,
                        'num_train_epochs': 3,
                        'learning_rate': 2e-5,
                        'train_batch_size': 4,
                        'eval_batch_size': 8,
                        'gradient_accumulation_steps': 4,
                        'max_length': 128,
                        'logging_steps': 50,
                    },
                    {
                        'run_name': 'mbert_langtag_focal_neutral',
                        'display_name': 'Language-tag + focal-loss mBERT',
                        'prefix_mode': 'langtag',
                        'loss_mode': 'focal',
                        'neutral_weight_factor': 1.25,
                        'focal_gamma': 2.0,
                        'num_train_epochs': 3,
                        'learning_rate': 2e-5,
                        'train_batch_size': 4,
                        'eval_batch_size': 8,
                        'gradient_accumulation_steps': 4,
                        'max_length': 128,
                        'logging_steps': 50,
                    },
                ]

                print(json.dumps(configs, indent=2))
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

                train_df = sanitize_split(pd.read_csv(PACK_ROOT / 'train.csv'))
                val_df = sanitize_split(pd.read_csv(PACK_ROOT / 'val.csv'))
                test_df = sanitize_split(pd.read_csv(PACK_ROOT / 'test.csv'))

                for name, df in [('train', train_df), ('val', val_df), ('test', test_df)]:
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
                def add_lang_prefix(df, mode):
                    if mode == 'none':
                        return df.copy()
                    out = df.copy()
                    out['prefixed_text'] = out.apply(
                        lambda row: f"[lang={str(row['final_lang']).strip().lower()}] {row['text']}",
                        axis=1,
                    )
                    return out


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


                class FlexibleTrainer(Trainer):
                    def __init__(self, *args, class_weights=None, loss_mode='weighted_ce', focal_gamma=2.0, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.class_weights = class_weights
                        self.loss_mode = loss_mode
                        self.focal_gamma = float(focal_gamma)

                    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                        labels = inputs.pop('labels')
                        outputs = model(**inputs)
                        logits = outputs.logits
                        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None

                        if self.loss_mode == 'focal':
                            ce_loss = F.cross_entropy(logits, labels.to(logits.device).long(), weight=weight, reduction='none')
                            pt = torch.exp(-ce_loss)
                            loss = ((1 - pt) ** self.focal_gamma * ce_loss).mean()
                        else:
                            loss = F.cross_entropy(logits, labels.to(logits.device).long(), weight=weight)

                        return (loss, outputs) if return_outputs else loss


                def encode_split(df, tokenizer, max_length):
                    text_col = 'prefixed_text' if 'prefixed_text' in df.columns else 'text'
                    encodings = tokenizer(
                        df[text_col].tolist(),
                        truncation=True,
                        padding=False,
                        max_length=max_length,
                    )
                    return TextClassificationDataset(encodings=encodings, labels=df['label_id'].tolist())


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
                    output = source_df.copy().reset_index(drop=True)
                    output['true_label'] = output['label'].astype(str)
                    output['pred_label'] = [ID_TO_LABEL[int(pred_id)] for pred_id in pred_ids]
                    output['pred_id'] = pred_ids
                    output['prob_neg'] = probs[:, 0]
                    output['prob_neu'] = probs[:, 1]
                    output['prob_pos'] = probs[:, 2]
                    output['confidence'] = probs.max(axis=1)
                    return output


                def metrics_payload(val_predictions, test_predictions):
                    return {
                        'validation_accuracy': accuracy_score(val_predictions['true_label'], val_predictions['pred_label']),
                        'validation_macro_f1': f1_score(val_predictions['true_label'], val_predictions['pred_label'], average='macro', zero_division=0),
                        'validation_weighted_f1': f1_score(val_predictions['true_label'], val_predictions['pred_label'], average='weighted', zero_division=0),
                        'test_accuracy': accuracy_score(test_predictions['true_label'], test_predictions['pred_label']),
                        'test_macro_f1': f1_score(test_predictions['true_label'], test_predictions['pred_label'], average='macro', zero_division=0),
                        'test_weighted_f1': f1_score(test_predictions['true_label'], test_predictions['pred_label'], average='weighted', zero_division=0),
                        'validation_report': classification_report(val_predictions['true_label'], val_predictions['pred_label'], labels=LABEL_ORDER, output_dict=True, zero_division=0),
                        'test_report': classification_report(test_predictions['true_label'], test_predictions['pred_label'], labels=LABEL_ORDER, output_dict=True, zero_division=0),
                    }


                def by_language_metrics(pred_df, model_name, split_name):
                    rows = []
                    for lang, lang_df in pred_df.groupby('final_lang', dropna=False):
                        rows.append({
                            'Model_Variant': model_name,
                            'Split': split_name,
                            'Language': str(lang),
                            'Support': len(lang_df),
                            'Accuracy': accuracy_score(lang_df['true_label'], lang_df['pred_label']),
                            'Macro_F1': f1_score(lang_df['true_label'], lang_df['pred_label'], average='macro', zero_division=0),
                            'Weighted_F1': f1_score(lang_df['true_label'], lang_df['pred_label'], average='weighted', zero_division=0),
                            'Neutral_F1': classification_report(
                                lang_df['true_label'],
                                lang_df['pred_label'],
                                labels=LABEL_ORDER,
                                output_dict=True,
                                zero_division=0,
                            ).get('neu', {}).get('f1-score', 0.0),
                        })
                    return rows
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                def train_one_run(config):
                    run_dir = OUTPUT_DIR / config['run_name']
                    run_dir.mkdir(parents=True, exist_ok=True)

                    set_seed(SEED)
                    train_source = add_lang_prefix(train_df, config['prefix_mode'])
                    val_source = add_lang_prefix(val_df, config['prefix_mode'])
                    test_source = add_lang_prefix(test_df, config['prefix_mode'])

                    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                    model = AutoModelForSequenceClassification.from_pretrained(
                        MODEL_NAME,
                        num_labels=3,
                        id2label=ID_TO_LABEL,
                        label2id=LABEL_TO_ID,
                    )

                    train_dataset = encode_split(train_source, tokenizer, config['max_length'])
                    val_dataset = encode_split(val_source, tokenizer, config['max_length'])
                    test_dataset = encode_split(test_source, tokenizer, config['max_length'])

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
                        logging_steps=config['logging_steps'],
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
                        eval_accumulation_steps=4,
                    )

                    trainer = FlexibleTrainer(
                        model=model,
                        args=training_args,
                        train_dataset=train_dataset,
                        eval_dataset=val_dataset,
                        processing_class=tokenizer,
                        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
                        compute_metrics=compute_metrics,
                        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
                        class_weights=class_weights,
                        loss_mode=config['loss_mode'],
                        focal_gamma=config['focal_gamma'],
                    )

                    trainer.train()
                    trainer.save_model(str(run_dir / 'model'))
                    tokenizer.save_pretrained(str(run_dir / 'model'))

                    val_output = trainer.predict(val_dataset)
                    test_output = trainer.predict(test_dataset)
                    val_predictions = prediction_frame(val_source, val_output)
                    test_predictions = prediction_frame(test_source, test_output)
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
                results = []
                for config in configs:
                    print('\\n=== Running', config['display_name'], '===')
                    results.append(train_one_run(config))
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
                for result in results:
                    name = result['config']['display_name']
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
                summary_df.to_csv(OUTPUT_DIR / 'colab_mbert_focal_study_summary.csv', index=False)
                by_language_df.to_csv(OUTPUT_DIR / 'colab_mbert_focal_study_by_language.csv', index=False)
                print(summary_df.to_string(index=False))
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                fig, ax = plt.subplots(figsize=(11, 6))
                metrics = ['Test_Accuracy', 'Test_Macro_F1', 'Test_Neutral_F1']
                labels = ['Accuracy', 'Macro-F1', 'Neutral F1']
                x = np.arange(len(metrics))
                width = 0.24
                colors = ['#2563EB', '#D97706', '#059669']

                for idx, (_, row) in enumerate(summary_df.iterrows()):
                    vals = [float(row[col]) for col in metrics]
                    xpos = x + (idx - 1) * width
                    ax.bar(xpos, vals, width=width, label=row['Model_Variant'], color=colors[idx])
                    for xi, v in zip(xpos, vals):
                        ax.text(xi, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=8)

                ax.set_xticks(x)
                ax.set_xticklabels(labels)
                ax.set_ylim(0, 1.02)
                ax.set_ylabel('Score')
                ax.set_title('Colab GPU: mBERT Focal-Loss Enhancement Study')
                ax.legend(frameon=False)
                ax.grid(axis='y', linestyle='--', alpha=0.25)
                fig.tight_layout()
                fig.savefig(OUTPUT_DIR / 'colab_mbert_focal_study.png', dpi=220, bbox_inches='tight')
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
                        '- colab_outputs_focal/colab_mbert_focal_study_summary.csv',
                        '- colab_outputs_focal/colab_mbert_focal_study_by_language.csv',
                        '- colab_outputs_focal/colab_mbert_focal_study.png',
                        '- colab_outputs_focal/mbert_plain_reference/metrics.json',
                        '- colab_outputs_focal/mbert_focal_neutral/metrics.json',
                        '- colab_outputs_focal/mbert_langtag_focal_neutral/metrics.json',
                        '- colab_outputs_focal/mbert_plain_reference/test_predictions.csv',
                        '- colab_outputs_focal/mbert_focal_neutral/test_predictions.csv',
                        '- colab_outputs_focal/mbert_langtag_focal_neutral/test_predictions.csv',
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
        Colab GPU Pack: mBERT Focal-Loss Enhancement Study

        What this pack contains:
        - colab_mbert_focal_study.ipynb
        - train.csv
        - val.csv
        - test.csv

        What this study tests:
        1. Plain review-level mBERT
        2. Neutral-aware focal-loss mBERT
        3. Language-tag + focal-loss mBERT

        Why this pack exists:
        - The thesis now needs a stronger sentiment-layer research contribution.
        - The previous aggressive balancing run weakened performance.
        - This new study tests a more standard research direction: focal loss and multilingual language-tag cues.

        What to do:
        1. Upload this entire pack to Google Drive or Colab.
        2. Open the notebook in Google Colab.
        3. Change runtime to GPU.
        4. Run all cells.
        5. After training finishes, send these files back:
           - colab_outputs_focal/colab_mbert_focal_study_summary.csv
           - colab_outputs_focal/colab_mbert_focal_study_by_language.csv
           - colab_outputs_focal/colab_mbert_focal_study.png
           - colab_outputs_focal/mbert_plain_reference/metrics.json
           - colab_outputs_focal/mbert_focal_neutral/metrics.json
           - colab_outputs_focal/mbert_langtag_focal_neutral/metrics.json
           - colab_outputs_focal/mbert_plain_reference/test_predictions.csv
           - colab_outputs_focal/mbert_focal_neutral/test_predictions.csv
           - colab_outputs_focal/mbert_langtag_focal_neutral/test_predictions.csv
        """
    ).strip()


def main() -> None:
    if PACK_DIR.exists():
        shutil.rmtree(PACK_DIR)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    notebook = build_notebook()
    (PACK_DIR / "colab_mbert_focal_study.ipynb").write_text(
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
