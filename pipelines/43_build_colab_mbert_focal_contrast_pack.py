from __future__ import annotations

import json
import shutil
import textwrap
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
PACK_DIR = RESULTS_DIR / "colab_mbert_focal_contrast_pack_2026-04-19"
ZIP_PATH = RESULTS_DIR / "colab_mbert_focal_contrast_pack_2026-04-19.zip"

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
                # Colab GPU Pack: mBERT Focal + Contrast Enhancement Study

                This notebook tests whether the strongest training-level idea and the strongest
                inference-level idea become better when combined.

                It compares:
                1. Plain review-level mBERT
                2. Plain contrast-aware blended mBERT
                3. Neutral-aware focal-loss review-level mBERT
                4. Neutral-aware focal-loss + contrast-aware blended mBERT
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
                import re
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
    cells.append(code_cell("from google.colab import drive\ndrive.mount('/content/drive', force_remount=True)"))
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
                            needed = {parent / 'train.csv', parent / 'val.csv', parent / 'test.csv'}
                            if all(item.exists() for item in needed):
                                candidates.append(parent)
                    candidates = sorted(set(candidates), key=lambda p: len(str(p)))
                    if not candidates:
                        raise FileNotFoundError('Could not find the pack folder with train.csv, val.csv, and test.csv.')
                    return candidates[0]

                PACK_ROOT = find_pack_root()
                OUTPUT_DIR = PACK_ROOT / 'colab_outputs_focal_contrast'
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
                BLEND_ALPHA = 0.6

                TRAIN_CONFIGS = [
                    {'run_name': 'mbert_plain_reference', 'display_name': 'Plain review-level mBERT', 'loss_mode': 'weighted_ce', 'neutral_weight_factor': 1.0, 'focal_gamma': 0.0},
                    {'run_name': 'mbert_focal_neutral', 'display_name': 'Neutral-aware focal-loss mBERT', 'loss_mode': 'focal', 'neutral_weight_factor': 1.25, 'focal_gamma': 2.0},
                ]

                BASE_ARGS = {
                    'num_train_epochs': 3,
                    'learning_rate': 2e-5,
                    'train_batch_size': 4,
                    'eval_batch_size': 8,
                    'gradient_accumulation_steps': 4,
                    'max_length': 128,
                    'logging_steps': 50,
                }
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
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                CONTRAST_TERMS = (' but ', ' however ', ' though ', ' although ', ' yet ', ' nevertheless ', ' tetapi ', ' tapi ', ' namun ', ' walaupun ', '但是', '可是', '不过', '然而')
                CONTRASTIVE_CONNECTOR_RE = re.compile(r'(?i)\\b(?:but|however|though|although|yet|nevertheless|tetapi|tapi|namun|walaupun)\\b|但是|可是|不过|然而')

                def has_contrastive_cue(text):
                    normalized = f" {str(text or '').lower()} "
                    return any(term in normalized for term in CONTRAST_TERMS)

                def split_weighted_clauses(text):
                    marked = CONTRASTIVE_CONNECTOR_RE.sub(' __CONTRAST__ ', str(text))
                    parts = re.split(r'(__CONTRAST__|[.!?;,，。！？；]+)', marked)
                    clauses = []
                    next_weight = 1.0
                    for part in parts:
                        token = part.strip()
                        if not token:
                            continue
                        if token == '__CONTRAST__':
                            next_weight = 1.8
                            continue
                        if re.fullmatch(r'[.!?;,，。！？；]+', token):
                            next_weight = 1.0
                            continue
                        clauses.append((token, next_weight))
                        next_weight = 1.0
                    return clauses or [(str(text), 1.0)]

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

                def encode_texts(texts, labels, tokenizer, max_length):
                    encodings = tokenizer(texts, truncation=True, padding=False, max_length=max_length)
                    return TextClassificationDataset(encodings=encodings, labels=labels)

                def compute_metrics(eval_pred):
                    logits, labels = eval_pred
                    preds = np.argmax(logits, axis=-1)
                    return {'accuracy': accuracy_score(labels, preds), 'macro_f1': f1_score(labels, preds, average='macro', zero_division=0), 'weighted_f1': f1_score(labels, preds, average='weighted', zero_division=0)}
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                def predict_probabilities(texts, tokenizer, model, max_length=128, batch_size=16):
                    outputs = []
                    for start in range(0, len(texts), batch_size):
                        batch = texts[start:start + batch_size]
                        encoded = tokenizer(batch, truncation=True, padding=True, max_length=max_length, return_tensors='pt')
                        encoded = {k: v.to(model.device) for k, v in encoded.items()}
                        with torch.no_grad():
                            logits = model(**encoded).logits
                            probs = torch.softmax(logits, dim=-1).cpu().numpy()
                        outputs.append(probs)
                    return np.vstack(outputs)

                def review_prediction_frame(source_df, tokenizer, model, max_length=128):
                    probs = predict_probabilities(source_df['text'].tolist(), tokenizer, model, max_length=max_length)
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

                def clause_prediction_frame(source_df, tokenizer, model, max_length=128):
                    rows = []
                    for _, row in source_df.iterrows():
                        text = str(row['text'])
                        clauses = split_weighted_clauses(text)
                        clause_texts = []
                        clause_weights = []
                        for clause_text, base_weight in clauses:
                            stripped = clause_text.strip()
                            if not stripped:
                                continue
                            token_count = max(1, len(stripped.split()))
                            length_weight = min(1.35, 0.75 + token_count / 20.0)
                            clause_texts.append(stripped)
                            clause_weights.append(round(base_weight * length_weight, 3))
                        if not clause_texts:
                            clause_texts = [text]
                            clause_weights = [1.0]
                        probs = predict_probabilities(clause_texts, tokenizer, model, max_length=max_length)
                        weighted = probs.copy()
                        for idx, weight in enumerate(clause_weights):
                            weighted[idx] = weighted[idx] * weight
                        aggregate = weighted.sum(axis=0) / max(sum(clause_weights), 1e-9)
                        pred_id = int(aggregate.argmax())
                        rows.append({'text': text, 'label': row['label'], 'final_lang': row['final_lang'], 'true_label': row['label'], 'pred_label': ID_TO_LABEL[pred_id], 'pred_id': pred_id, 'prob_neg': float(aggregate[0]), 'prob_neu': float(aggregate[1]), 'prob_pos': float(aggregate[2]), 'confidence': float(np.max(aggregate))})
                    return pd.DataFrame(rows)

                def contrast_blend_frame(review_df, clause_df, blend_alpha=0.6):
                    merged = review_df[['text', 'label', 'final_lang', 'true_label', 'prob_neg', 'prob_neu', 'prob_pos']].copy()
                    merged = merged.rename(columns={'prob_neg': 'review_prob_neg', 'prob_neu': 'review_prob_neu', 'prob_pos': 'review_prob_pos'})
                    merged['clause_prob_neg'] = clause_df['prob_neg'].to_numpy()
                    merged['clause_prob_neu'] = clause_df['prob_neu'].to_numpy()
                    merged['clause_prob_pos'] = clause_df['prob_pos'].to_numpy()
                    merged['contrastive_blend_applied'] = merged['text'].map(has_contrastive_cue)
                    final_probs = []
                    for _, row in merged.iterrows():
                        review_probs = np.array([row['review_prob_neg'], row['review_prob_neu'], row['review_prob_pos']], dtype=float)
                        clause_probs = np.array([row['clause_prob_neg'], row['clause_prob_neu'], row['clause_prob_pos']], dtype=float)
                        probs = blend_alpha * review_probs + (1 - blend_alpha) * clause_probs if row['contrastive_blend_applied'] else review_probs
                        final_probs.append(probs)
                    final_probs = np.vstack(final_probs)
                    pred_ids = final_probs.argmax(axis=1)
                    merged['pred_id'] = pred_ids
                    merged['pred_label'] = [ID_TO_LABEL[int(pred_id)] for pred_id in pred_ids]
                    merged['prob_neg'] = final_probs[:, 0]
                    merged['prob_neu'] = final_probs[:, 1]
                    merged['prob_pos'] = final_probs[:, 2]
                    merged['confidence'] = final_probs.max(axis=1)
                    return merged[['text', 'label', 'final_lang', 'true_label', 'pred_label', 'pred_id', 'prob_neg', 'prob_neu', 'prob_pos', 'confidence', 'contrastive_blend_applied']]

                def metrics_payload(pred_df):
                    return {'accuracy': accuracy_score(pred_df['true_label'], pred_df['pred_label']), 'macro_f1': f1_score(pred_df['true_label'], pred_df['pred_label'], average='macro', zero_division=0), 'weighted_f1': f1_score(pred_df['true_label'], pred_df['pred_label'], average='weighted', zero_division=0), 'report': classification_report(pred_df['true_label'], pred_df['pred_label'], labels=LABEL_ORDER, output_dict=True, zero_division=0)}

                def by_language_metrics(pred_df, model_name, split_name):
                    rows = []
                    for lang, lang_df in pred_df.groupby('final_lang', dropna=False):
                        rows.append({'Model_Variant': model_name, 'Split': split_name, 'Language': str(lang), 'Support': len(lang_df), 'Accuracy': accuracy_score(lang_df['true_label'], lang_df['pred_label']), 'Macro_F1': f1_score(lang_df['true_label'], lang_df['pred_label'], average='macro', zero_division=0), 'Weighted_F1': f1_score(lang_df['true_label'], lang_df['pred_label'], average='weighted', zero_division=0), 'Neutral_F1': classification_report(lang_df['true_label'], lang_df['pred_label'], labels=LABEL_ORDER, output_dict=True, zero_division=0).get('neu', {}).get('f1-score', 0.0)})
                    return rows
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                def train_backbone(config):
                    run_dir = OUTPUT_DIR / config['run_name']
                    run_dir.mkdir(parents=True, exist_ok=True)
                    set_seed(SEED)
                    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3, id2label=ID_TO_LABEL, label2id=LABEL_TO_ID)
                    train_dataset = encode_texts(train_df['text'].tolist(), train_df['label_id'].tolist(), tokenizer, BASE_ARGS['max_length'])
                    val_dataset = encode_texts(val_df['text'].tolist(), val_df['label_id'].tolist(), tokenizer, BASE_ARGS['max_length'])
                    class_weights = compute_class_weight(class_weight='balanced', classes=np.array([0, 1, 2]), y=train_df['label_id'].to_numpy())
                    class_weights = torch.tensor(class_weights, dtype=torch.float32)
                    class_weights[1] = class_weights[1] * config['neutral_weight_factor']
                    training_args = TrainingArguments(output_dir=str(run_dir / 'checkpoints'), eval_strategy='epoch', save_strategy='epoch', logging_strategy='steps', logging_steps=BASE_ARGS['logging_steps'], learning_rate=BASE_ARGS['learning_rate'], per_device_train_batch_size=BASE_ARGS['train_batch_size'], per_device_eval_batch_size=BASE_ARGS['eval_batch_size'], gradient_accumulation_steps=BASE_ARGS['gradient_accumulation_steps'], num_train_epochs=BASE_ARGS['num_train_epochs'], weight_decay=0.01, load_best_model_at_end=True, metric_for_best_model='macro_f1', greater_is_better=True, save_total_limit=2, fp16=torch.cuda.is_available(), report_to='none', seed=SEED, eval_accumulation_steps=4)
                    trainer = FlexibleTrainer(model=model, args=training_args, train_dataset=train_dataset, eval_dataset=val_dataset, processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer=tokenizer), compute_metrics=compute_metrics, callbacks=[EarlyStoppingCallback(early_stopping_patience=2)], class_weights=class_weights, loss_mode=config['loss_mode'], focal_gamma=config['focal_gamma'])
                    trainer.train()
                    trainer.save_model(str(run_dir / 'model'))
                    tokenizer.save_pretrained(str(run_dir / 'model'))
                    model = trainer.model
                    model.eval()
                    val_review = review_prediction_frame(val_df, tokenizer, model, max_length=BASE_ARGS['max_length'])
                    test_review = review_prediction_frame(test_df, tokenizer, model, max_length=BASE_ARGS['max_length'])
                    val_clause = clause_prediction_frame(val_df, tokenizer, model, max_length=BASE_ARGS['max_length'])
                    test_clause = clause_prediction_frame(test_df, tokenizer, model, max_length=BASE_ARGS['max_length'])
                    val_contrast = contrast_blend_frame(val_review, val_clause, blend_alpha=BLEND_ALPHA)
                    test_contrast = contrast_blend_frame(test_review, test_clause, blend_alpha=BLEND_ALPHA)
                    val_review.to_csv(run_dir / 'val_review_predictions.csv', index=False)
                    test_review.to_csv(run_dir / 'test_review_predictions.csv', index=False)
                    val_contrast.to_csv(run_dir / 'val_contrast_predictions.csv', index=False)
                    test_contrast.to_csv(run_dir / 'test_contrast_predictions.csv', index=False)
                    review_metrics = {'validation': metrics_payload(val_review), 'test': metrics_payload(test_review)}
                    contrast_metrics = {'validation': metrics_payload(val_contrast), 'test': metrics_payload(test_contrast)}
                    (run_dir / 'review_metrics.json').write_text(json.dumps(review_metrics, indent=2), encoding='utf-8')
                    (run_dir / 'contrast_metrics.json').write_text(json.dumps(contrast_metrics, indent=2), encoding='utf-8')
                    return {'config': config, 'val_review': val_review, 'test_review': test_review, 'val_contrast': val_contrast, 'test_contrast': test_contrast, 'review_metrics': review_metrics, 'contrast_metrics': contrast_metrics}
                """
            ).strip()
        )
    )
    cells.append(code_cell("results = [train_backbone(cfg) for cfg in TRAIN_CONFIGS]"))
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                summary_rows = []
                by_language_rows = []
                for result in results:
                    name = result['config']['display_name']
                    rv = result['review_metrics']['validation']
                    rt = result['review_metrics']['test']
                    cv = result['contrast_metrics']['validation']
                    ct = result['contrast_metrics']['test']
                    summary_rows.append({'Model_Variant': f'{name} (review-level)', 'Val_Accuracy': rv['accuracy'], 'Val_Macro_F1': rv['macro_f1'], 'Val_Weighted_F1': rv['weighted_f1'], 'Val_Neutral_F1': rv['report']['neu']['f1-score'], 'Test_Accuracy': rt['accuracy'], 'Test_Macro_F1': rt['macro_f1'], 'Test_Weighted_F1': rt['weighted_f1'], 'Test_Neutral_F1': rt['report']['neu']['f1-score']})
                    summary_rows.append({'Model_Variant': f'{name} + contrast-aware blend', 'Val_Accuracy': cv['accuracy'], 'Val_Macro_F1': cv['macro_f1'], 'Val_Weighted_F1': cv['weighted_f1'], 'Val_Neutral_F1': cv['report']['neu']['f1-score'], 'Test_Accuracy': ct['accuracy'], 'Test_Macro_F1': ct['macro_f1'], 'Test_Weighted_F1': ct['weighted_f1'], 'Test_Neutral_F1': ct['report']['neu']['f1-score']})
                    by_language_rows.extend(by_language_metrics(result['test_review'], f'{name} (review-level)', 'Test'))
                    by_language_rows.extend(by_language_metrics(result['test_contrast'], f'{name} + contrast-aware blend', 'Test'))
                summary_df = pd.DataFrame(summary_rows)
                by_language_df = pd.DataFrame(by_language_rows)
                summary_df.to_csv(OUTPUT_DIR / 'colab_mbert_focal_contrast_summary.csv', index=False)
                by_language_df.to_csv(OUTPUT_DIR / 'colab_mbert_focal_contrast_by_language.csv', index=False)
                print(summary_df.to_string(index=False))
                """
            ).strip()
        )
    )
    cells.append(
        code_cell(
            textwrap.dedent(
                """
                fig, ax = plt.subplots(figsize=(12, 6))
                metrics = ['Test_Accuracy', 'Test_Macro_F1', 'Test_Neutral_F1']
                labels = ['Accuracy', 'Macro-F1', 'Neutral F1']
                x = np.arange(len(metrics))
                width = 0.18
                colors = ['#2563EB', '#60A5FA', '#D97706', '#F59E0B']
                for idx, (_, row) in enumerate(summary_df.iterrows()):
                    vals = [float(row[col]) for col in metrics]
                    xpos = x + (idx - 1.5) * width
                    ax.bar(xpos, vals, width=width, label=row['Model_Variant'], color=colors[idx])
                    for xi, v in zip(xpos, vals):
                        ax.text(xi, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=7)
                ax.set_xticks(x)
                ax.set_xticklabels(labels)
                ax.set_ylim(0, 1.02)
                ax.set_ylabel('Score')
                ax.set_title('Colab GPU: mBERT Focal + Contrast Study')
                ax.legend(frameon=False, fontsize=8)
                ax.grid(axis='y', linestyle='--', alpha=0.25)
                fig.tight_layout()
                fig.savefig(OUTPUT_DIR / 'colab_mbert_focal_contrast.png', dpi=220, bbox_inches='tight')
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
                        '- colab_outputs_focal_contrast/colab_mbert_focal_contrast_summary.csv',
                        '- colab_outputs_focal_contrast/colab_mbert_focal_contrast_by_language.csv',
                        '- colab_outputs_focal_contrast/colab_mbert_focal_contrast.png',
                        '- colab_outputs_focal_contrast/mbert_plain_reference/review_metrics.json',
                        '- colab_outputs_focal_contrast/mbert_plain_reference/contrast_metrics.json',
                        '- colab_outputs_focal_contrast/mbert_focal_neutral/review_metrics.json',
                        '- colab_outputs_focal_contrast/mbert_focal_neutral/contrast_metrics.json',
                        '- colab_outputs_focal_contrast/mbert_plain_reference/test_review_predictions.csv',
                        '- colab_outputs_focal_contrast/mbert_plain_reference/test_contrast_predictions.csv',
                        '- colab_outputs_focal_contrast/mbert_focal_neutral/test_review_predictions.csv',
                        '- colab_outputs_focal_contrast/mbert_focal_neutral/test_contrast_predictions.csv',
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
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_readme() -> str:
    return textwrap.dedent(
        """
        Colab GPU Pack: mBERT Focal + Contrast Enhancement Study

        This study compares:
        1. Plain review-level mBERT
        2. Plain contrast-aware blended mBERT
        3. Neutral-aware focal-loss review-level mBERT
        4. Neutral-aware focal-loss + contrast-aware blended mBERT

        After the run, send these files back:
        - colab_outputs_focal_contrast/colab_mbert_focal_contrast_summary.csv
        - colab_outputs_focal_contrast/colab_mbert_focal_contrast_by_language.csv
        - colab_outputs_focal_contrast/colab_mbert_focal_contrast.png
        - colab_outputs_focal_contrast/mbert_plain_reference/review_metrics.json
        - colab_outputs_focal_contrast/mbert_plain_reference/contrast_metrics.json
        - colab_outputs_focal_contrast/mbert_focal_neutral/review_metrics.json
        - colab_outputs_focal_contrast/mbert_focal_neutral/contrast_metrics.json
        - colab_outputs_focal_contrast/mbert_plain_reference/test_review_predictions.csv
        - colab_outputs_focal_contrast/mbert_plain_reference/test_contrast_predictions.csv
        - colab_outputs_focal_contrast/mbert_focal_neutral/test_review_predictions.csv
        - colab_outputs_focal_contrast/mbert_focal_neutral/test_contrast_predictions.csv
        """
    ).strip()


def main() -> None:
    if PACK_DIR.exists():
        shutil.rmtree(PACK_DIR)
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    (PACK_DIR / "colab_mbert_focal_contrast_study.ipynb").write_text(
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
