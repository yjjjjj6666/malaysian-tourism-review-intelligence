"""
Build a self-contained Colab notebook + data zip for Round-4 complaint-topic training.

The notebook runs:

1. mBERT baseline
2. XLM-R baseline
3. XLM-R + focal loss variant

All neural models report bootstrap 1000-resample 95% CIs for overall,
per-language and per-class F1.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "complaint_gold_round4"
OUT_DIR = ROOT / "colab_bundles" / "complaint_topic_round4"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def write_data_zip() -> Path:
    zip_path = OUT_DIR / "complaint_topic_round4_data.zip"
    files = {
        "data/train.csv": DATA_DIR / "complaint_gold_neg_only_train.csv",
        "data/val.csv": DATA_DIR / "complaint_gold_neg_only_val.csv",
        "data/test.csv": DATA_DIR / "complaint_gold_neg_only_test.csv",
        "data/natural_audit.csv": DATA_DIR / "complaint_gold_natural_audit_neg_only.csv",
        "data/SUMMARY.md": DATA_DIR / "SUMMARY.md",
    }
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, src in files.items():
            zf.write(src, arc)
    return zip_path


def nb_cell(source: str, cell_type: str = "code") -> dict:
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": [line + "\n" for line in source.strip("\n").splitlines()],
        "outputs": [],
        "execution_count": None,
    }


INSTALL = r"""
!pip -q install "transformers==4.44.2" "accelerate==0.33.0" "scikit-learn==1.5.1" "pandas==2.2.2" "numpy==1.26.4" "tqdm"
"""

INSTALL_VISIBLE = r"""
# Cell 1: visible dependency setup. It may take several minutes on first run.
import os, sys, subprocess
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError

MARKER = Path('/content/.complaint_topic_deps_ready')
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
    print('Installing pinned dependencies. This is the slow part; Colab will show pip progress below.')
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

UPLOAD = r"""
from google.colab import files
from pathlib import Path
import zipfile, shutil, os

WORK = Path('/content/complaint_topic_round4')
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, exist_ok=True)

print('Upload complaint_topic_round4_data.zip')
uploaded = files.upload()
zip_name = next(iter(uploaded))
with zipfile.ZipFile(zip_name, 'r') as zf:
    zf.extractall(WORK)

print('Extracted files:')
for p in sorted(WORK.rglob('*')):
    print(' ', p.relative_to(WORK))
"""

DRIVE_UPLOAD = r"""
# Cell 2: extract Round-4 data from Google Drive.
from pathlib import Path
import zipfile, shutil
from google.colab import drive

WORK = Path('/content/complaint_topic_round4')
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, exist_ok=True)

drive.mount('/content/drive')

# Default: zip is in MyDrive root.
# If your zip is in a folder, change this path, for example:
# ZIP_PATH = Path('/content/drive/MyDrive/thesis/complaint_topic_round4_data.zip')
ZIP_PATH = Path('/content/drive/MyDrive/complaint_topic_round4_data.zip')

if not ZIP_PATH.exists():
    raise FileNotFoundError(
        f'Cannot find {ZIP_PATH}. Move complaint_topic_round4_data.zip to MyDrive root '
        'or edit ZIP_PATH in this cell.'
    )

print(f'Using data zip: {ZIP_PATH}')
with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    zf.extractall(WORK)

print('Extracted files:')
for p in sorted(WORK.rglob('*')):
    print(' ', p.relative_to(WORK))
"""

CONFIG = r"""
import os, json, random, math, time, shutil, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm.auto import tqdm

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

WORK = Path('/content/complaint_topic_round4')
OUT = Path('/content/complaint_topic_outputs')
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', DEVICE)
if DEVICE.type == 'cuda':
    print(torch.cuda.get_device_name(0))

LABELS = ['food', 'service', 'facility_condition', 'cleanliness', 'value', 'location_access', 'other']
LABEL2ID = {x:i for i,x in enumerate(LABELS)}
ID2LABEL = {i:x for x,i in LABEL2ID.items()}
LANG_BUCKETS = ['en', 'zh', 'ms_related']
LANG2ID = {x:i for i,x in enumerate(LANG_BUCKETS)}

CFG = {
    'max_len': 192,
    'batch_size': 16,
    'grad_accum': 2,
    'epochs': 8,
    'patience': 2,
    'lr': 2e-5,
    'weight_decay': 0.01,
    'warmup_ratio': 0.08,
    'bootstrap_resamples': 1000,
    'focal_gamma': 2.0,
}

MODEL_SPECS = [
    {'name': 'mbert_baseline', 'backbone': 'bert-base-multilingual-cased', 'loss_type': 'weighted_ce'},
    {'name': 'xlmr_baseline', 'backbone': 'xlm-roberta-base', 'loss_type': 'weighted_ce'},
    {'name': 'xlmr_focal', 'backbone': 'xlm-roberta-base', 'loss_type': 'focal'},
]
"""

DATA_UTILS = r"""
def load_split(name):
    df = pd.read_csv(WORK / 'data' / f'{name}.csv')
    df['text'] = df['text'].fillna('').astype(str)
    df['label'] = df['verified_complaint_topic'].astype(str)
    df['lang_bucket'] = df['lang_group_final'].astype(str)
    df = df[df['label'].isin(LABELS)].copy()
    # Reported experiment buckets. The single "other" language row is excluded
    # from neural training/evaluation to keep the thesis buckets explicit.
    df = df[df['lang_bucket'].isin(LANG_BUCKETS)].reset_index(drop=True)
    df['label_id'] = df['label'].map(LABEL2ID)
    df['lang_id'] = df['lang_bucket'].map(LANG2ID)
    return df

train_df = load_split('train')
val_df = load_split('val')
test_df = load_split('test')
audit_path = WORK / 'data' / 'natural_audit.csv'
audit_df = load_split('natural_audit') if audit_path.exists() else None
print('sizes:', len(train_df), len(val_df), len(test_df))
print('train topics:')
print(train_df['label'].value_counts())
print('train languages:')
print(train_df['lang_bucket'].value_counts())
if audit_df is not None:
    print('natural audit size:', len(audit_df))

def bootstrap_ci(y_true, y_pred, metric_fn, n_resamples=1000, seed=42):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n == 0:
        return {'n': 0, 'score': None, 'ci_low': None, 'ci_high': None}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        vals.append(metric_fn(y_true[idx], y_pred[idx]))
    score = metric_fn(y_true, y_pred)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {'n': int(n), 'score': float(score), 'ci_low': float(lo), 'ci_high': float(hi)}

def macro_f1_ids(y_true, y_pred):
    return float(f1_score(y_true, y_pred, labels=list(range(len(LABELS))), average='macro', zero_division=0))

def class_f1_fn(class_id):
    return lambda yt, yp: float(f1_score(yt, yp, labels=[class_id], average='macro', zero_division=0))

def compute_eval_metrics(df, pred_ids, split_name):
    y = df['label_id'].to_numpy()
    pred_ids = np.asarray(pred_ids)
    out = {
        'split': split_name,
        'n': int(len(df)),
        'accuracy': float(accuracy_score(y, pred_ids)),
        'macro_f1': macro_f1_ids(y, pred_ids),
        'weighted_f1': float(f1_score(y, pred_ids, labels=list(range(len(LABELS))), average='weighted', zero_division=0)),
        'bootstrap_overall_macro_f1': bootstrap_ci(y, pred_ids, macro_f1_ids, CFG['bootstrap_resamples']),
        'per_language': {},
        'per_class': {},
        'per_language_per_class_f1': {},
    }
    for lang in LANG_BUCKETS:
        mask = df['lang_bucket'].eq(lang).to_numpy()
        out['per_language'][lang] = bootstrap_ci(y[mask], pred_ids[mask], macro_f1_ids, CFG['bootstrap_resamples'])
        out['per_language_per_class_f1'][lang] = {}
        for lab, cid in LABEL2ID.items():
            out['per_language_per_class_f1'][lang][lab] = float(
                f1_score(y[mask], pred_ids[mask], labels=[cid], average='macro', zero_division=0)
            ) if mask.sum() else None
    for lab, cid in LABEL2ID.items():
        out['per_class'][lab] = bootstrap_ci(y, pred_ids, class_f1_fn(cid), CFG['bootstrap_resamples'])
    return out
"""

MODEL_CODE = r"""
class ComplaintDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.df = df.reset_index(drop=True)
        self.enc = tokenizer(
            self.df['text'].tolist(),
            truncation=True,
            padding='max_length',
            max_length=CFG['max_len'],
            return_tensors='pt',
        )
        self.labels = torch.tensor(self.df['label_id'].to_numpy(), dtype=torch.long)
        self.lang_ids = torch.tensor(self.df['lang_id'].to_numpy(), dtype=torch.long)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.enc.items()}
        item['labels'] = self.labels[idx]
        item['lang_ids'] = self.lang_ids[idx]
        return item

class FocalLoss(nn.Module):
    def __init__(self, class_weights=None, gamma=2.0):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp_min(1e-8)
        ce = F.nll_loss(log_probs, targets, weight=self.class_weights, reduction='none')
        return (((1.0 - pt) ** self.gamma) * ce).mean()

class ComplaintClassifier(nn.Module):
    def __init__(self, backbone_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.20)
        self.classifier = nn.Linear(hidden, len(LABELS))

    def forward(self, input_ids, attention_mask, lang_ids=None, token_type_ids=None):
        kwargs = {'input_ids': input_ids, 'attention_mask': attention_mask}
        if token_type_ids is not None:
            kwargs['token_type_ids'] = token_type_ids
        out = self.encoder(**kwargs)
        pooled = out.last_hidden_state[:, 0, :]
        pooled = self.dropout(pooled)
        return self.classifier(pooled)

def make_loader(df, tokenizer, shuffle):
    ds = ComplaintDataset(df, tokenizer)
    return DataLoader(ds, batch_size=CFG['batch_size'], shuffle=shuffle, num_workers=2, pin_memory=True)

@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, losses = [], []
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        labels = batch.pop('labels')
        lang_ids = batch.pop('lang_ids')
        logits = model(**batch, lang_ids=lang_ids)
        preds.extend(logits.argmax(dim=-1).detach().cpu().numpy().tolist())
    return np.asarray(preds)

def train_one_model(spec):
    name = spec['name']
    backbone = spec['backbone']
    loss_type = spec['loss_type']
    out_dir = OUT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n===== {name} | {backbone} | loss_type={loss_type} =====')

    tokenizer = AutoTokenizer.from_pretrained(backbone)
    train_loader = make_loader(train_df, tokenizer, shuffle=True)
    val_loader = make_loader(val_df, tokenizer, shuffle=False)
    test_loader = make_loader(test_df, tokenizer, shuffle=False)
    audit_loader = make_loader(audit_df, tokenizer, shuffle=False) if audit_df is not None else None

    model = ComplaintClassifier(backbone).to(DEVICE)

    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.arange(len(LABELS)),
        y=train_df['label_id'].to_numpy(),
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float, device=DEVICE)
    print('class_weights:', {lab: float(class_weights[i].detach().cpu()) for lab, i in LABEL2ID.items()})
    if loss_type == 'focal':
        loss_fn = FocalLoss(class_weights=class_weights, gamma=CFG['focal_gamma'])
    else:
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    opt = AdamW(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    total_update_steps = math.ceil(len(train_loader) / CFG['grad_accum']) * CFG['epochs']
    warmup_steps = int(total_update_steps * CFG['warmup_ratio'])
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=warmup_steps, num_training_steps=total_update_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == 'cuda'))

    best_val = -1.0
    best_state = None
    bad_epochs = 0
    history = []

    for ep in range(1, CFG['epochs'] + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        t0 = time.time()
        for step, batch in enumerate(tqdm(train_loader, desc=f'{name} ep{ep}'), 1):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            labels = batch.pop('labels')
            lang_ids = batch.pop('lang_ids')
            with torch.cuda.amp.autocast(enabled=(DEVICE.type == 'cuda')):
                logits = model(**batch, lang_ids=lang_ids)
                loss = loss_fn(logits, labels) / CFG['grad_accum']
            scaler.scale(loss).backward()
            total_loss += float(loss.detach().cpu()) * CFG['grad_accum']
            if step % CFG['grad_accum'] == 0 or step == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)

        val_pred = predict(model, val_loader)
        test_pred = predict(model, test_loader)
        val_metrics = compute_eval_metrics(val_df, val_pred, 'val')
        test_metrics = compute_eval_metrics(test_df, test_pred, 'test')
        row = {
            'epoch': ep,
            'train_loss': total_loss / max(len(train_loader), 1),
            'val_macro_f1': val_metrics['macro_f1'],
            'test_macro_f1': test_metrics['macro_f1'],
            'seconds': time.time() - t0,
        }
        history.append(row)
        print(row)

        if val_metrics['macro_f1'] > best_val:
            best_val = val_metrics['macro_f1']
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= CFG['patience']:
                print(f'early stop after epoch {ep}')
                break

    model.load_state_dict(best_state)
    val_pred = predict(model, val_loader)
    test_pred = predict(model, test_loader)
    audit_pred = predict(model, audit_loader) if audit_loader is not None else None
    val_metrics = compute_eval_metrics(val_df, val_pred, 'val')
    test_metrics = compute_eval_metrics(test_df, test_pred, 'test')
    audit_metrics = compute_eval_metrics(audit_df, audit_pred, 'natural_audit') if audit_df is not None else None

    split_payloads = [('val', val_df, val_pred), ('test', test_df, test_pred)]
    if audit_df is not None:
        split_payloads.append(('natural_audit', audit_df, audit_pred))

    for split, df, pred in split_payloads:
        out = df.copy()
        out['pred_complaint_topic'] = [ID2LABEL[int(x)] for x in pred]
        out['correct'] = out['pred_complaint_topic'].eq(out['label'])
        out.to_csv(out_dir / f'{split}_predictions.csv', index=False, encoding='utf-8-sig')

    report = classification_report(
        test_df['label_id'].to_numpy(),
        test_pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        zero_division=0,
    )
    (out_dir / 'classification_report_test.txt').write_text(report, encoding='utf-8')

    metrics = {
        'model': name,
        'backbone': backbone,
        'loss_type': loss_type,
        'labels': LABELS,
        'language_buckets': LANG_BUCKETS,
        'config': CFG,
        'history': history,
        'val': val_metrics,
        'test': test_metrics,
        'natural_audit': audit_metrics,
        'class_weights': {lab: float(class_weights[i].detach().cpu()) for lab, i in LABEL2ID.items()},
    }
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    torch.save(best_state, out_dir / 'best_model_state.pt')
    return metrics
"""

RUN = r"""
all_metrics = []
for spec in MODEL_SPECS:
    metrics = train_one_model(spec)
    all_metrics.append(metrics)

summary_rows = []
for m in all_metrics:
    row = {
        'model': m['model'],
        'backbone': m['backbone'],
        'loss_type': m['loss_type'],
        'val_macro_f1': m['val']['macro_f1'],
        'test_macro_f1': m['test']['macro_f1'],
        'test_acc': m['test']['accuracy'],
        'test_ci_low': m['test']['bootstrap_overall_macro_f1']['ci_low'],
        'test_ci_high': m['test']['bootstrap_overall_macro_f1']['ci_high'],
    }
    if m.get('natural_audit'):
        row['audit_macro_f1'] = m['natural_audit']['macro_f1']
        row['audit_acc'] = m['natural_audit']['accuracy']
    for lang in LANG_BUCKETS:
        row[f'test_{lang}_macro_f1'] = m['test']['per_language'][lang]['score']
        row[f'test_{lang}_ci_low'] = m['test']['per_language'][lang]['ci_low']
        row[f'test_{lang}_ci_high'] = m['test']['per_language'][lang]['ci_high']
    summary_rows.append(row)

summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT / 'neural_summary.csv', index=False)
print(summary.to_string(index=False))

lines = ['# Complaint Topic Neural Results', '', summary.to_markdown(index=False), '']
for m in all_metrics:
    lines.append(f"## {m['model']}")
    ci = m['test']['bootstrap_overall_macro_f1']
    lines.append(f"- test macro-F1: {m['test']['macro_f1']:.4f} 95% CI [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]")
    if m.get('natural_audit'):
        lines.append(f"- natural audit macro-F1: {m['natural_audit']['macro_f1']:.4f}")
    lines.append('- per-language:')
    for lang in LANG_BUCKETS:
        item = m['test']['per_language'][lang]
        lines.append(f"  - {lang}: n={item['n']} macro-F1={item['score']:.4f} CI [{item['ci_low']:.4f}, {item['ci_high']:.4f}]")
    lines.append('')
(OUT / 'final_report.md').write_text('\n'.join(lines), encoding='utf-8')
print('outputs:', OUT)
"""

DOWNLOAD = r"""
from google.colab import files
stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
zip_base = f'/content/complaint_topic_outputs_{stamp}'
shutil.make_archive(zip_base, 'zip', OUT)
files.download(zip_base + '.zip')
"""


def write_notebook() -> Path:
    cells = [
        nb_cell("# Complaint Topic Round 4 Neural Training\n\nRuns mBERT, XLM-R, and XLM-R+focal-loss with bootstrap CI.", "markdown"),
        nb_cell(INSTALL),
        nb_cell(UPLOAD),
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
    path = OUT_DIR / "complaint_topic_round4_neural_selfcontained.ipynb"
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_drive_notebook() -> Path:
    cells = [
        nb_cell(
            "# Complaint Topic Round 4 Neural Training (Google Drive Data)\n\n"
            "Runs mBERT, XLM-R, and XLM-R+focal-loss with bootstrap CI.\n\n"
            "Upload `complaint_topic_round4_data.zip` to Google Drive first. Default path: "
            "`/content/drive/MyDrive/complaint_topic_round4_data.zip`.",
            "markdown",
        ),
        nb_cell(INSTALL_VISIBLE),
        nb_cell(DRIVE_UPLOAD),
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
    path = OUT_DIR / "complaint_topic_round4_drive_colab.ipynb"
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    data_zip = write_data_zip()
    nb = write_notebook()
    drive_nb = write_drive_notebook()
    readme = OUT_DIR / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Complaint Topic Round 4 Colab Bundle",
                "",
                "Preferred if your zip is in Google Drive:",
                "",
                "- Upload `complaint_topic_round4_drive_colab.ipynb` to Colab.",
                "- Put `complaint_topic_round4_data.zip` in Google Drive `MyDrive` root, or edit `ZIP_PATH` in Cell 2.",
                "",
                "Alternative manual-upload notebook:",
                "",
                "- Upload `complaint_topic_round4_neural_selfcontained.ipynb` to Colab.",
                "When Cell 2 asks for a file, upload `complaint_topic_round4_data.zip`.",
                "",
                "The notebook runs:",
                "",
                "- `mbert_baseline`: bert-base-multilingual-cased",
                "- `xlmr_baseline`: xlm-roberta-base",
                "- `xlmr_focal`: xlm-roberta-base with focal loss",
                "",
                "All models report 1000-resample bootstrap CIs.",
            ]
        ),
        encoding="utf-8",
    )
    print(f"[data] {data_zip} ({data_zip.stat().st_size:,} bytes)")
    print(f"[notebook] {nb}")
    print(f"[drive notebook] {drive_nb}")
    print(f"[readme] {readme}")


if __name__ == "__main__":
    main()
