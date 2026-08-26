"""
Build a SELF-CONTAINED Colab notebook + data zip.

Two files out:
  colab_bundles/route_b_v2_selfcontained.ipynb   <- open this in Colab
  colab_bundles/route_b_v2_data.zip              <- upload this when notebook asks
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "colab_bundles"
OUT_DIR.mkdir(exist_ok=True)

DATA_SRC = ROOT / "data" / "final"
DATA_FILES = [
    "tier1_train.parquet",
    "tier1_eval_val.csv",
    "tier1_eval_test.csv",
    "tier2_zh_asap.parquet",
    "tier2_ms_mesolitica.parquet",
    "DATA_SUMMARY.md",
]


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


def build_notebook() -> dict:
    cells = []

    cells.append(md("""# Route-B v2 — Self-contained Colab notebook

One notebook, no external .py files. Just:
1. GPU runtime (Runtime → Change runtime type → GPU, T4 is fine)
2. Run cells top to bottom
3. When cell 2 prompts, upload `route_b_v2_data.zip`
4. Training takes 30–90 min on T4. Last cell downloads results.
"""))

    cells.append(md("## 1. Install deps"))
    cells.append(code(
        "!pip -q install transformers==4.45.0 accelerate scikit-learn pandas pyarrow"
    ))

    cells.append(md("## 2. Upload the data zip"))
    cells.append(code("""from google.colab import files
import zipfile, os, pathlib

up = files.upload()          # pick route_b_v2_data.zip
zname = next(iter(up))
target = pathlib.Path('/content/work')
target.mkdir(exist_ok=True)
with zipfile.ZipFile(zname) as z:
    z.extractall(target)
os.chdir(target)
print('files in /content/work:')
for p in sorted(target.iterdir()):
    print(' ', p.name)
print('files in /content/work/data:')
for p in sorted((target/'data').iterdir()):
    print(' ', p.name, f'{p.stat().st_size/1024/1024:.1f} MB')
"""))

    cells.append(md("## 3. Check GPU"))
    cells.append(code("!nvidia-smi | head -n 10"))

    cells.append(md("## 4. Imports + config"))
    cells.append(code(r"""import os, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score

# ---- config (edit here to change caps / hyperparams) ----
CFG = dict(
    data_dir    = 'data',
    out_dir     = 'outputs',
    backbone    = 'xlm-roberta-base',
    epochs      = 2,
    batch_size  = 32,
    lr          = 2e-5,
    max_len     = 160,
    cap_tier1   = 120_000,   # reduce if OOM or slow
    cap_zh      = 40_000,
    cap_ms      = 80_000,
    w_b         = 0.3,
    w_o         = 0.1,
    seed        = 42,
)
Path(CFG['out_dir']).mkdir(exist_ok=True)

random.seed(CFG['seed'])
np.random.seed(CFG['seed'])
torch.manual_seed(CFG['seed'])
torch.cuda.manual_seed_all(CFG['seed'])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device)
"""))

    cells.append(md("## 5. Load data (train + val + test)"))
    cells.append(code(r"""SENT_MAP = {'pos': 2, 'neu': 1, 'neg': 0, 'positive': 2, 'neutral': 1, 'negative': 0}

def lang_to_id(lang):
    return {'en': 0, 'zh': 1, 'ms': 2,
            'mixed': 3, 'code_switched': 3,
            'other': 0, 'ja': 0, 'ko': 0}.get(str(lang), 0)

def _cap(df, n):
    return df.sample(n=n, random_state=42).reset_index(drop=True) if n and len(df) > n else df

data_dir = Path(CFG['data_dir'])

# Tier 1 Malaysia venue (weak sentiment from rating)
t1 = pd.read_parquet(data_dir/'tier1_train.parquet')
t1 = t1[t1['sentiment_weak'].isin(['pos','neu','neg'])].copy()
t1['lang_final'] = t1['detected_lang_v2'].apply(lang_to_id)
t1['src'] = 'tier1_my'
t1 = _cap(t1, CFG['cap_tier1'])

# ASAP Chinese
zh = pd.read_parquet(data_dir/'tier2_zh_asap.parquet')
zh = zh[zh['sentiment_weak'].isin(['pos','neu','neg'])].copy()
zh['lang_final'] = 1
zh['src'] = 'tier2_zh'
zh = _cap(zh, CFG['cap_zh'])

# Mesolitica Malay
ms = pd.read_parquet(data_dir/'tier2_ms_mesolitica.parquet')
ms = ms[ms['sentiment_weak'].isin(['pos','neu','neg'])].copy()
ms['lang_final'] = 2
ms['src'] = 'tier2_ms'
ms = _cap(ms, CFG['cap_ms'])

tr = pd.concat([
    t1[['text','sentiment_weak','lang_final','src']],
    zh[['text','sentiment_weak','lang_final','src']],
    ms[['text','sentiment_weak','lang_final','src']],
], ignore_index=True)
tr['y_sent3'] = tr['sentiment_weak'].map(SENT_MAP)
tr['y_pos']   = (tr['y_sent3'] == 2).astype(int)
tr['y_ord']   = tr['y_sent3'].astype(float)
tr['lang_id'] = tr['lang_final']

def load_eval(p):
    df = pd.read_csv(p, encoding='utf-8-sig')
    df = df[df['verified_sentiment'].isin(['pos','neu','neg'])].copy()
    df['y_sent3'] = df['verified_sentiment'].map(SENT_MAP)
    df['y_pos']   = (df['y_sent3'] == 2).astype(int)
    df['y_ord']   = df['y_sent3'].astype(float)
    df['lang_id'] = df['verified_lang'].apply(lang_to_id)
    return df

val = load_eval(data_dir/'tier1_eval_val.csv')
tst = load_eval(data_dir/'tier1_eval_test.csv')

print(f"train rows: {len(tr):,}")
print(f"  src mix:   {tr['src'].value_counts().to_dict()}")
print(f"  lang mix:  {tr['lang_id'].value_counts().to_dict()}")
print(f"  label mix: {tr['sentiment_weak'].value_counts().to_dict()}")
print(f"val:  {len(val)}")
print(f"test: {len(tst)}")
"""))

    cells.append(md("## 6. Tokenizer + Dataset"))
    cells.append(code(r"""tok = AutoTokenizer.from_pretrained(CFG['backbone'])

class SentDataset(Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.rows = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        r = self.rows.iloc[i]
        enc = self.tok(r['text'], truncation=True, max_length=self.max_len,
                       padding='max_length', return_tensors='pt')
        return {
            'input_ids':      enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'y_sent3':        torch.tensor(r['y_sent3'], dtype=torch.long),
            'y_pos':          torch.tensor(r['y_pos'], dtype=torch.long),
            'y_ord':          torch.tensor(r['y_ord'], dtype=torch.float),
            'lang_id':        torch.tensor(r['lang_id'], dtype=torch.long),
        }

# Weighted sampler: each mini-batch should see all three sources
counts = tr['src'].value_counts().to_dict()
weights = tr['src'].map(lambda s: 1.0 / counts[s]).values
sampler = WeightedRandomSampler(weights,
                                num_samples=min(len(tr), 200_000),
                                replacement=True)

tr_ds  = SentDataset(tr,  tok, CFG['max_len'])
val_ds = SentDataset(val, tok, CFG['max_len'])
tst_ds = SentDataset(tst, tok, CFG['max_len'])

tr_loader  = DataLoader(tr_ds,  batch_size=CFG['batch_size'], sampler=sampler, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=CFG['batch_size'])
tst_loader = DataLoader(tst_ds, batch_size=CFG['batch_size'])
print('steps/epoch:', len(tr_loader))
"""))

    cells.append(md("## 7. Model: XLM-R + LangGate + 3 sentiment heads"))
    cells.append(code(r"""class RouteB(nn.Module):
    def __init__(self, backbone, n_lang=4, hidden=768):
        super().__init__()
        self.bb = AutoModel.from_pretrained(backbone)
        self.drop = nn.Dropout(0.1)
        self.lang_gate = nn.Embedding(n_lang, hidden)
        self.head3 = nn.Linear(hidden, 3)    # 3-way pos/neu/neg (main)
        self.headb = nn.Linear(hidden, 2)    # binary pos vs not-pos (aux)
        self.heado = nn.Linear(hidden, 1)    # ordinal regression (aux)

    def forward(self, input_ids, attention_mask, lang_id):
        h = self.bb(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        h = h + self.lang_gate(lang_id)
        h = self.drop(h)
        return self.head3(h), self.headb(h), self.heado(h).squeeze(-1)

model = RouteB(CFG['backbone']).to(device)
print(sum(p.numel() for p in model.parameters())/1e6, 'M params')
"""))

    cells.append(md("## 8. Train"))
    cells.append(code(r"""def evaluate(model, loader):
    model.eval()
    preds, gold, langs = [], [], []
    with torch.no_grad():
        for b in loader:
            out3, _, _ = model(b['input_ids'].to(device),
                               b['attention_mask'].to(device),
                               b['lang_id'].to(device))
            preds.extend(out3.argmax(-1).cpu().tolist())
            gold.extend(b['y_sent3'].tolist())
            langs.extend(b['lang_id'].tolist())
    overall = f1_score(gold, preds, average='macro')
    per_lang = {}
    for lid, lname in [(0,'en'),(1,'zh'),(2,'ms'),(3,'mixed')]:
        idx = [i for i,l in enumerate(langs) if l == lid]
        if idx:
            per_lang[lname] = float(f1_score([gold[i] for i in idx],
                                             [preds[i] for i in idx],
                                             average='macro',
                                             labels=[0,1,2], zero_division=0))
    return overall, per_lang

opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=0.01)
total = len(tr_loader) * CFG['epochs']
sched = get_linear_schedule_with_warmup(opt, int(0.06*total), total)
ce = nn.CrossEntropyLoss()
mse = nn.MSELoss()

best_val = -1.0
history = []

for epoch in range(CFG['epochs']):
    model.train()
    t0 = time.time()
    for step, b in enumerate(tr_loader):
        opt.zero_grad()
        out3, outb, outo = model(b['input_ids'].to(device),
                                 b['attention_mask'].to(device),
                                 b['lang_id'].to(device))
        L3 = ce(out3, b['y_sent3'].to(device))
        Lb = ce(outb, b['y_pos'].to(device))
        Lo = mse(outo, b['y_ord'].to(device))
        L = L3 + CFG['w_b']*Lb + CFG['w_o']*Lo
        L.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 200 == 0:
            print(f"  ep{epoch} step {step}/{len(tr_loader)}  "
                  f"loss={L.item():.3f} (3:{L3.item():.3f} b:{Lb.item():.3f} o:{Lo.item():.3f})")

    v_f1, v_pl = evaluate(model, val_loader)
    t_f1, t_pl = evaluate(model, tst_loader)
    dt = time.time() - t0
    print(f"[ep{epoch}] {dt:.0f}s  val_f1={v_f1:.4f}  test_f1={t_f1:.4f}")
    print(f"          val per-lang:  {v_pl}")
    print(f"          test per-lang: {t_pl}")
    history.append({'epoch': epoch, 'val_f1': v_f1, 'test_f1': t_f1,
                    'val_per_lang': v_pl, 'test_per_lang': t_pl})

    out = Path(CFG['out_dir'])
    out.mkdir(exist_ok=True)
    if v_f1 > best_val:
        best_val = v_f1
        torch.save(model.state_dict(), out/'route_b_v2_best.pt')
        print(f"  [save] new best val_f1={v_f1:.4f}")

(Path(CFG['out_dir'])/'history.json').write_text(json.dumps(history, indent=2))
print('\\nhistory saved.')
"""))

    cells.append(md("## 9. Final report"))
    cells.append(code(r"""best = max(history, key=lambda h: h['val_f1'])
report = f'''# Route-B v2 — training report

backbone: {CFG['backbone']}
epochs: {CFG['epochs']}, batch: {CFG['batch_size']}, lr: {CFG['lr']}
caps: tier1={CFG['cap_tier1']}, zh={CFG['cap_zh']}, ms={CFG['cap_ms']}
loss = 3-way + {CFG['w_b']}*binary + {CFG['w_o']}*ordinal + LangGate additive bias

## Best checkpoint (by val macro-F1)
epoch: {best['epoch']}
val_f1:  {best['val_f1']:.4f}
test_f1: {best['test_f1']:.4f}
val per-lang:  {best['val_per_lang']}
test per-lang: {best['test_per_lang']}

## All epochs
{json.dumps(history, indent=2)}
'''
out = Path(CFG['out_dir'])
(out/'final_report.md').write_text(report)
print(report)
"""))

    cells.append(md("## 10. Download outputs"))
    cells.append(code(r"""import shutil, datetime
from google.colab import files
stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
zname = f'/content/route_b_v2_outputs_{stamp}'
shutil.make_archive(zname, 'zip', CFG['out_dir'])
files.download(zname + '.zip')
"""))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
            "colab": {"provenance": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    # 1. Notebook
    nb = build_notebook()
    nb_path = OUT_DIR / "route_b_v2_selfcontained.ipynb"
    nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[notebook] -> {nb_path}")

    # 2. Data zip (no code inside — data only)
    zip_path = OUT_DIR / "route_b_v2_data.zip"
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as z:
        for name in DATA_FILES:
            src = DATA_SRC / name
            if src.exists():
                z.write(src, arcname=f"data/{name}")
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[data zip] -> {zip_path}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
