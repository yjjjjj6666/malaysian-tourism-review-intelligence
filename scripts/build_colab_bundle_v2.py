"""
Build the Colab training bundle for Route-B v2 (Tier 1 + Tier 2).

Output: colab_bundles/route_b_v2_<stamp>.zip
Contents:
  data/                        (5 files, ~115 MB)
  src/route_b_train.py         XLM-R + Tri-Task + LangGate trainer
  notebooks/colab_run.ipynb    one-click driver
  README.md                    run instructions
  requirements.txt
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
BUNDLE_DIR = ROOT / "colab_bundles" / f"route_b_v2_{STAMP}"
BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

DATA_SRC = ROOT / "data" / "final"
DATA_FILES = [
    "tier1_train.parquet",
    "tier1_eval_val.csv",
    "tier1_eval_test.csv",
    "tier2_zh_asap.parquet",
    "tier2_ms_mesolitica.parquet",
    "DATA_SUMMARY.md",
]


TRAIN_PY = r'''"""
Route-B v2: XLM-R backbone + Tri-Task sentiment heads + LangGate.

Trains on:
  Tier 1 train   (Malaysia venue, weak sentiment from rating, ~430k rows)
  Tier 2 zh      (ASAP Chinese restaurants, 47k)
  Tier 2 ms      (Mesolitica Malay sentiment, 300k)

Evaluates on:
  Tier 1 eval val   (217 rows, human-verified sentiment+theme+lang)
  Tier 1 eval test  (232 rows, held out)

Main reported metric: macro-F1 on sentiment across en / mixed / ms / zh buckets.
"""
from __future__ import annotations

import argparse, json, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report, f1_score

SENT_MAP = {"pos": 2, "neu": 1, "neg": 0, "positive": 2, "neutral": 1, "negative": 0}
ID2SENT = {v: k for k, v in [("neg", 0), ("neu", 1), ("pos", 2)]}


def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class MixedDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len=160):
        self.rows = rows.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        enc = self.tok(r["text"], truncation=True, max_length=self.max_len,
                       padding="max_length", return_tensors="pt")
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "y_sent3":        torch.tensor(r["y_sent3"], dtype=torch.long),
            "y_pos":          torch.tensor(r["y_pos"], dtype=torch.long),
            "y_ord":          torch.tensor(r["y_ord"], dtype=torch.float),
            "lang_id":        torch.tensor(r["lang_id"], dtype=torch.long),
        }


class RouteB(nn.Module):
    """XLM-R backbone + 3 sentiment heads (3-way, binary, ordinal) + LangGate."""
    def __init__(self, backbone="xlm-roberta-base", n_lang=4, hidden=768):
        super().__init__()
        self.bb = AutoModel.from_pretrained(backbone)
        self.drop = nn.Dropout(0.1)
        self.lang_gate = nn.Embedding(n_lang, hidden)  # learned per-lang bias
        self.head3 = nn.Linear(hidden, 3)
        self.headb = nn.Linear(hidden, 2)
        self.heado = nn.Linear(hidden, 1)

    def forward(self, input_ids, attention_mask, lang_id):
        h = self.bb(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        h = h + self.lang_gate(lang_id)  # LangGate: additive language bias
        h = self.drop(h)
        return self.head3(h), self.headb(h), self.heado(h).squeeze(-1)


def lang_to_id(lang):
    return {"en": 0, "zh": 1, "ms": 2, "mixed": 3, "code_switched": 3, "other": 0,
            "ja": 0, "ko": 0}.get(str(lang), 0)


def load_train(data_dir: Path, cap_per_src: dict[str, int]) -> pd.DataFrame:
    frames = []
    # Tier 1 Malaysia venue
    t1 = pd.read_parquet(data_dir / "tier1_train.parquet")
    t1 = t1[t1["sentiment_weak"].isin(["pos", "neu", "neg"])].copy()
    t1["lang_final"] = t1["detected_lang_v2"].apply(lang_to_id)
    t1["src"] = "tier1_my"
    t1 = _cap(t1, cap_per_src.get("tier1_my", None))
    frames.append(t1[["text", "sentiment_weak", "lang_final", "src"]])

    # ASAP zh
    zh = pd.read_parquet(data_dir / "tier2_zh_asap.parquet")
    zh = zh[zh["sentiment_weak"].isin(["pos", "neu", "neg"])].copy()
    zh["lang_final"] = 1
    zh["src"] = "tier2_zh"
    zh = _cap(zh, cap_per_src.get("tier2_zh", None))
    frames.append(zh[["text", "sentiment_weak", "lang_final", "src"]])

    # Mesolitica ms
    ms = pd.read_parquet(data_dir / "tier2_ms_mesolitica.parquet")
    ms = ms[ms["sentiment_weak"].isin(["pos", "neu", "neg"])].copy()
    ms["lang_final"] = 2
    ms["src"] = "tier2_ms"
    ms = _cap(ms, cap_per_src.get("tier2_ms", None))
    frames.append(ms[["text", "sentiment_weak", "lang_final", "src"]])

    df = pd.concat(frames, ignore_index=True)
    df["y_sent3"] = df["sentiment_weak"].map(SENT_MAP)
    df["y_pos"] = (df["y_sent3"] == 2).astype(int)
    df["y_ord"] = df["y_sent3"].astype(float)  # for ordinal MSE
    df["lang_id"] = df["lang_final"]
    return df


def _cap(df, n):
    if n and len(df) > n:
        return df.sample(n=n, random_state=42).reset_index(drop=True)
    return df


def load_eval(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, encoding="utf-8-sig")
    df = df[df["verified_sentiment"].isin(["pos", "neu", "neg"])].copy()
    df["y_sent3"] = df["verified_sentiment"].map(SENT_MAP)
    df["y_pos"] = (df["y_sent3"] == 2).astype(int)
    df["y_ord"] = df["y_sent3"].astype(float)
    df["lang_id"] = df["verified_lang"].apply(lang_to_id)
    return df


def make_sampler(df):
    # Weight sources inversely to frequency so each mini-batch sees zh/ms
    counts = df["src"].value_counts().to_dict()
    weights = df["src"].map(lambda s: 1.0 / counts[s]).values
    return WeightedRandomSampler(weights, num_samples=min(len(df), 200_000), replacement=True)


def evaluate(model, loader, device):
    model.eval()
    preds, gold, langs = [], [], []
    with torch.no_grad():
        for b in loader:
            out3, _, _ = model(b["input_ids"].to(device),
                               b["attention_mask"].to(device),
                               b["lang_id"].to(device))
            preds.extend(out3.argmax(-1).cpu().tolist())
            gold.extend(b["y_sent3"].tolist())
            langs.extend(b["lang_id"].tolist())
    overall = f1_score(gold, preds, average="macro")
    per_lang = {}
    for lid, lname in [(0, "en"), (1, "zh"), (2, "ms"), (3, "mixed")]:
        idx = [i for i, l in enumerate(langs) if l == lid]
        if idx:
            per_lang[lname] = f1_score([gold[i] for i in idx],
                                       [preds[i] for i in idx],
                                       average="macro",
                                       labels=[0, 1, 2], zero_division=0)
    return overall, per_lang


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--backbone", default="xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=160)
    ap.add_argument("--cap_tier1", type=int, default=120_000)  # for a reasonable Colab runtime
    ap.add_argument("--cap_zh", type=int, default=40_000)
    ap.add_argument("--cap_ms", type=int, default=80_000)
    ap.add_argument("--w_b", type=float, default=0.3)
    ap.add_argument("--w_o", type=float, default=0.1)
    args = ap.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    print("[load] train...")
    tr = load_train(data_dir, {"tier1_my": args.cap_tier1,
                               "tier2_zh": args.cap_zh,
                               "tier2_ms": args.cap_ms})
    print(f"       train rows: {len(tr):,}")
    print(f"       src mix: {tr['src'].value_counts().to_dict()}")
    print(f"       lang mix: {tr['lang_id'].value_counts().to_dict()}")
    print(f"       label mix: {tr['sentiment_weak'].value_counts().to_dict()}")

    print("[load] eval...")
    val = load_eval(data_dir / "tier1_eval_val.csv")
    tst = load_eval(data_dir / "tier1_eval_test.csv")
    print(f"       val={len(val)} test={len(tst)}")

    tok = AutoTokenizer.from_pretrained(args.backbone)
    tr_ds = MixedDataset(tr, tok, args.max_len)
    val_ds = MixedDataset(val, tok, args.max_len)
    tst_ds = MixedDataset(tst, tok, args.max_len)

    sampler = make_sampler(tr)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    tst_loader = DataLoader(tst_ds, batch_size=args.batch_size)

    model = RouteB(args.backbone).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(tr_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)

    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()

    best_val = -1.0
    history = []

    print(f"[train] {args.epochs} epochs × {len(tr_loader)} steps")
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        for step, b in enumerate(tr_loader):
            opt.zero_grad()
            out3, outb, outo = model(b["input_ids"].to(device),
                                     b["attention_mask"].to(device),
                                     b["lang_id"].to(device))
            loss_3 = ce(out3, b["y_sent3"].to(device))
            loss_b = ce(outb, b["y_pos"].to(device))
            loss_o = mse(outo, b["y_ord"].to(device))
            loss = loss_3 + args.w_b * loss_b + args.w_o * loss_o
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if step % 200 == 0:
                print(f"  ep{epoch} step {step}/{len(tr_loader)} "
                      f"loss={loss.item():.3f} (3:{loss_3.item():.3f} "
                      f"b:{loss_b.item():.3f} o:{loss_o.item():.3f})")

        v_f1, v_pl = evaluate(model, val_loader, device)
        t_f1, t_pl = evaluate(model, tst_loader, device)
        dt = time.time() - t0
        print(f"[ep{epoch}] {dt:.0f}s  val_f1={v_f1:.4f}  test_f1={t_f1:.4f}")
        print(f"          val per-lang: {v_pl}")
        print(f"          test per-lang: {t_pl}")
        history.append({"epoch": epoch, "val_f1": v_f1, "test_f1": t_f1,
                        "val_per_lang": v_pl, "test_per_lang": t_pl})

        if v_f1 > best_val:
            best_val = v_f1
            torch.save(model.state_dict(), out_dir / "route_b_v2_best.pt")
            print(f"  [save] new best val_f1={v_f1:.4f}")

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "final_report.md").write_text(_report(history, args))
    print("\n[done] outputs in", out_dir)


def _report(history, args):
    last = history[-1]
    best = max(history, key=lambda h: h["val_f1"])
    return f"""# Route-B v2 — training report

backbone: {args.backbone}
epochs: {args.epochs}, batch: {args.batch_size}, lr: {args.lr}
caps: tier1_my={args.cap_tier1}, zh={args.cap_zh}, ms={args.cap_ms}
loss weights: 3-way + {args.w_b}*binary + {args.w_o}*ordinal

## Best checkpoint (by val macro-F1)
epoch: {best['epoch']}
val_f1: {best['val_f1']:.4f}
test_f1: {best['test_f1']:.4f}
val per-lang: {best['val_per_lang']}
test per-lang: {best['test_per_lang']}

## All epochs
{json.dumps(history, indent=2)}
"""


if __name__ == "__main__":
    main()
'''


NOTEBOOK = r'''{
 "cells": [
  {"cell_type": "markdown", "metadata": {},
   "source": ["# Route-B v2 — Colab driver\n",
              "Uses GPU. Expected runtime: 30-90 min depending on caps."]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [],
   "source": ["!pip -q install transformers==4.45.0 accelerate scikit-learn pandas pyarrow"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [],
   "source": ["from google.colab import files\n",
              "# Upload the zip you downloaded from your PC:\n",
              "up = files.upload()\n",
              "import zipfile, os\n",
              "zname = list(up.keys())[0]\n",
              "with zipfile.ZipFile(zname) as z: z.extractall('/content/work')\n",
              "os.chdir('/content/work')\n",
              "!ls\n"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [],
   "source": ["!nvidia-smi | head -n 5"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [],
   "source": ["!python src/route_b_train.py \\\n",
              "  --data_dir data \\\n",
              "  --out_dir outputs \\\n",
              "  --backbone xlm-roberta-base \\\n",
              "  --epochs 2 \\\n",
              "  --batch_size 32 \\\n",
              "  --cap_tier1 120000 --cap_zh 40000 --cap_ms 80000"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [],
   "source": ["!cat outputs/final_report.md"]},
  {"cell_type": "code", "execution_count": null, "metadata": {}, "outputs": [],
   "source": ["from google.colab import files\n",
              "import shutil, datetime\n",
              "stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')\n",
              "out = f'/content/route_b_v2_outputs_{stamp}.zip'\n",
              "shutil.make_archive(out[:-4], 'zip', 'outputs')\n",
              "files.download(out)"]}
 ],
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                              "name": "python3"},
              "accelerator": "GPU"},
 "nbformat": 4, "nbformat_minor": 2
}
'''


README = """# Route-B v2 — Colab bundle

## Contents
- data/             tier1 train + 2 aux corpora + eval val/test (~115 MB)
- src/route_b_train.py   XLM-R + Tri-Task + LangGate trainer
- notebooks/colab_run.ipynb   one-click driver
- requirements.txt

## How to run

1. Open colab.research.google.com
2. Runtime → Change runtime type → GPU (T4 is fine)
3. Upload `notebooks/colab_run.ipynb` (File → Upload notebook)
4. Run the first cell to install deps
5. Run the 2nd cell — it will prompt you to upload THIS ZIP
6. Run remaining cells. Training takes 30-90 min depending on caps.
7. Last cell auto-downloads the outputs zip to your PC.

## What you get back

- outputs/route_b_v2_best.pt    best checkpoint by val macro-F1
- outputs/history.json          per-epoch metrics
- outputs/final_report.md       human-readable summary

## What the model does

Shared XLM-R backbone with:
- 3-way sentiment head (main loss)
- Binary positive head (auxiliary, weight 0.3)
- Ordinal regression head (auxiliary, weight 0.1)
- LangGate: learned additive bias per language (en/zh/ms/mixed)

Training mixes Tier 1 Malaysia venue + ASAP Chinese + Mesolitica Malay via a
WeightedRandomSampler so each mini-batch sees all three languages.

Reported metric: macro-F1 per language on the human-verified 449 eval rows.
"""

REQUIREMENTS = """transformers==4.45.0
torch>=2.0
scikit-learn
pandas
pyarrow
numpy
accelerate
"""


def main():
    # Layout files in BUNDLE_DIR
    (BUNDLE_DIR / "data").mkdir(exist_ok=True)
    for f in DATA_FILES:
        src = DATA_SRC / f
        if src.exists():
            shutil.copy(src, BUNDLE_DIR / "data" / f)
    (BUNDLE_DIR / "src").mkdir(exist_ok=True)
    (BUNDLE_DIR / "src" / "route_b_train.py").write_text(TRAIN_PY, encoding="utf-8")
    (BUNDLE_DIR / "notebooks").mkdir(exist_ok=True)
    (BUNDLE_DIR / "notebooks" / "colab_run.ipynb").write_text(NOTEBOOK, encoding="utf-8")
    (BUNDLE_DIR / "README.md").write_text(README, encoding="utf-8")
    (BUNDLE_DIR / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")

    zip_path = BUNDLE_DIR.with_suffix(".zip")
    with ZipFile(zip_path, "w", ZIP_DEFLATED) as z:
        for p in BUNDLE_DIR.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(BUNDLE_DIR.parent))
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[bundle] -> {zip_path}")
    print(f"[size]   {size_mb:.1f} MB")
    print(f"[dir]    {BUNDLE_DIR}")


if __name__ == "__main__":
    main()
