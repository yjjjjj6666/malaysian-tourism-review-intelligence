"""
Round-4 Domain-Gated XLM-R training script for complaint-topic classification.

Architecture (proposed model improvement for thesis):

    h    = XLM-R(review)[CLS]                    # text representation
    e_d  = DomainEmbedding(domain)               # restaurant / hotel / attraction
    g    = sigmoid(W_g [h ; e_d])                # gate vector (per-dim)
    h'   = g * h + (1 - g) * Proj(e_d)           # gated fusion
    logits = Classifier(h')

Why this should help: the language x domain confound is severe in our data
(zh -> attraction 96%, en -> restaurant 75%, ms_related -> restaurant 86%).
Plain XLM-R has to disentangle "what topic is being complained about" from
"which language+domain this review came from". By injecting an explicit
domain embedding and letting the model gate between text and domain priors,
we expect gains particularly on rare cells (e.g. zh restaurant n=15,
en attraction n=35).

Usage:
    python scripts/train_complaint_topic_round4_domain_gated.py \
        --seeds 13 42 77 123 3407

Outputs:
    results/complaint_topic_training_round4/<run_dir>/xlmr_domain_gated/seed_*/
    + per_seed_summary.csv, aggregate_summary.csv, aggregate_detailed.json,
      paired_seed_comparison.json (vs xlmr_baseline if available), final_report.md
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "complaint_gold_round4"
RESULTS_ROOT = ROOT / "results" / "complaint_topic_training_round4"

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}

LANG_BUCKETS = ["en", "zh", "ms_related"]
LANG2ID = {lang: idx for idx, lang in enumerate(LANG_BUCKETS)}

# Domain vocabulary. We keep this closed-set; rows whose `domain` is not one
# of these three are treated as `other_domain` (rare; should be near-zero).
DOMAINS = ["restaurant", "hotel", "attraction", "other_domain"]
DOMAIN2ID = {dom: idx for idx, dom in enumerate(DOMAINS)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="xlm-roberta-base")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[13, 42, 77, 123, 3407],
    )
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--domain-emb-dim", type=int, default=64,
                        help="Domain embedding dim before projection.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip a seed when all expected outputs already exist.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_false",
        dest="resume",
        help="Force retraining even when expected outputs already exist.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def normalize_domain(value: str) -> str:
    v = (value or "").strip().lower()
    if v in DOMAIN2ID:
        return v
    # Tolerate aliases / unknowns -> bucket them so embedding is well-defined.
    if v.startswith("rest"):
        return "restaurant"
    if v.startswith("hot"):
        return "hotel"
    if v.startswith("attr") or v.startswith("sight") or v.startswith("poi"):
        return "attraction"
    return "other_domain"


def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["verified_complaint_topic"].astype(str)
    df["lang_bucket"] = df["lang_group_final"].astype(str)
    df["domain_norm"] = df["domain"].fillna("").astype(str).map(normalize_domain)
    df = df[df["label"].isin(LABELS)].copy()
    df = df[df["lang_bucket"].isin(LANG_BUCKETS)].reset_index(drop=True)
    df["label_id"] = df["label"].map(LABEL2ID)
    df["lang_id"] = df["lang_bucket"].map(LANG2ID)
    df["domain_id"] = df["domain_norm"].map(DOMAIN2ID)
    return df


def load_data() -> dict[str, pd.DataFrame]:
    return {
        "train": load_split(DATA_DIR / "complaint_gold_neg_only_train.csv"),
        "val": load_split(DATA_DIR / "complaint_gold_neg_only_val.csv"),
        "test": load_split(DATA_DIR / "complaint_gold_neg_only_test.csv"),
        "natural_audit": load_split(DATA_DIR / "complaint_gold_natural_audit_neg_only.csv"),
    }


class ComplaintDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, max_len: int):
        self.df = df.reset_index(drop=True)
        self.encodings = tokenizer(
            self.df["text"].tolist(),
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor(self.df["label_id"].to_numpy(), dtype=torch.long)
        self.lang_ids = torch.tensor(self.df["lang_id"].to_numpy(), dtype=torch.long)
        self.domain_ids = torch.tensor(self.df["domain_id"].to_numpy(), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        item["lang_ids"] = self.lang_ids[idx]
        item["domain_ids"] = self.domain_ids[idx]
        return item


class DomainGatedClassifier(nn.Module):
    """XLM-R with gated fusion of a domain embedding.

    h_text: [B, H]              from encoder [CLS]
    e_d:    [B, D]              from DomainEmbedding
    e_proj: [B, H]              Linear(D -> H) projection of e_d
    g:      [B, H]              sigmoid(W_g [h_text ; e_proj])
    h_fused = g * h_text + (1 - g) * e_proj
    """

    def __init__(self, backbone_name: str, num_domains: int, domain_emb_dim: int):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = self.encoder.config.hidden_size
        self.domain_emb = nn.Embedding(num_domains, domain_emb_dim)
        self.domain_proj = nn.Linear(domain_emb_dim, hidden)
        self.gate = nn.Linear(hidden * 2, hidden)
        self.dropout = nn.Dropout(0.20)
        self.classifier = nn.Linear(hidden, len(LABELS))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        domain_ids: torch.Tensor,
        lang_ids: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        h_text = outputs.last_hidden_state[:, 0, :]              # [B, H]
        e_d = self.domain_emb(domain_ids)                         # [B, D]
        e_proj = self.domain_proj(e_d)                            # [B, H]
        gate = torch.sigmoid(self.gate(torch.cat([h_text, e_proj], dim=-1)))
        h_fused = gate * h_text + (1.0 - gate) * e_proj
        h_fused = self.dropout(h_fused)
        return self.classifier(h_fused)


def make_loader(
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    batch_size: int,
    max_len: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = ComplaintDataset(df, tokenizer, max_len=max_len)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator if shuffle else None,
    )


@torch.no_grad()
def predict(model: DomainGatedClassifier, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds: list[int] = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        batch.pop("labels")
        lang_ids = batch.pop("lang_ids")
        domain_ids = batch.pop("domain_ids")
        logits = model(**batch, domain_ids=domain_ids, lang_ids=lang_ids)
        preds.extend(logits.argmax(dim=-1).detach().cpu().numpy().tolist())
    return np.asarray(preds)


def compute_eval_metrics(df: pd.DataFrame, pred_ids: np.ndarray, split_name: str) -> dict:
    y_true = df["label_id"].to_numpy()
    out = {
        "split": split_name,
        "n": int(len(df)),
        "accuracy": float(accuracy_score(y_true, pred_ids)),
        "macro_f1": float(f1_score(y_true, pred_ids, labels=list(range(len(LABELS))),
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred_ids, labels=list(range(len(LABELS))),
                                      average="weighted", zero_division=0)),
        "per_language": {},
        "per_class": {},
        "per_language_per_class_f1": {},
        "per_domain": {},
        "per_language_per_domain": {},
    }

    for lang in LANG_BUCKETS:
        mask = df["lang_bucket"].eq(lang).to_numpy()
        if mask.sum() == 0:
            out["per_language"][lang] = {"n": 0, "macro_f1": None}
            out["per_language_per_class_f1"][lang] = {label: None for label in LABELS}
            continue
        out["per_language"][lang] = {
            "n": int(mask.sum()),
            "macro_f1": float(f1_score(y_true[mask], pred_ids[mask],
                                       labels=list(range(len(LABELS))),
                                       average="macro", zero_division=0)),
        }
        out["per_language_per_class_f1"][lang] = {}
        for label, class_id in LABEL2ID.items():
            out["per_language_per_class_f1"][lang][label] = float(
                f1_score(y_true[mask], pred_ids[mask], labels=[class_id],
                         average="macro", zero_division=0)
            )

    for label, class_id in LABEL2ID.items():
        out["per_class"][label] = float(
            f1_score(y_true, pred_ids, labels=[class_id], average="macro", zero_division=0)
        )

    # Per-domain breakdown — needed to demonstrate domain gating actually helps.
    for dom in DOMAINS:
        mask = df["domain_norm"].eq(dom).to_numpy()
        if mask.sum() == 0:
            out["per_domain"][dom] = {"n": 0, "macro_f1": None}
            continue
        out["per_domain"][dom] = {
            "n": int(mask.sum()),
            "macro_f1": float(f1_score(y_true[mask], pred_ids[mask],
                                       labels=list(range(len(LABELS))),
                                       average="macro", zero_division=0)),
        }

    # Per-language x per-domain (rare cells are the hypothesis).
    for lang in LANG_BUCKETS:
        out["per_language_per_domain"][lang] = {}
        for dom in DOMAINS:
            mask = (df["lang_bucket"].eq(lang) & df["domain_norm"].eq(dom)).to_numpy()
            if mask.sum() == 0:
                out["per_language_per_domain"][lang][dom] = {"n": 0, "macro_f1": None}
                continue
            out["per_language_per_domain"][lang][dom] = {
                "n": int(mask.sum()),
                "macro_f1": float(f1_score(y_true[mask], pred_ids[mask],
                                           labels=list(range(len(LABELS))),
                                           average="macro", zero_division=0)),
            }

    return out


def write_predictions(out_path: Path, df: pd.DataFrame, pred_ids: np.ndarray) -> None:
    out = df.copy()
    out["pred_complaint_topic"] = [ID2LABEL[int(x)] for x in pred_ids]
    out["correct"] = out["pred_complaint_topic"].eq(out["label"])
    out.to_csv(out_path, index=False, encoding="utf-8-sig")


def train_one_seed(
    seed: int,
    data: dict[str, pd.DataFrame],
    cfg: dict,
    out_dir: Path,
    device: torch.device,
) -> dict:
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["backbone"])
    train_loader = make_loader(data["train"], tokenizer, cfg["batch_size"], cfg["max_len"], True, seed)
    val_loader = make_loader(data["val"], tokenizer, cfg["batch_size"], cfg["max_len"], False, seed)
    test_loader = make_loader(data["test"], tokenizer, cfg["batch_size"], cfg["max_len"], False, seed)
    audit_loader = make_loader(data["natural_audit"], tokenizer, cfg["batch_size"], cfg["max_len"], False, seed)

    model = DomainGatedClassifier(
        backbone_name=cfg["backbone"],
        num_domains=len(DOMAINS),
        domain_emb_dim=cfg["domain_emb_dim"],
    ).to(device)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(LABELS)),
        y=data["train"]["label_id"].to_numpy(),
    )
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights_tensor)

    optimizer = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total_update_steps = math.ceil(len(train_loader) / cfg["grad_accum"]) * cfg["epochs"]
    warmup_steps = int(total_update_steps * cfg["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_update_steps
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val = -1.0
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history: list[dict] = []

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        epoch_start = time.time()

        for step, batch in enumerate(
            tqdm(train_loader, desc=f"xlmr_domain_gated seed={seed} ep={epoch}"), 1
        ):
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            lang_ids = batch.pop("lang_ids")
            domain_ids = batch.pop("domain_ids")

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                logits = model(**batch, domain_ids=domain_ids, lang_ids=lang_ids)
                loss = loss_fn(logits, labels) / cfg["grad_accum"]

            scaler.scale(loss).backward()
            total_loss += float(loss.detach().cpu()) * cfg["grad_accum"]

            if step % cfg["grad_accum"] == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_pred = predict(model, val_loader, device)
        test_pred = predict(model, test_loader, device)
        val_metrics = compute_eval_metrics(data["val"], val_pred, "val")
        test_metrics = compute_eval_metrics(data["test"], test_pred, "test")

        epoch_row = {
            "epoch": epoch,
            "train_loss": total_loss / max(len(train_loader), 1),
            "val_macro_f1": val_metrics["macro_f1"],
            "test_macro_f1": test_metrics["macro_f1"],
            "seconds": time.time() - epoch_start,
        }
        history.append(epoch_row)
        print(epoch_row)

        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg["patience"]:
                print(f"early stop after epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError(f"No best state captured for seed {seed}.")

    model.load_state_dict(best_state)
    val_pred = predict(model, val_loader, device)
    test_pred = predict(model, test_loader, device)
    audit_pred = predict(model, audit_loader, device)

    val_metrics = compute_eval_metrics(data["val"], val_pred, "val")
    test_metrics = compute_eval_metrics(data["test"], test_pred, "test")
    audit_metrics = compute_eval_metrics(data["natural_audit"], audit_pred, "natural_audit")

    write_predictions(out_dir / "val_predictions.csv", data["val"], val_pred)
    write_predictions(out_dir / "test_predictions.csv", data["test"], test_pred)
    write_predictions(out_dir / "natural_audit_predictions.csv", data["natural_audit"], audit_pred)

    report = classification_report(
        data["test"]["label_id"].to_numpy(),
        test_pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        zero_division=0,
    )
    (out_dir / "classification_report_test.txt").write_text(report, encoding="utf-8")

    torch.save(best_state, out_dir / "best_model_state.pt")

    metrics = {
        "model": "xlmr_domain_gated",
        "seed": seed,
        "backbone": cfg["backbone"],
        "loss_type": "weighted_ce",
        "labels": LABELS,
        "language_buckets": LANG_BUCKETS,
        "domains": DOMAINS,
        "config": cfg,
        "best_epoch": best_epoch,
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
        "natural_audit": audit_metrics,
        "class_weights": {label: float(class_weights_tensor[idx].detach().cpu())
                          for label, idx in LABEL2ID.items()},
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


def load_completed_metrics(seed_dir: Path) -> dict | None:
    required = [
        seed_dir / "metrics.json",
        seed_dir / "val_predictions.csv",
        seed_dir / "test_predictions.csv",
        seed_dir / "natural_audit_predictions.csv",
        seed_dir / "classification_report_test.txt",
        seed_dir / "best_model_state.pt",
    ]
    if not all(path.exists() for path in required):
        return None
    try:
        return json.loads((seed_dir / "metrics.json").read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[resume] Existing outputs found but metrics.json is unreadable: {seed_dir} ({exc})")
        return None


def safe_mean(values: list[float | None]) -> float | None:
    usable = [v for v in values if v is not None]
    return float(statistics.fmean(usable)) if usable else None


def safe_std(values: list[float | None]) -> float | None:
    usable = [v for v in values if v is not None]
    if len(usable) <= 1:
        return 0.0 if usable else None
    return float(statistics.stdev(usable))


def aggregate_results(all_results: list[dict], run_dir: Path) -> None:
    per_seed_rows = []
    for m in all_results:
        per_seed_rows.append({
            "model": m["model"],
            "seed": m["seed"],
            "backbone": m["backbone"],
            "best_epoch": m["best_epoch"],
            "val_macro_f1": m["val"]["macro_f1"],
            "test_macro_f1": m["test"]["macro_f1"],
            "test_accuracy": m["test"]["accuracy"],
            "test_weighted_f1": m["test"]["weighted_f1"],
            "audit_macro_f1": m["natural_audit"]["macro_f1"],
            "audit_accuracy": m["natural_audit"]["accuracy"],
        })
    per_seed_df = pd.DataFrame(per_seed_rows).sort_values(["model", "seed"]).reset_index(drop=True)
    per_seed_df.to_csv(run_dir / "per_seed_summary.csv", index=False, encoding="utf-8-sig")

    aggregate_rows = []
    for model_name, group in per_seed_df.groupby("model", sort=True):
        aggregate_rows.append({
            "model": model_name,
            "n_seeds": int(len(group)),
            "test_macro_f1_mean": group["test_macro_f1"].mean(),
            "test_macro_f1_std": group["test_macro_f1"].std(ddof=1) if len(group) > 1 else 0.0,
            "test_accuracy_mean": group["test_accuracy"].mean(),
            "test_accuracy_std": group["test_accuracy"].std(ddof=1) if len(group) > 1 else 0.0,
            "audit_macro_f1_mean": group["audit_macro_f1"].mean(),
            "audit_macro_f1_std": group["audit_macro_f1"].std(ddof=1) if len(group) > 1 else 0.0,
        })
    pd.DataFrame(aggregate_rows).to_csv(
        run_dir / "aggregate_summary.csv", index=False, encoding="utf-8-sig"
    )

    # Try to load xlmr_baseline per-seed test_macro_f1 from the canonical Round-4
    # multiseed run for paired comparison (must match seed set).
    paired = {}
    baseline_dir_candidates = sorted(
        (RESULTS_ROOT).glob("multiseed_run_*/xlmr_baseline"),
        reverse=True,
    )
    if baseline_dir_candidates:
        baseline_root = baseline_dir_candidates[0]
        baseline_per_seed: dict[int, float] = {}
        for seed_dir in baseline_root.glob("seed_*"):
            try:
                seed = int(seed_dir.name.split("_", 1)[1])
                m = json.loads((seed_dir / "metrics.json").read_text(encoding="utf-8"))
                baseline_per_seed[seed] = float(m["test"]["macro_f1"])
            except Exception:
                continue
        gated_per_seed = {
            int(r["seed"]): float(r["test_macro_f1"])
            for r in per_seed_rows
            if r["model"] == "xlmr_domain_gated"
        }
        common = sorted(set(gated_per_seed) & set(baseline_per_seed))
        if common:
            deltas = [gated_per_seed[s] - baseline_per_seed[s] for s in common]
            paired = {
                "baseline_source": str(baseline_root),
                "seeds_compared": common,
                "test_macro_f1": {
                    "mean_delta": safe_mean(deltas),
                    "std_delta": safe_std(deltas),
                    "wins": int(sum(d > 0 for d in deltas)),
                    "losses": int(sum(d < 0 for d in deltas)),
                    "ties": int(sum(d == 0 for d in deltas)),
                    "deltas": deltas,
                    "baseline_per_seed": {str(s): baseline_per_seed[s] for s in common},
                    "gated_per_seed": {str(s): gated_per_seed[s] for s in common},
                },
            }
    (run_dir / "paired_seed_comparison.json").write_text(
        json.dumps(paired, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Round-4 Domain-Gated XLM-R Multi-Seed Report",
        "",
        f"Run directory: `{run_dir}`",
        "",
        "## Per-seed test macro-F1",
        "",
    ]
    for _, row in per_seed_df.iterrows():
        lines.append(f"- seed={row['seed']}: test={row['test_macro_f1']:.4f}, "
                     f"audit={row['audit_macro_f1']:.4f}")
    lines.append("")
    if aggregate_rows:
        agg = aggregate_rows[0]
        lines.extend([
            "## Aggregate",
            "",
            f"- test macro-F1: `{agg['test_macro_f1_mean']:.4f}` "
            f"± `{agg['test_macro_f1_std']:.4f}` (n_seeds={agg['n_seeds']})",
            f"- audit macro-F1: `{agg['audit_macro_f1_mean']:.4f}` "
            f"± `{agg['audit_macro_f1_std']:.4f}`",
            "",
        ])
    if paired:
        p = paired["test_macro_f1"]
        lines.extend([
            "## Paired vs xlmr_baseline (same seeds)",
            "",
            f"- baseline source: `{paired['baseline_source']}`",
            f"- seeds compared: {paired['seeds_compared']}",
            f"- mean delta (gated - baseline): `{p['mean_delta']:.4f}`",
            f"- wins / losses / ties: `{p['wins']} / {p['losses']} / {p['ties']}`",
            "",
            "Decision rule (pre-registered): Domain-Gated XLM-R may be claimed as a "
            "model improvement only if the paired bootstrap 95% CI on this delta "
            "does not cross zero. Compute that with a separate bootstrap script "
            "after this run completes.",
        ])
    (run_dir / "final_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = {
        "backbone": args.backbone,
        "max_len": args.max_len,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "epochs": args.epochs,
        "patience": args.patience,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "domain_emb_dim": args.domain_emb_dim,
    }
    data = load_data()
    device = resolve_device(args.device)

    print("Round-4 data sizes:")
    for split_name, df in data.items():
        print(f"  {split_name}: {len(df)}")
        dom_counts = df["domain_norm"].value_counts().to_dict()
        print(f"    domains: {dom_counts}")
    print("device:", device)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))
    print("seeds:", args.seeds)
    print("config:", cfg)

    if args.dry_run:
        return

    run_dir = args.out_dir
    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = RESULTS_ROOT / f"domain_gated_run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    for seed in args.seeds:
        seed_dir = run_dir / "xlmr_domain_gated" / f"seed_{seed}"
        if args.resume:
            completed = load_completed_metrics(seed_dir)
            if completed is not None:
                print(f"[resume] Skipping completed run: xlmr_domain_gated seed={seed} -> {seed_dir}")
                all_results.append(completed)
                continue
        print(f"\n===== xlmr_domain_gated | seed={seed} =====")
        metrics = train_one_seed(seed=seed, data=data, cfg=cfg, out_dir=seed_dir, device=device)
        all_results.append(metrics)

    aggregate_results(all_results, run_dir)
    print(f"\nDomain-Gated multi-seed run completed: {run_dir}")


if __name__ == "__main__":
    main()
