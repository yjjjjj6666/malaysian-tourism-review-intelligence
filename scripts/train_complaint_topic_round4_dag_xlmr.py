"""
Train DAG-XLM-R v2-lite for Round-4 complaint topic classification.

This is the P3 model after the P0.5 sanity check showed that domain identity
is trivially predictable from text. The model therefore uses a soft domain
gate but no auxiliary domain loss:

    h_text        = encoder(review)[CLS]
    p_domain      = softmax(DomainPredictor(h_text))
    e_domain_soft = p_domain @ DomainEmbeddingTable
    e_proj        = Linear(e_domain_soft)
    gate          = sigmoid(W_g [h_text ; e_proj])
    h_fused       = gate * h_text + (1 - gate) * e_proj
    logits        = Classifier(h_fused)

Only the complaint-topic weighted CE loss is optimized. The soft domain
predictor is learned through the complaint loss, not through ground-truth
domain supervision.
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
MODEL_NAME = "dag_xlmr_v2_lite"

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

DOMAINS = ["restaurant", "hotel", "attraction", "other_domain"]
DOMAIN2ID = {dom: idx for idx, dom in enumerate(DOMAINS)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        type=str,
        default=str(ROOT / "models" / "my_tourxlm_r"),
        help="TAPT backbone path. Defaults to models/my_tourxlm_r.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 42, 77, 123, 3407])
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--domain-emb-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--save-best-model", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Skip a seed when all expected report outputs already exist.",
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


class DagXlmrV2LiteClassifier(nn.Module):
    """TAPT XLM-R with soft domain inference and gated fusion."""

    def __init__(
        self,
        backbone_name: str,
        num_domains: int,
        domain_emb_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = self.encoder.config.hidden_size
        self.domain_predictor = nn.Linear(hidden, num_domains)
        self.domain_emb = nn.Embedding(num_domains, domain_emb_dim)
        self.domain_proj = nn.Linear(domain_emb_dim, hidden)
        self.gate = nn.Linear(hidden * 2, hidden)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, len(LABELS))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        domain_ids: torch.Tensor | None = None,
        lang_ids: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        return_domain_probs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.encoder(**kwargs)
        h_text = outputs.last_hidden_state[:, 0, :]
        domain_logits = self.domain_predictor(h_text)
        p_domain = F.softmax(domain_logits, dim=-1)
        e_soft = p_domain @ self.domain_emb.weight
        e_proj = self.domain_proj(e_soft)
        gate = torch.sigmoid(self.gate(torch.cat([h_text, e_proj], dim=-1)))
        h_fused = gate * h_text + (1.0 - gate) * e_proj
        logits = self.classifier(self.dropout(h_fused))
        if return_domain_probs:
            return logits, p_domain
        return logits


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
def predict(
    model: DagXlmrV2LiteClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds: list[int] = []
    probs: list[np.ndarray] = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        batch.pop("labels")
        lang_ids = batch.pop("lang_ids")
        domain_ids = batch.pop("domain_ids")
        logits, domain_probs = model(
            **batch,
            domain_ids=domain_ids,
            lang_ids=lang_ids,
            return_domain_probs=True,
        )
        preds.extend(logits.argmax(dim=-1).detach().cpu().numpy().tolist())
        probs.append(domain_probs.detach().cpu().numpy())
    return np.asarray(preds), np.concatenate(probs, axis=0)


def compute_eval_metrics(df: pd.DataFrame, pred_ids: np.ndarray, split_name: str) -> dict:
    y_true = df["label_id"].to_numpy()
    out = {
        "split": split_name,
        "n": int(len(df)),
        "accuracy": float(accuracy_score(y_true, pred_ids)),
        "macro_f1": float(
            f1_score(y_true, pred_ids, labels=list(range(len(LABELS))), average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, pred_ids, labels=list(range(len(LABELS))), average="weighted", zero_division=0)
        ),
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
            "macro_f1": float(
                f1_score(y_true[mask], pred_ids[mask], labels=list(range(len(LABELS))),
                         average="macro", zero_division=0)
            ),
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

    for dom in DOMAINS:
        mask = df["domain_norm"].eq(dom).to_numpy()
        if mask.sum() == 0:
            out["per_domain"][dom] = {"n": 0, "macro_f1": None}
            continue
        out["per_domain"][dom] = {
            "n": int(mask.sum()),
            "macro_f1": float(
                f1_score(y_true[mask], pred_ids[mask], labels=list(range(len(LABELS))),
                         average="macro", zero_division=0)
            ),
        }

    for lang in LANG_BUCKETS:
        out["per_language_per_domain"][lang] = {}
        for dom in DOMAINS:
            mask = (df["lang_bucket"].eq(lang) & df["domain_norm"].eq(dom)).to_numpy()
            if mask.sum() == 0:
                out["per_language_per_domain"][lang][dom] = {"n": 0, "macro_f1": None}
                continue
            out["per_language_per_domain"][lang][dom] = {
                "n": int(mask.sum()),
                "macro_f1": float(
                    f1_score(y_true[mask], pred_ids[mask], labels=list(range(len(LABELS))),
                             average="macro", zero_division=0)
                ),
            }
    return out


def write_predictions(
    out_path: Path,
    df: pd.DataFrame,
    pred_ids: np.ndarray,
    domain_probs: np.ndarray,
) -> None:
    out = df.copy()
    out["pred_complaint_topic"] = [ID2LABEL[int(x)] for x in pred_ids]
    out["correct"] = out["pred_complaint_topic"].eq(out["label"])
    for idx, dom in enumerate(DOMAINS):
        out[f"soft_domain_prob_{dom}"] = domain_probs[:, idx]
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

    model = DagXlmrV2LiteClassifier(
        backbone_name=cfg["backbone"],
        num_domains=len(DOMAINS),
        domain_emb_dim=cfg["domain_emb_dim"],
        dropout=cfg["dropout"],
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

        for step, batch in enumerate(tqdm(train_loader, desc=f"{MODEL_NAME} seed={seed} ep={epoch}"), 1):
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

        val_pred, _ = predict(model, val_loader, device)
        test_pred, _ = predict(model, test_loader, device)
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
    val_pred, val_domain_probs = predict(model, val_loader, device)
    test_pred, test_domain_probs = predict(model, test_loader, device)
    audit_pred, audit_domain_probs = predict(model, audit_loader, device)

    val_metrics = compute_eval_metrics(data["val"], val_pred, "val")
    test_metrics = compute_eval_metrics(data["test"], test_pred, "test")
    audit_metrics = compute_eval_metrics(data["natural_audit"], audit_pred, "natural_audit")

    write_predictions(out_dir / "val_predictions.csv", data["val"], val_pred, val_domain_probs)
    write_predictions(out_dir / "test_predictions.csv", data["test"], test_pred, test_domain_probs)
    write_predictions(out_dir / "natural_audit_predictions.csv", data["natural_audit"], audit_pred, audit_domain_probs)

    report = classification_report(
        data["test"]["label_id"].to_numpy(),
        test_pred,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        zero_division=0,
    )
    (out_dir / "classification_report_test.txt").write_text(report, encoding="utf-8")
    if cfg["save_best_model"]:
        torch.save(best_state, out_dir / "best_model_state.pt")

    metrics = {
        "model": MODEL_NAME,
        "seed": seed,
        "backbone": cfg["backbone"],
        "loss_type": "weighted_ce",
        "architecture": "soft_domain_gate_no_aux_loss",
        "labels": LABELS,
        "language_buckets": LANG_BUCKETS,
        "domains": DOMAINS,
        "config": cfg,
        "best_epoch": best_epoch,
        "history": history,
        "val": val_metrics,
        "test": test_metrics,
        "natural_audit": audit_metrics,
        "class_weights": {
            label: float(class_weights_tensor[idx].detach().cpu())
            for label, idx in LABEL2ID.items()
        },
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
            "test_macro_f1_mean": float(group["test_macro_f1"].mean()),
            "test_macro_f1_std": float(group["test_macro_f1"].std(ddof=1)) if len(group) > 1 else 0.0,
            "test_accuracy_mean": float(group["test_accuracy"].mean()),
            "test_accuracy_std": float(group["test_accuracy"].std(ddof=1)) if len(group) > 1 else 0.0,
            "audit_macro_f1_mean": float(group["audit_macro_f1"].mean()),
            "audit_macro_f1_std": float(group["audit_macro_f1"].std(ddof=1)) if len(group) > 1 else 0.0,
        })
    pd.DataFrame(aggregate_rows).to_csv(
        run_dir / "aggregate_summary.csv", index=False, encoding="utf-8-sig"
    )
    (run_dir / "aggregate_detailed.json").write_text(
        json.dumps({"per_seed": per_seed_rows, "aggregate": aggregate_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# P3 DAG-XLM-R v2-lite Multi-Seed Report",
        "",
        f"Run directory: `{run_dir}`",
        "",
        "Architecture: soft domain inference + gated fusion, no auxiliary domain loss.",
        "",
        "## Per-seed macro-F1",
        "",
    ]
    for _, row in per_seed_df.iterrows():
        lines.append(
            f"- seed={int(row['seed'])}: test={row['test_macro_f1']:.4f}, "
            f"audit={row['audit_macro_f1']:.4f}, best_epoch={int(row['best_epoch'])}"
        )
    lines.append("")
    if aggregate_rows:
        agg = aggregate_rows[0]
        lines.extend([
            "## Aggregate",
            "",
            f"- test macro-F1: `{agg['test_macro_f1_mean']:.4f}` +/- "
            f"`{agg['test_macro_f1_std']:.4f}` (n_seeds={agg['n_seeds']})",
            f"- audit macro-F1: `{agg['audit_macro_f1_mean']:.4f}` +/- "
            f"`{agg['audit_macro_f1_std']:.4f}`",
            "",
            "Run paired bootstrap against the plain XLM-R baseline before making any improvement claim.",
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
        "dropout": args.dropout,
        "save_best_model": args.save_best_model,
    }
    data = load_data()
    device = resolve_device(args.device)

    print("Round-4 data sizes:")
    for split_name, df in data.items():
        print(f"  {split_name}: {len(df)}")
        print(f"    domains: {df['domain_norm'].value_counts().to_dict()}")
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
        run_dir = RESULTS_ROOT / f"dag_xlmr_v2_lite_run_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    for seed in args.seeds:
        seed_dir = run_dir / MODEL_NAME / f"seed_{seed}"
        if args.resume:
            completed = load_completed_metrics(seed_dir)
            if completed is not None:
                print(f"[resume] Skipping completed run: {MODEL_NAME} seed={seed} -> {seed_dir}")
                all_results.append(completed)
                continue
        print(f"\n===== {MODEL_NAME} | seed={seed} =====")
        metrics = train_one_seed(seed=seed, data=data, cfg=cfg, out_dir=seed_dir, device=device)
        all_results.append(metrics)

    aggregate_results(all_results, run_dir)
    print(f"\nP3 DAG-XLM-R v2-lite run completed: {run_dir}")


if __name__ == "__main__":
    main()
