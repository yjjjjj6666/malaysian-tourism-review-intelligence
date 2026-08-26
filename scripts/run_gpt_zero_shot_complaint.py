from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

try:
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "The openai package is required. Install it with: pip install openai"
    ) from exc


SYSTEM_PROMPT = """You are an expert annotator for tourism reviews. Your task is to classify a review into exactly ONE complaint topic category. Output only the single category label, nothing else."""

USER_PROMPT_TEMPLATE = """Classify the following review into EXACTLY ONE of these complaint topic categories:

- food: food/dish/menu/taste quality
- service: staff attitude, waiting time, communication
- facility_condition: physical state, equipment, decor, smell
- cleanliness: hygiene, dirt, pests, mold
- value: price, value for money, expensive
- location_access: location, parking, transportation, hard to find
- other: anything else (booking errors, dress code, etc.)

Output ONLY the single category label (one of: food, service, facility_condition, cleanliness, value, location_access, other), nothing else.

Review:
{text}

Category:"""

LABELS = [
    "food",
    "service",
    "facility_condition",
    "cleanliness",
    "value",
    "location_access",
    "other",
]
VALID_LABELS = set(LABELS)
LANG_BUCKETS = ["en", "zh", "ms_related"]


def normalize_base_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def clean_label(raw: str) -> str | None:
    s = re.sub(r"[^a-z_\s]", "", raw.strip().lower())
    for line in reversed(s.splitlines()):
        line = line.strip()
        if line in VALID_LABELS:
            return line
    words = re.findall(r"[a-z_]+", s.split("\n")[-1] if s else "")
    for word in reversed(words):
        if word in VALID_LABELS:
            return word
    return None


def evaluate_split(df: pd.DataFrame, split: str = "test") -> dict[str, Any]:
    y_true = df["label"].astype(str).to_numpy()
    y_pred = df["pred_complaint_topic"].astype(str).to_numpy()
    out: dict[str, Any] = {
        "split": split,
        "n": int(len(df)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
        "per_language": {},
        "per_class": {},
    }
    for lang in LANG_BUCKETS:
        sub = df[df["lang_bucket"] == lang]
        out["per_language"][lang] = {
            "n": int(len(sub)),
            "macro_f1": (
                float(f1_score(
                    sub["label"].astype(str),
                    sub["pred_complaint_topic"].astype(str),
                    labels=LABELS,
                    average="macro",
                    zero_division=0,
                ))
                if len(sub)
                else None
            ),
        }
    per_class = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    out["per_class"] = {
        label: float(score) for label, score in zip(LABELS, per_class, strict=True)
    }
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gpt-5.4", choices=["gpt-5.5", "gpt-5.4", "gpt-5.4-mini"])
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high", "xhigh"],
        default=None,
        help="Reasoning effort for GPT-5.x models. Pass None for non-reasoning models or default.",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible base URL. Both root and /v1 forms are accepted.",
    )
    parser.add_argument("--dry-run-rows", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--input", type=Path, default=Path("data/complaint_gold_round4/complaint_gold_neg_only_test.csv"))
    parser.add_argument("--rate-limit-sleep", type=float, default=0.2)
    parser.add_argument("--input-cost-per-1m", type=float, default=0.0)
    parser.add_argument("--output-cost-per-1m", type=float, default=0.0)
    return parser.parse_args()


def default_out_dir(model: str, reasoning_effort: str | None) -> Path:
    if model == "gpt-5.4-mini":
        return Path("results/gpt_zero_shot_mini")
    if model == "gpt-5.5":
        suffix = reasoning_effort or "default"
        return Path(f"results/gpt_zero_shot_55_{suffix}")
    if model == "gpt-5.4":
        suffix = f"_{reasoning_effort}" if reasoning_effort else ""
        return Path(f"results/gpt_zero_shot_54{suffix}")
    return Path("results/gpt_zero_shot")


def should_retry_with_extra_body(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "reasoning_effort" in msg
        and any(token in msg for token in ("unknown", "unexpected", "unrecognized", "unsupported"))
    )


def create_completion_with_reasoning_fallback(
    client: OpenAI,
    kwargs: dict[str, Any],
    reasoning_effort: str | None,
):
    try:
        return client.chat.completions.create(**kwargs)
    except TypeError as exc:
        if reasoning_effort is not None and "reasoning_effort" in str(exc):
            fallback = dict(kwargs)
            fallback.pop("reasoning_effort", None)
            fallback["extra_body"] = {"reasoning_effort": reasoning_effort}
            return client.chat.completions.create(**fallback)
        raise
    except Exception as exc:
        if reasoning_effort is not None and should_retry_with_extra_body(exc):
            fallback = dict(kwargs)
            fallback.pop("reasoning_effort", None)
            fallback["extra_body"] = {"reasoning_effort": reasoning_effort}
            return client.chat.completions.create(**fallback)
        raise


def call_model(
    client: OpenAI,
    model: str,
    text: str,
    reasoning_effort: str | None,
    max_retries: int,
    rate_limit_sleep: float,
) -> tuple[str, str, int, float, str | None]:
    prompt = USER_PROMPT_TEMPLATE.format(text=text)
    retries = 0
    latency_ms_total = 0.0
    last_error: str | None = None

    def one_call() -> tuple[str, float]:
        started = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 200 if model == "gpt-5.5" else 10,
        }
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        resp = create_completion_with_reasoning_fallback(client, kwargs, reasoning_effort)
        latency = (time.perf_counter() - started) * 1000.0
        time.sleep(rate_limit_sleep)
        return str(resp.choices[0].message.content or ""), latency

    for api_attempt in range(max_retries + 1):
        try:
            raw, latency_ms = one_call()
            latency_ms_total += latency_ms
            label = clean_label(raw)
            if label is not None:
                return raw, label, retries, latency_ms_total, None

            # Invalid model output: one extra validation retry, then mark other.
            retries += 1
            raw_retry, latency_ms_retry = one_call()
            latency_ms_total += latency_ms_retry
            label_retry = clean_label(raw_retry)
            if label_retry is not None:
                return raw_retry, label_retry, retries, latency_ms_total, None
            return raw_retry, "other", retries, latency_ms_total, "invalid_label"
        except Exception as exc:  # SDK exposes several transport/provider exceptions.
            last_error = repr(exc)
            if api_attempt >= max_retries:
                return "", "other", retries, latency_ms_total, last_error
            retries += 1
            time.sleep(2 ** api_attempt)

    return "", "other", retries, latency_ms_total, last_error


def main() -> int:
    args = parse_args()
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set. Set it in the environment before running.")

    base_url = normalize_base_url(args.base_url)
    client = OpenAI(api_key=api_key, base_url=base_url)

    df = pd.read_csv(args.input)
    df = df[df["lang_group_final"].isin(LANG_BUCKETS)].copy()
    if args.dry_run_rows:
        df = df.head(args.dry_run_rows).copy()

    df["label"] = df["verified_complaint_topic"].astype(str).str.strip()
    df["lang_bucket"] = df["lang_group_final"].astype(str)
    df["domain_norm"] = df["domain"].astype(str).str.strip().str.lower()

    out_dir = args.out_dir or default_out_dir(args.model, args.reasoning_effort)
    seed_dir = out_dir / "seed_0"
    seed_dir.mkdir(parents=True, exist_ok=True)
    error_log = out_dir / "error_log.txt"
    api_log = out_dir / "api_call_log.jsonl"
    error_log.write_text("", encoding="utf-8")
    api_log.write_text("", encoding="utf-8")

    records: list[dict[str, Any]] = []
    n_failed = 0
    n_retried = 0
    started = time.perf_counter()

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        text = str(getattr(row, "text"))
        row_num = getattr(row, "row_num")
        prompt = USER_PROMPT_TEMPLATE.format(text=text)
        raw, pred, retries, latency_ms, error = call_model(
            client=client,
            model=args.model,
            text=text,
            reasoning_effort=args.reasoning_effort,
            max_retries=args.max_retries,
            rate_limit_sleep=args.rate_limit_sleep,
        )
        if args.dry_run_rows:
            print("-" * 80)
            print(f"row_num={row_num}")
            print(f"text[:100]={text[:100]!r}")
            print(f"raw response={raw!r}")
            print(f"parsed label={pred}")

        if retries:
            n_retried += 1
        if error:
            n_failed += 1
            with error_log.open("a", encoding="utf-8") as fh:
                fh.write(f"row_num={row_num}\terror={error}\n")
            if n_failed > 10:
                raise SystemExit("More than 10 rows failed; stopping to prevent wasted API spend.")

        label = str(getattr(row, "label"))
        records.append({
            "row_num": row_num,
            "text": text,
            "label": label,
            "pred_complaint_topic": pred,
            "lang_bucket": str(getattr(row, "lang_bucket")),
            "domain_norm": str(getattr(row, "domain_norm")),
            "correct": bool(label == pred),
        })
        with api_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "row_num": row_num,
                "prompt": prompt,
                "response": raw,
                "parsed_label": pred,
                "retries": retries,
                "latency_ms": latency_ms,
                "error": error,
            }, ensure_ascii=False) + "\n")
        if idx % 25 == 0:
            print(f"Processed {idx}/{len(df)} rows; failed={n_failed}, retried={n_retried}")

    pred_df = pd.DataFrame(records)
    pred_path = seed_dir / "test_predictions.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8")

    elapsed = time.perf_counter() - started
    approx_input_tokens = int(sum((len(str(t)) + len(SYSTEM_PROMPT) + len(USER_PROMPT_TEMPLATE)) / 4 for t in df["text"]))
    approx_output_tokens = int(len(df) * 5)
    estimate_cost = (
        approx_input_tokens / 1_000_000 * args.input_cost_per_1m
        + approx_output_tokens / 1_000_000 * args.output_cost_per_1m
    )
    metrics = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "base_url": base_url,
        "n_test": int(len(pred_df)),
        "n_failed": int(n_failed),
        "n_retried": int(n_retried),
        "labels": LABELS,
        "language_buckets": LANG_BUCKETS,
        "test": evaluate_split(pred_df, "test"),
        "api_estimate_cost_usd": float(estimate_cost),
        "api_estimate_note": (
            "Cost uses optional --input-cost-per-1m/--output-cost-per-1m; "
            "defaults are 0.0 because proxy pricing is not known to this script."
        ),
        "approx_input_tokens": approx_input_tokens,
        "approx_output_tokens": approx_output_tokens,
        "elapsed_seconds": float(elapsed),
    }
    (seed_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote predictions: {pred_path}")
    print(f"Wrote metrics: {seed_dir / 'metrics.json'}")
    print(f"macro-F1: {metrics['test']['macro_f1']:.4f}")
    print(f"accuracy: {metrics['test']['accuracy']:.4f}")
    print(f"failed={n_failed}, retried={n_retried}, elapsed={elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
