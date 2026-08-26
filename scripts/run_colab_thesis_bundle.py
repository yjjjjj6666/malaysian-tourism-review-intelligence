from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    APP_REVIEWS_MASTER_CSV,
    FINAL_MODEL_SUMMARY_CSV,
    MBERT_METRICS_JSON,
    MBERT_TEST_PREDICTIONS_CSV,
    MODEL_COMPARISON_BY_LANGUAGE_CSV,
    RESULTS_DIR,
    XLMR_METRICS_JSON,
    XLMR_TEST_PREDICTIONS_CSV,
)


# `config.py` does not expose the supervised metrics constants, so keep these local.
COMPLAINT_SUPERVISED_METRICS_JSON = RESULTS_DIR / "complaint_state_supervised_metrics.json"
COMPLAINT_SUPERVISED_PREDICTIONS_CSV = RESULTS_DIR / "complaint_state_supervised_predictions.csv"
THEME_SUPERVISED_METRICS_JSON = RESULTS_DIR / "theme_routing_supervised_metrics.json"
THEME_SUPERVISED_PREDICTIONS_CSV = RESULTS_DIR / "theme_routing_supervised_predictions.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-click Colab runner for thesis model experiments and supervised baselines."
    )
    parser.add_argument(
        "--skip-xlmr",
        action="store_true",
        help="Skip GPU XLM-R fine-tuning.",
    )
    parser.add_argument(
        "--skip-mbert",
        action="store_true",
        help="Skip GPU mBERT fine-tuning.",
    )
    parser.add_argument(
        "--skip-supervised",
        action="store_true",
        help="Skip complaint-state and theme-routing supervised baseline training.",
    )
    parser.add_argument(
        "--skip-dashboard",
        action="store_true",
        help="Do not score or publish dashboard predictions during the transformer run.",
    )
    parser.add_argument(
        "--publish-dashboard",
        action="store_true",
        help="Publish dashboard predictions to the processed dashboard dataset and app review master.",
    )
    parser.add_argument(
        "--dashboard-model",
        choices=["xlmr", "mbert"],
        default="mbert",
        help="Which model to publish if --publish-dashboard is used.",
    )
    parser.add_argument(
        "--use-language-balanced-train",
        action="store_true",
        default=True,
        help="Use train_language_balanced.csv for transformer training.",
    )
    parser.add_argument(
        "--force-rebuild-balanced-train",
        action="store_true",
        help="Rebuild train_language_balanced.csv even if it already exists.",
    )
    parser.add_argument(
        "--num-train-epochs",
        type=int,
        default=3,
        help="Epoch count for GPU transformer training.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
        help="Learning rate for GPU transformer training.",
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=4,
        help="Per-device train batch size.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=8,
        help="Per-device eval batch size.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Tokenizer truncation length.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for transformer training.",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Optional label smoothing for transformer training.",
    )
    parser.add_argument(
        "--neutral-oversample-factor",
        type=float,
        default=1.0,
        help="Duplicate neutral rows before fine-tuning. Example: 2.0 or 3.0.",
    )
    parser.add_argument(
        "--label-floor-ratio",
        type=float,
        default=0.0,
        help="Oversample labels up to this ratio of the largest label count.",
    )
    parser.add_argument(
        "--language-floor-ratio",
        type=float,
        default=0.0,
        help="Oversample language groups up to this ratio of the largest language group.",
    )
    parser.add_argument(
        "--output-tag",
        default="",
        help="Optional suffix for the exported results bundle directory.",
    )
    return parser.parse_args()


def run_command(step_name: str, command: list[str]) -> None:
    print(f"\n=== {step_name} ===")
    print("COMMAND:", " ".join(str(item) for item in command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def load_json(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def maybe_copy(src: Path, dst_dir: Path) -> None:
    if not src.exists():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_dir / src.name)


def transformer_summary_row(name: str, payload: dict[str, object] | None) -> dict[str, object]:
    if not payload:
        return {
            "model": name,
            "test_accuracy": None,
            "test_macro_f1": None,
            "test_weighted_f1": None,
            "test_neutral_f1": None,
        }
    test_report = payload.get("test_report") or {}
    if isinstance(test_report, dict):
        neutral_f1 = float((test_report.get("neu") or {}).get("f1-score", 0.0))
    else:
        neutral_f1 = None
    return {
        "model": name,
        "test_accuracy": payload.get("test_accuracy"),
        "test_macro_f1": payload.get("test_macro_f1"),
        "test_weighted_f1": payload.get("test_weighted_f1"),
        "test_neutral_f1": neutral_f1,
    }


def classical_summary_row(name: str, payload: dict[str, object] | None) -> dict[str, object]:
    if not payload:
        return {"model": name, "accuracy": None, "macro_f1": None, "weighted_f1": None}
    return {
        "model": name,
        "accuracy": payload.get("accuracy"),
        "macro_f1": payload.get("macro_f1"),
        "weighted_f1": payload.get("weighted_f1"),
    }


def build_summary_md(
    output_dir: Path,
    *,
    xlmr_payload: dict[str, object] | None,
    mbert_payload: dict[str, object] | None,
    complaint_payload: dict[str, object] | None,
    theme_payload: dict[str, object] | None,
) -> str:
    lines = [
        "# Colab Thesis Bundle Summary",
        "",
        f"- Bundle directory: `{output_dir}`",
        "",
        "## Transformer Results",
        "",
    ]
    for row in [
        transformer_summary_row("XLM-R", xlmr_payload),
        transformer_summary_row("mBERT", mbert_payload),
    ]:
        lines.append(
            f"- {row['model']}: test_accuracy `{row['test_accuracy']}`, "
            f"test_macro_f1 `{row['test_macro_f1']}`, "
            f"test_weighted_f1 `{row['test_weighted_f1']}`, "
            f"test_neutral_f1 `{row['test_neutral_f1']}`"
        )
    lines += [
        "",
        "## Supervised Complaint Baselines",
        "",
    ]
    for row in [
        classical_summary_row("Complaint-State Supervised Baseline", complaint_payload),
        classical_summary_row("Theme-Routing Supervised Baseline", theme_payload),
    ]:
        lines.append(
            f"- {row['model']}: accuracy `{row['accuracy']}`, "
            f"macro_f1 `{row['macro_f1']}`, weighted_f1 `{row['weighted_f1']}`"
        )
    lines += [
        "",
        "## Key Files",
        "",
        "- `final_model_summary.csv`",
        "- `model_comparison_by_language.csv`",
        "- `xlmr_metrics.json`",
        "- `mbert_metrics.json`",
        "- `complaint_state_supervised_metrics.json`",
        "- `theme_routing_supervised_metrics.json`",
        "- `run_manifest.json`",
        "",
        "## Next Thesis Actions",
        "",
        "- Use the transformer metrics and `final_model_summary.csv` to update the sentiment model section.",
        "- Use the supervised complaint-state and theme-routing metrics as explicit baselines in the complaint-analysis section.",
        "- If theme macro-F1 remains too weak for journal use, the next GPU step is a supervised transformer theme classifier rather than more wording changes.",
    ]
    return "\n".join(lines)


def main() -> int:
    args = parse_args()

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = f"_{args.output_tag}" if args.output_tag else ""
    bundle_dir = RESULTS_DIR / f"colab_thesis_bundle_{timestamp}{suffix}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "timestamp": timestamp,
        "project_root": str(PROJECT_ROOT),
        "arguments": vars(args),
        "steps": [],
    }

    try:
        run_command(
            "Train classical sentiment baselines",
            [sys.executable, "pipelines/04_train_baselines.py"],
        )
        manifest["steps"].append("04_train_baselines")

        balanced_train_path = PROJECT_ROOT / "data" / "processed" / "train_language_balanced.csv"
        if args.use_language_balanced_train and (
            args.force_rebuild_balanced_train or not balanced_train_path.exists()
        ):
            run_command(
                "Build language-balanced train split",
                [sys.executable, "pipelines/15_build_language_balanced_train.py"],
            )
            manifest["steps"].append("15_build_language_balanced_train")

        needs_transformer_step = (not args.skip_xlmr) or (not args.skip_mbert) or args.publish_dashboard
        if needs_transformer_step:
            transformer_cmd = [sys.executable, "pipelines/05_finetune_transformers.py"]
            if args.use_language_balanced_train:
                transformer_cmd.append("--use-language-balanced-train")
            if not args.skip_xlmr:
                transformer_cmd.append("--train-xlmr")
            if not args.skip_mbert:
                transformer_cmd.append("--train-mbert")
            if not args.skip_dashboard:
                transformer_cmd.append("--predict-dashboard")
            if args.publish_dashboard:
                transformer_cmd.extend(
                    ["--publish-dashboard-predictions", "--dashboard-model", args.dashboard_model]
                )
            transformer_cmd.extend(
                [
                    "--num-train-epochs",
                    str(args.num_train_epochs),
                    "--learning-rate",
                    str(args.learning_rate),
                    "--train-batch-size",
                    str(args.train_batch_size),
                    "--eval-batch-size",
                    str(args.eval_batch_size),
                    "--gradient-accumulation-steps",
                    str(args.gradient_accumulation_steps),
                    "--max-length",
                    str(args.max_length),
                    "--seed",
                    str(args.seed),
                    "--label-smoothing",
                    str(args.label_smoothing),
                    "--neutral-oversample-factor",
                    str(args.neutral_oversample_factor),
                    "--label-floor-ratio",
                    str(args.label_floor_ratio),
                    "--language-floor-ratio",
                    str(args.language_floor_ratio),
                ]
            )
            run_command("Fine-tune transformer models", transformer_cmd)
            manifest["steps"].append("05_finetune_transformers")

        if not args.skip_supervised:
            run_command(
                "Train supervised complaint-state baseline",
                [sys.executable, "pipelines/19_train_complaint_state_supervised.py"],
            )
            run_command(
                "Train supervised theme-routing baseline",
                [sys.executable, "pipelines/20_train_theme_routing_supervised.py"],
            )
            manifest["steps"].extend(
                ["19_train_complaint_state_supervised", "20_train_theme_routing_supervised"]
            )

        xlmr_payload = load_json(XLMR_METRICS_JSON)
        mbert_payload = load_json(MBERT_METRICS_JSON)
        complaint_payload = load_json(COMPLAINT_SUPERVISED_METRICS_JSON)
        theme_payload = load_json(THEME_SUPERVISED_METRICS_JSON)

        artifacts_dir = bundle_dir / "artifacts"
        for path in [
            FINAL_MODEL_SUMMARY_CSV,
            MODEL_COMPARISON_BY_LANGUAGE_CSV,
            XLMR_METRICS_JSON,
            MBERT_METRICS_JSON,
            XLMR_TEST_PREDICTIONS_CSV,
            MBERT_TEST_PREDICTIONS_CSV,
            COMPLAINT_SUPERVISED_METRICS_JSON,
            COMPLAINT_SUPERVISED_PREDICTIONS_CSV,
            THEME_SUPERVISED_METRICS_JSON,
            THEME_SUPERVISED_PREDICTIONS_CSV,
            APP_REVIEWS_MASTER_CSV,
        ]:
            maybe_copy(path, artifacts_dir)

        summary_md = build_summary_md(
            bundle_dir,
            xlmr_payload=xlmr_payload,
            mbert_payload=mbert_payload,
            complaint_payload=complaint_payload,
            theme_payload=theme_payload,
        )
        (bundle_dir / "run_summary.md").write_text(summary_md, encoding="utf-8")
        (bundle_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        zip_path = bundle_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in bundle_dir.rglob("*"):
                if file_path.is_file():
                    zf.write(file_path, file_path.relative_to(bundle_dir.parent))

        print("\nCompleted bundle run.")
        print("Bundle directory:", bundle_dir)
        print("Bundle zip:", zip_path)
        print((bundle_dir / "run_summary.md").read_text(encoding="utf-8"))
        return 0
    except subprocess.CalledProcessError as exc:
        manifest["failed_command"] = exc.cmd
        manifest["returncode"] = exc.returncode
        (bundle_dir / "run_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
