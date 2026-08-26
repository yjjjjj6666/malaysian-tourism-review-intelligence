from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd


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


COMPLAINT_SUPERVISED_METRICS_JSON = RESULTS_DIR / "complaint_state_supervised_metrics.json"
COMPLAINT_SUPERVISED_PREDICTIONS_CSV = RESULTS_DIR / "complaint_state_supervised_predictions.csv"
THEME_SUPERVISED_METRICS_JSON = RESULTS_DIR / "theme_routing_supervised_metrics.json"
THEME_SUPERVISED_PREDICTIONS_CSV = RESULTS_DIR / "theme_routing_supervised_predictions.csv"

MBERT_CLAUSE_SUMMARY_CSV = RESULTS_DIR / "mbert_clause_vs_review_summary.csv"
MBERT_CLAUSE_BY_LANGUAGE_CSV = RESULTS_DIR / "mbert_clause_vs_review_by_language.csv"
MBERT_THREE_VARIANT_SUMMARY_CSV = RESULTS_DIR / "mbert_three_variant_summary.csv"
MBERT_THREE_VARIANT_BY_LANGUAGE_CSV = RESULTS_DIR / "mbert_three_variant_by_language.csv"
MBERT_THREE_VARIANT_SUMMARY_MD = RESULTS_DIR / "mbert_three_variant_summary.md"
MBERT_ENHANCEMENT_ANALYSIS_MD = RESULTS_DIR / "mbert_enhancement_analysis.md"
MBERT_ENHANCEMENT_ERROR_CASES_CSV = RESULTS_DIR / "mbert_enhancement_error_cases.csv"
MBERT_VAL_CLAUSE_PREDICTIONS_CSV = RESULTS_DIR / "mbert_validation_clause_weighted_predictions.csv"
MBERT_TEST_CLAUSE_PREDICTIONS_CSV = RESULTS_DIR / "mbert_test_clause_weighted_predictions.csv"
MBERT_VAL_CONTRAST_PREDICTIONS_CSV = RESULTS_DIR / "mbert_validation_contrast_blend_predictions.csv"
MBERT_TEST_CONTRAST_PREDICTIONS_CSV = RESULTS_DIR / "mbert_test_contrast_blend_predictions.csv"
MBERT_THREE_VARIANT_FIGURE = RESULTS_DIR / "figures" / "mbert_three_variant_comparison.png"

EXACT_STUDY_DIR = RESULTS_DIR / "selected_backbone_exact_study"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Strict one-click Colab runner for the full thesis evidence chain: main benchmark, mBERT enhancements, exact study, and supervised complaint baselines."
    )
    parser.add_argument("--use-language-balanced-train", action="store_true", default=True)
    parser.add_argument("--force-rebuild-balanced-train", action="store_true")
    parser.add_argument("--skip-supervised", action="store_true")
    parser.add_argument("--predict-dashboard", action="store_true")
    parser.add_argument("--publish-dashboard", action="store_true")
    parser.add_argument("--dashboard-model", choices=["xlmr", "mbert"], default="mbert")
    parser.add_argument("--num-train-epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--neutral-oversample-factor", type=float, default=1.0)
    parser.add_argument("--label-floor-ratio", type=float, default=0.0)
    parser.add_argument("--language-floor-ratio", type=float, default=0.0)
    parser.add_argument("--exact-num-train-epochs", type=int, default=2)
    parser.add_argument("--exact-learning-rate", type=float, default=1e-5)
    parser.add_argument("--output-tag", default="")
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


def maybe_copytree(src: Path, dst_dir: Path) -> None:
    if not src.exists():
        return
    target = dst_dir / src.name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(src, target)


def benchmark_section() -> list[str]:
    lines = ["## Main Benchmark", ""]
    if not FINAL_MODEL_SUMMARY_CSV.exists():
        lines.append("- `final_model_summary.csv` not found.")
        return lines

    df = pd.read_csv(FINAL_MODEL_SUMMARY_CSV)
    for _, row in df.iterrows():
        lines.append(
            f"- {row['Model']}: test_accuracy `{row['Test_Accuracy']}`, "
            f"test_macro_f1 `{row['Test_Macro_F1']}`, neutral_test_f1 `{row['Neu_Test_F1']}`"
        )
    if not df.empty:
        best = df.sort_values("Test_Macro_F1", ascending=False).iloc[0]
        lines += [
            "",
            f"- Strict benchmark best by held-out macro-F1: `{best['Model']}` with `{best['Test_Macro_F1']}`.",
        ]
    return lines


def local_enhancement_section() -> list[str]:
    lines = ["## Local mBERT Enhancement Chain", ""]
    if MBERT_THREE_VARIANT_SUMMARY_CSV.exists():
        df = pd.read_csv(MBERT_THREE_VARIANT_SUMMARY_CSV)
        for _, row in df[df["Split"].astype(str) == "Test"].iterrows():
            lines.append(
                f"- {row['Model_Variant']}: accuracy `{row['accuracy']}`, macro_f1 `{row['macro_f1']}`, neutral_f1 `{row['neutral_f1']}`"
            )
    else:
        lines.append("- `mbert_three_variant_summary.csv` not found.")

    if MBERT_ENHANCEMENT_ANALYSIS_MD.exists():
        lines += [
            "",
            "- `mbert_enhancement_analysis.md` was generated for pairwise contrast-versus-plain interpretation.",
        ]
    return lines


def exact_study_section() -> list[str]:
    lines = ["## Exact Backbone Study", ""]
    summary_csv = EXACT_STUDY_DIR / "selected_backbone_exact_summary.csv"
    if not summary_csv.exists():
        lines.append("- `selected_backbone_exact_summary.csv` not found.")
        return lines

    df = pd.read_csv(summary_csv)
    for _, row in df.iterrows():
        lines.append(
            f"- {row['Model_Variant']}: test_accuracy `{row['Test_Accuracy']}`, "
            f"test_macro_f1 `{row['Test_Macro_F1']}`, test_neutral_f1 `{row['Test_Neutral_F1']}`"
        )
    return lines


def complaint_section() -> list[str]:
    lines = ["## Complaint Baselines", ""]
    complaint_payload = load_json(COMPLAINT_SUPERVISED_METRICS_JSON)
    theme_payload = load_json(THEME_SUPERVISED_METRICS_JSON)

    if complaint_payload:
        lines.append(
            f"- Complaint-state supervised baseline: accuracy `{complaint_payload['accuracy']}`, macro_f1 `{complaint_payload['macro_f1']}`, weighted_f1 `{complaint_payload['weighted_f1']}`"
        )
    else:
        lines.append("- Complaint-state supervised baseline not found.")
    if theme_payload:
        lines.append(
            f"- Theme-routing supervised baseline: accuracy `{theme_payload['accuracy']}`, macro_f1 `{theme_payload['macro_f1']}`, weighted_f1 `{theme_payload['weighted_f1']}`"
        )
    else:
        lines.append("- Theme-routing supervised baseline not found.")
    return lines


def recommendation_section() -> list[str]:
    lines = ["## Strict Recommendation", ""]
    benchmark_df = pd.read_csv(FINAL_MODEL_SUMMARY_CSV) if FINAL_MODEL_SUMMARY_CSV.exists() else pd.DataFrame()
    local_df = pd.read_csv(MBERT_THREE_VARIANT_SUMMARY_CSV) if MBERT_THREE_VARIANT_SUMMARY_CSV.exists() else pd.DataFrame()
    exact_df = pd.read_csv(EXACT_STUDY_DIR / "selected_backbone_exact_summary.csv") if (EXACT_STUDY_DIR / "selected_backbone_exact_summary.csv").exists() else pd.DataFrame()

    if not benchmark_df.empty:
        benchmark_best = benchmark_df.sort_values("Test_Macro_F1", ascending=False).iloc[0]
        lines.append(
            f"- Best overall benchmark model: `{benchmark_best['Model']}` with held-out macro-F1 `{benchmark_best['Test_Macro_F1']}`."
        )
    if not local_df.empty:
        local_test = local_df[local_df["Split"].astype(str) == "Test"].copy()
        if not local_test.empty:
            local_best = local_test.sort_values("macro_f1", ascending=False).iloc[0]
            lines.append(
                f"- Best local mBERT enhancement: `{local_best['Model_Variant']}` with held-out macro-F1 `{local_best['macro_f1']}` and neutral-F1 `{local_best['neutral_f1']}`."
            )
    if not exact_df.empty:
        exact_best = exact_df.sort_values("Test_Macro_F1", ascending=False).iloc[0]
        lines.append(
            f"- Best exact backbone variant: `{exact_best['Model_Variant']}` with held-out macro-F1 `{exact_best['Test_Macro_F1']}`."
        )
    lines += [
        "",
        "- Use the strict benchmark table for the main sentiment comparison chapter.",
        "- Use the local contrast chain and exact focal chain as separate, explicitly named enhancement studies.",
        "- Do not collapse the benchmark winner and the best mBERT enhancement into one unsupported claim; report them separately if they differ.",
    ]
    return lines


def build_summary_md(bundle_dir: Path, manifest: dict[str, object]) -> str:
    lines = [
        "# Strict Colab Thesis Bundle Summary",
        "",
        f"- Bundle directory: `{bundle_dir}`",
        "",
    ]
    for section in [
        benchmark_section(),
        local_enhancement_section(),
        exact_study_section(),
        complaint_section(),
        recommendation_section(),
    ]:
        lines.extend(section)
        lines.append("")
    lines += [
        "## Manifest",
        "",
        "```json",
        json.dumps(manifest, ensure_ascii=False, indent=2),
        "```",
    ]
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    suffix = f"_{args.output_tag}" if args.output_tag else ""
    bundle_dir = RESULTS_DIR / f"colab_thesis_strict_bundle_{timestamp}{suffix}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "timestamp": timestamp,
        "project_root": str(PROJECT_ROOT),
        "arguments": vars(args),
        "steps": [],
    }

    try:
        run_command("Train classical sentiment baselines", [sys.executable, "pipelines/04_train_baselines.py"])
        manifest["steps"].append("04_train_baselines")

        balanced_train_path = PROJECT_ROOT / "data" / "processed" / "train_language_balanced.csv"
        if args.use_language_balanced_train and (args.force_rebuild_balanced_train or not balanced_train_path.exists()):
            run_command("Build language-balanced train split", [sys.executable, "pipelines/15_build_language_balanced_train.py"])
            manifest["steps"].append("15_build_language_balanced_train")

        transformer_cmd = [sys.executable, "pipelines/05_finetune_transformers.py"]
        if args.use_language_balanced_train:
            transformer_cmd.append("--use-language-balanced-train")
        transformer_cmd.extend(
            [
                "--train-xlmr",
                "--train-mbert",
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
        if args.predict_dashboard:
            transformer_cmd.append("--predict-dashboard")
        if args.publish_dashboard:
            transformer_cmd.extend(["--predict-dashboard", "--publish-dashboard-predictions", "--dashboard-model", args.dashboard_model])

        run_command("Strict transformer benchmark run", transformer_cmd)
        manifest["steps"].append("05_finetune_transformers")

        run_command("mBERT clause-level comparison", [sys.executable, "pipelines/34_compare_mbert_clause_vs_review.py"])
        manifest["steps"].append("34_compare_mbert_clause_vs_review")

        run_command("mBERT local contrast-aware blend study", [sys.executable, "pipelines/37_compare_mbert_review_clause_contrast.py"])
        manifest["steps"].append("37_compare_mbert_review_clause_contrast")

        run_command("mBERT local enhancement interpretation", [sys.executable, "pipelines/39_mbert_enhancement_analysis.py"])
        manifest["steps"].append("39_mbert_enhancement_analysis")

        exact_cmd = [
            sys.executable,
            "pipelines/46_run_selected_backbone_exact_study.py",
            "--seed",
            str(args.seed),
            "--max-length",
            str(args.max_length),
            "--num-train-epochs",
            str(args.exact_num_train_epochs),
            "--learning-rate",
            str(args.exact_learning_rate),
            "--train-batch-size",
            str(args.train_batch_size),
            "--eval-batch-size",
            str(args.eval_batch_size),
            "--gradient-accumulation-steps",
            str(args.gradient_accumulation_steps),
        ]
        run_command("Selected backbone exact focal/contrast study", exact_cmd)
        manifest["steps"].append("46_run_selected_backbone_exact_study")

        if not args.skip_supervised:
            run_command("Train supervised complaint-state baseline", [sys.executable, "pipelines/19_train_complaint_state_supervised.py"])
            run_command("Train supervised theme-routing baseline", [sys.executable, "pipelines/20_train_theme_routing_supervised.py"])
            manifest["steps"].extend(["19_train_complaint_state_supervised", "20_train_theme_routing_supervised"])

        artifacts_dir = bundle_dir / "artifacts"
        artifact_files = [
            FINAL_MODEL_SUMMARY_CSV,
            MODEL_COMPARISON_BY_LANGUAGE_CSV,
            XLMR_METRICS_JSON,
            MBERT_METRICS_JSON,
            XLMR_TEST_PREDICTIONS_CSV,
            MBERT_TEST_PREDICTIONS_CSV,
            MBERT_CLAUSE_SUMMARY_CSV,
            MBERT_CLAUSE_BY_LANGUAGE_CSV,
            MBERT_THREE_VARIANT_SUMMARY_CSV,
            MBERT_THREE_VARIANT_BY_LANGUAGE_CSV,
            MBERT_THREE_VARIANT_SUMMARY_MD,
            MBERT_ENHANCEMENT_ANALYSIS_MD,
            MBERT_ENHANCEMENT_ERROR_CASES_CSV,
            MBERT_VAL_CLAUSE_PREDICTIONS_CSV,
            MBERT_TEST_CLAUSE_PREDICTIONS_CSV,
            MBERT_VAL_CONTRAST_PREDICTIONS_CSV,
            MBERT_TEST_CONTRAST_PREDICTIONS_CSV,
            MBERT_THREE_VARIANT_FIGURE,
            COMPLAINT_SUPERVISED_METRICS_JSON,
            COMPLAINT_SUPERVISED_PREDICTIONS_CSV,
            THEME_SUPERVISED_METRICS_JSON,
            THEME_SUPERVISED_PREDICTIONS_CSV,
            APP_REVIEWS_MASTER_CSV,
        ]
        for path in artifact_files:
            maybe_copy(path, artifacts_dir)
        maybe_copytree(EXACT_STUDY_DIR, artifacts_dir)

        summary_md = build_summary_md(bundle_dir, manifest)
        (bundle_dir / "run_summary.md").write_text(summary_md, encoding="utf-8")
        (bundle_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        zip_path = bundle_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for file_path in bundle_dir.rglob("*"):
                if file_path.is_file():
                    zf.write(file_path, file_path.relative_to(bundle_dir.parent))

        print("\nCompleted strict bundle run.")
        print("Bundle directory:", bundle_dir)
        print("Bundle zip:", zip_path)
        print((bundle_dir / "run_summary.md").read_text(encoding="utf-8"))
        return 0
    except subprocess.CalledProcessError as exc:
        manifest["failed_command"] = exc.cmd
        manifest["returncode"] = exc.returncode
        (bundle_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
