from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import RESULTS_DIR, ensure_phase1_dirs
from pipelines.common import PipelineSpec, build_parser, print_spec


PACKAGE_ROOT = RESULTS_DIR / "teacher_gpt_review_package_2026-04-10"
PACKAGE_ZIP = RESULTS_DIR / "teacher_gpt_review_package_2026-04-10.zip"
OVERVIEW_DIR = PACKAGE_ROOT / "01_overview"
CORE_DIR = PACKAGE_ROOT / "02_core_results"
EVAL_DIR = PACKAGE_ROOT / "03_evaluation_and_figures"
TEST_DIR = PACKAGE_ROOT / "04_testing"
REPORT_DIR = PACKAGE_ROOT / "05_reports_and_updates"

SNAPSHOT_JSON = RESULTS_DIR / "final_frozen_snapshot.json"
SNAPSHOT_MD = RESULTS_DIR / "final_frozen_snapshot.md"
SNAPSHOT_CSV = RESULTS_DIR / "final_frozen_snapshot.csv"
TEST_RESULTS_JSON = PROJECT_ROOT / "software_testing" / "test_execution_results.json"
THEME_ROUTING_METRICS_JSON = RESULTS_DIR / "eval" / "theme_routing_eval_metrics.json"
THEME_ROUTING_SAMPLE_CSV = RESULTS_DIR / "eval" / "theme_routing_eval_sample.csv"
THEME_ROUTING_TEMPLATE_CSV = RESULTS_DIR / "eval" / "theme_routing_eval_manual_review_template.csv"
THEME_ROUTING_GUIDE_MD = RESULTS_DIR / "eval" / "theme_routing_eval_review_guide.md"
THEME_ROUTING_SUMMARY_MD = RESULTS_DIR / "eval" / "theme_routing_eval_summary.md"
THEME_ROUTING_REVIEWED_CSV = RESULTS_DIR / "eval" / "theme_routing_eval_reviewed.csv"
THEME_ROUTING_REPORT_MD = RESULTS_DIR / "eval" / "theme_routing_eval_report.md"
THEME_ROUTING_CONFUSION_CSV = RESULTS_DIR / "eval" / "theme_routing_eval_confusion_matrix.csv"
THEME_ROUTING_DISAGREEMENTS_CSV = RESULTS_DIR / "eval" / "theme_routing_eval_disagreements.csv"


SPEC = PipelineSpec(
    name="23_build_teacher_review_package",
    description="Assemble a supervisor/GPT-ready review package from the current frozen snapshot, evaluation assets, and testing materials.",
    notebook_sections=(
        "Final packaging: curate one teacher-facing package with overview, metrics, evaluation evidence, testing, and reports",
    ),
    inputs=(
        SNAPSHOT_JSON,
        SNAPSHOT_MD,
        TEST_RESULTS_JSON,
        PROJECT_ROOT / "FINAL_REPORT_PACKAGE.md",
    ),
    outputs=(
        PACKAGE_ROOT / "TEACHER_REVIEW_SUMMARY_EN.md",
        OVERVIEW_DIR / "README_FIRST_EN.md",
        PACKAGE_ZIP,
    ),
)


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _theme_review_is_current(sample_path: Path, reviewed_path: Path) -> bool:
    if not sample_path.exists() or not reviewed_path.exists():
        return False
    try:
        sample_df = pd.read_csv(sample_path, encoding="utf-8-sig")
        reviewed_df = pd.read_csv(reviewed_path, encoding="utf-8-sig")
    except Exception:
        return False
    key_cols = ["eval_row_id", "review_id", "broad_theme", "text"]
    if any(column not in sample_df.columns for column in key_cols):
        return False
    if any(column not in reviewed_df.columns for column in key_cols):
        return False
    sample_keys = sample_df[key_cols].fillna("").astype(str).reset_index(drop=True)
    reviewed_keys = reviewed_df[key_cols].fillna("").astype(str).reset_index(drop=True)
    return sample_keys.equals(reviewed_keys)


def _package_manifest(snapshot: dict[str, object], file_count: int) -> dict[str, object]:
    return {
        "package_date": snapshot.get("frozen_snapshot_date"),
        "frozen_operational_model": snapshot.get("frozen_operational_model"),
        "strongest_current_classifier": snapshot.get("strongest_current_classifier"),
        "dashboard_rows": snapshot.get("data_snapshot", {}).get("dashboard_rows"),
        "software_testing": snapshot.get("software_testing", {}),
        "sections": {
            "01_overview": "navigation, snapshot rule, and review guidance",
            "02_core_results": "current model metrics and exported system outputs",
            "03_evaluation_and_figures": "evaluation tables, figures, neutral analysis, and theme-routing review pack",
            "04_testing": "software testing reports, execution log, test cases, and UAT checklist",
            "05_reports_and_updates": "final package note, supervisor updates, and source-expansion reports",
        },
        "file_count": file_count,
    }


def _build_overview_docs(snapshot: dict[str, object], theme_eval: dict[str, object] | None) -> tuple[str, str, str, str]:
    data_snapshot = snapshot.get("data_snapshot", {})
    platform_counts = data_snapshot.get("platform_counts", {})
    language_counts = data_snapshot.get("language_counts", {})
    frozen = snapshot.get("frozen_operational_metrics", {})
    strongest = snapshot.get("current_standalone_metrics", {})
    testing = snapshot.get("software_testing", {})
    theme_eval_block = ""
    theme_eval_fast_fact = ""
    theme_eval_teacher_block = "- Theme-routing manual review pack prepared: `03_evaluation_and_figures/theme_routing_eval_manual_review_template.csv`"
    theme_eval_boundary = "- The theme-routing review pack is prepared, but it still needs manual annotation if a reviewed score table is required."
    if theme_eval:
        completed = int(theme_eval.get("completed_rows", 0))
        total = int(theme_eval.get("total_rows", 0))
        acceptable_rate = float(theme_eval.get("acceptable_rate", 0.0))
        strict_accuracy = float(theme_eval.get("strict_theme_accuracy", 0.0))
        macro_f1 = float(theme_eval.get("macro_f1", 0.0))
        theme_eval_fast_fact = f"- Theme-routing manual spot-check: `{completed}/{total}` reviewed, acceptable rate `{acceptable_rate:.4f}`\n"
        theme_eval_block = f"""
## Theme-Routing Manual Spot-Check

- Reviewed rows: `{completed}/{total}`
- Acceptable rate: `{acceptable_rate:.4f}`
- Strict theme accuracy: `{strict_accuracy:.4f}`
- Macro-F1: `{macro_f1:.4f}`
"""
        theme_eval_teacher_block = (
            f"- Theme-routing manual spot-check: acceptable rate `{acceptable_rate:.4f}`, "
            f"strict accuracy `{strict_accuracy:.4f}`, macro-F1 `{macro_f1:.4f}`"
        )
        theme_eval_boundary = "- Theme-routing now has a manual spot-check result, but it should still be described as a reviewed support analysis rather than a full gold-standard supervised benchmark."

    readme_en = f"""# Review Package Guide

This package contains the current curated materials that are most useful for supervisor review or for asking GPT for targeted advice.

## Snapshot Rule

- Frozen operational dashboard/export snapshot: `{snapshot.get('frozen_operational_model')}`
- Strongest current standalone classifier on the same held-out split: `{snapshot.get('strongest_current_classifier')}`

This distinction is intentional. The downstream exported system assets remain tied to the current frozen operational snapshot for package consistency, while classifier comparison is refreshed separately on the same held-out split for fairness.

## Fast Facts

- Dashboard rows: `{data_snapshot.get('dashboard_rows')}`
- Google Play: `{platform_counts.get('google_play', 0)}`
- Tripadvisor: `{platform_counts.get('tripadvisor', 0)}`
- Google Reviews: `{platform_counts.get('google_reviews', 0)}`
- English: `{language_counts.get('en', 0)}`
- Chinese: `{language_counts.get('zh', 0)}`
- Malay: `{language_counts.get('ms', 0)}`
- Mixed: `{language_counts.get('mixed', 0)}`
- Software tests passed: `{testing.get('passed', 0)}/{testing.get('total', 0)}`
{theme_eval_fast_fact}

## Current Frozen Operational Snapshot

- Model: `{frozen.get('model')}`
- Test Accuracy: `{float(frozen.get('test_accuracy', 0.0)):.4f}`
- Test Macro-F1: `{float(frozen.get('test_macro_f1', 0.0)):.4f}`
- Neutral Test F1: `{float(frozen.get('test_neutral_f1', 0.0)):.4f}`

## Current Strongest Standalone Classifier

- Model: `{strongest.get('model')}`
- Test Accuracy: `{float(strongest.get('test_accuracy', 0.0)):.4f}`
- Test Macro-F1: `{float(strongest.get('test_macro_f1', 0.0)):.4f}`
- Neutral Test F1: `{float(strongest.get('test_neutral_f1', 0.0)):.4f}`
{theme_eval_block}

## Recommended Reading Order

1. `TEACHER_REVIEW_SUMMARY_EN.md`
2. `01_overview/README_FIRST_EN.md`
3. `02_core_results/final_frozen_snapshot.md`
4. `05_reports_and_updates/FINAL_REPORT_PACKAGE.md`
5. `03_evaluation_and_figures/complaint_state_eval_summary.csv`
6. `03_evaluation_and_figures/neutral_error_analysis.md`
7. `04_testing/SOFTWARE_TEST_REPORT.md`

## Important Boundary Notes

- Complaint-state is an interpretation layer, not a replacement for the sentiment model.
- Theme routing and governance outputs are decision-support signals, not fully supervised autonomous decisions.
- Trend outputs should be read as monitoring signals from the available review warehouse, not as causal findings.
{theme_eval_boundary}
- The latest screenshot refresh may still need manual rerun because browser-driven capture can time out locally.
"""

    readme_cn = f"""# 审阅包说明

这个包整理的是当前最适合发给老师或交给 GPT 审阅的项目材料。

## 当前冻结规则

- 冻结的系统导出快照：`{snapshot.get('frozen_operational_model')}`
- 当前同一 held-out split 上最强的单独分类器：`{snapshot.get('strongest_current_classifier')}`

这样做是为了同时保证：

- 系统导出结果前后一致
- 模型比较公平，不把不同版本偷偷混在一起

## 快速数字

- Dashboard rows: `{data_snapshot.get('dashboard_rows')}`
- 软件测试：`{testing.get('passed', 0)}/{testing.get('total', 0)}` 通过
- 冻结系统快照 Test Macro-F1：`{float(frozen.get('test_macro_f1', 0.0)):.4f}`
- 当前最强单独分类器 Test Macro-F1：`{float(strongest.get('test_macro_f1', 0.0)):.4f}`

## 建议先看

1. `TEACHER_REVIEW_SUMMARY_EN.md`
2. `02_core_results/final_frozen_snapshot.md`
3. `05_reports_and_updates/FINAL_REPORT_PACKAGE.md`
4. `04_testing/SOFTWARE_TEST_REPORT.md`
"""

    review_template_cn = """# 发给老师 / GPT 的审阅说明模板

老师您好，

我把当前项目整理成了一个审阅包，里面包含：

- 当前冻结版本的最终数字
- 模型比较结果
- complaint-state 评估
- neutral 分析
- 软件测试报告
- 主题路由人工抽样评估包

我目前最希望获得的反馈是：

1. 当前项目是否已经达到较完整的系统型毕业设计水平
2. 现在的模型结果是否已经足够，尤其是 sentiment / complaint-state / theme routing 这几层
3. 我在答辩时应该更强调系统价值，还是继续补模型指标
4. 还有哪些地方最容易被质疑，需要我提前补强或解释

如果时间有限，建议优先看：

- `TEACHER_REVIEW_SUMMARY_EN.md`
- `02_core_results/final_frozen_snapshot.md`
- `05_reports_and_updates/FINAL_REPORT_PACKAGE.md`
- `04_testing/SOFTWARE_TEST_REPORT.md`
"""

    teacher_summary_en = f"""# Teacher Review Summary

Project:

- Malaysian Tourism Review Intelligence System

## Overall Position

This project is no longer just a sentiment-model experiment. It now operates as a multilingual review intelligence system with sentiment, complaint-state, theme routing, time intelligence, governance support, database export, and software testing evidence.

## What Is Frozen vs What Is Compared Fairly

- Frozen operational dashboard/export snapshot: `{snapshot.get('frozen_operational_model')}`
- Strongest current standalone classifier on the same held-out split: `{snapshot.get('strongest_current_classifier')}`

This distinction is now explicit so that the package does not mix downstream exported system outputs with checkpoint-only classifier comparison.

## Current Frozen Operational Snapshot

- Model: `{frozen.get('model')}`
- Test Accuracy: `{float(frozen.get('test_accuracy', 0.0)):.4f}`
- Test Macro-F1: `{float(frozen.get('test_macro_f1', 0.0)):.4f}`
- Neutral Test F1: `{float(frozen.get('test_neutral_f1', 0.0)):.4f}`

## Same-Split Standalone Classifier Comparison

- Model: `{strongest.get('model')}`
- Test Accuracy: `{float(strongest.get('test_accuracy', 0.0)):.4f}`
- Test Macro-F1: `{float(strongest.get('test_macro_f1', 0.0)):.4f}`
- Neutral Test F1: `{float(strongest.get('test_neutral_f1', 0.0)):.4f}`

## Other Key Evidence

- Complaint-state evaluation: accuracy `{snapshot.get('complaint_state_evaluation', {}).get('accuracy', 0.0):.4f}`, macro-F1 `{snapshot.get('complaint_state_evaluation', {}).get('macro_f1', 0.0):.4f}`, sample size `{snapshot.get('complaint_state_evaluation', {}).get('sample_size', 0)}`
- Software testing: `{testing.get('passed', 0)}/{testing.get('total', 0)}` passed
{theme_eval_teacher_block}
- Frozen snapshot note: `02_core_results/final_frozen_snapshot.md`

## Recommended Files To Review First

1. `02_core_results/final_frozen_snapshot.md`
2. `05_reports_and_updates/FINAL_REPORT_PACKAGE.md`
3. `02_core_results/final_model_summary.csv`
4. `03_evaluation_and_figures/complaint_state_eval_summary.csv`
5. `03_evaluation_and_figures/neutral_error_analysis.md`
6. `04_testing/SOFTWARE_TEST_REPORT.md`

## Important Interpretation Boundaries

- Complaint-state is a governance-oriented interpretation layer, not a replacement for sentiment.
- Theme routing, time intelligence, and governance outputs are monitoring or decision-support layers, not causal or autonomous decision systems.
{theme_eval_boundary}
- Latest screenshot refresh may still need manual rerun because browser-driven capture can time out locally.
"""

    return readme_en, readme_cn, review_template_cn, teacher_summary_en


def _build_teacher_message_en(snapshot: dict[str, object], theme_eval: dict[str, object] | None) -> str:
    frozen = snapshot.get("frozen_operational_metrics", {})
    testing = snapshot.get("software_testing", {})
    theme_line = "- Theme-routing manual spot-check has also been completed and added to the review package.\n"
    if theme_eval:
        theme_line = (
            "- Theme-routing manual spot-check has also been completed and added to the review package "
            f"(acceptable rate {float(theme_eval.get('acceptable_rate', 0.0)):.4f}, "
            f"macro-F1 {float(theme_eval.get('macro_f1', 0.0)):.4f}).\n"
        )
    return f"""Dear Sir/Madam,

I have prepared the latest review package for my project, **Malaysian Tourism Review Intelligence System**.

The project has now been rebuilt on the final operational sentiment model, **mBERT**, and the current frozen snapshot is:

- Test Accuracy: `{float(frozen.get('test_accuracy', 0.0)):.4f}`
- Test Macro-F1: `{float(frozen.get('test_macro_f1', 0.0)):.4f}`
- Neutral-class F1: `{float(frozen.get('test_neutral_f1', 0.0)):.4f}`
- Software testing: `{int(testing.get('passed', 0))}/{int(testing.get('total', 0))}` passed
{theme_line}
If convenient, I would be grateful for your feedback on:

1. whether the project is now strong enough as a system-oriented final-year thesis,
2. whether the current evidence is balanced enough across sentiment, complaint-state, theme routing, and dashboard-level outputs,
3. what I should strengthen most before final submission or defense.

Recommended files to review first:

1. `TEACHER_REVIEW_SUMMARY_EN.md`
2. `02_core_results/final_frozen_snapshot.md`
3. `05_reports_and_updates/FINAL_REPORT_PACKAGE.md`
4. `04_testing/SOFTWARE_TEST_REPORT.md`

Best regards,

YANG JIONG
"""


def _build_gpt_prompt_en(snapshot: dict[str, object], theme_eval: dict[str, object] | None) -> str:
    frozen = snapshot.get("frozen_operational_metrics", {})
    complaint = snapshot.get("complaint_state_evaluation", {})
    testing = snapshot.get("software_testing", {})
    theme_block = "Theme-routing manual spot-check is included in the package.\n"
    if theme_eval:
        theme_block = (
            "Theme-routing manual spot-check results are included in the package:\n"
            f"- acceptable rate = {float(theme_eval.get('acceptable_rate', 0.0)):.4f}\n"
            f"- strict theme accuracy = {float(theme_eval.get('strict_theme_accuracy', 0.0)):.4f}\n"
            f"- macro-F1 = {float(theme_eval.get('macro_f1', 0.0)):.4f}\n"
        )
    return f"""You are acting as a thesis reviewer, defense examiner, and software project evaluator.

Please review my project package for:

Project title:
Malaysian Tourism Review Intelligence System

Please do not just summarize the files. I want a critical evaluation of whether this project is already strong enough for final submission and defense, what the strongest parts are, what the weak points are, and what I should still improve.

Current final frozen operational model:
- model = mBERT
- test accuracy = {float(frozen.get('test_accuracy', 0.0)):.4f}
- test macro-F1 = {float(frozen.get('test_macro_f1', 0.0)):.4f}
- neutral F1 = {float(frozen.get('test_neutral_f1', 0.0)):.4f}

Complaint-state manual evaluation:
- accuracy = {float(complaint.get('accuracy', 0.0)):.4f}
- macro-F1 = {float(complaint.get('macro_f1', 0.0)):.4f}
- sample size = {int(complaint.get('sample_size', 0))}

Software testing:
- passed = {int(testing.get('passed', 0))}/{int(testing.get('total', 0))}

{theme_block}
Please evaluate the project from these angles:

1. research completeness,
2. whether it is truly a system project rather than only a sentiment classifier,
3. whether the model evidence is already sufficient,
4. whether the complaint-state, theme routing, time intelligence, and governance layers add real thesis value,
5. the biggest defense risks,
6. what still must be improved,
7. what is already good enough and should not be touched anymore,
8. what I should emphasize in my defense presentation.

Please output your answer using this structure:

1. Overall evaluation
2. Main strengths
3. Main risks
4. Model evaluation
5. System and testing evaluation
6. What still needs improvement
7. What is already good enough
8. Defense presentation advice
9. Final verdict

Please read these files first:

1. `TEACHER_REVIEW_SUMMARY_EN.md`
2. `02_core_results/final_frozen_snapshot.md`
3. `02_core_results/final_model_summary.csv`
4. `03_evaluation_and_figures/complaint_state_eval_summary.csv`
5. `03_evaluation_and_figures/theme_routing_eval_report.md`
6. `03_evaluation_and_figures/neutral_error_analysis.md`
7. `04_testing/SOFTWARE_TEST_REPORT.md`
8. `05_reports_and_updates/FINAL_REPORT_PACKAGE.md`
"""


def main(argv: list[str] | None = None) -> int:
    ensure_phase1_dirs()
    parser = build_parser(SPEC)
    args = parser.parse_args(argv)
    print_spec(SPEC)

    snapshot = _load_json(SNAPSHOT_JSON)
    theme_review_is_current = _theme_review_is_current(THEME_ROUTING_SAMPLE_CSV, THEME_ROUTING_REVIEWED_CSV)
    theme_eval = _load_json(THEME_ROUTING_METRICS_JSON) if THEME_ROUTING_METRICS_JSON.exists() and theme_review_is_current else None

    if PACKAGE_ROOT.exists():
        shutil.rmtree(PACKAGE_ROOT)
    for path in [OVERVIEW_DIR, CORE_DIR, EVAL_DIR, TEST_DIR, REPORT_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    core_files = [
        RESULTS_DIR / "xlmr_metrics.json",
        RESULTS_DIR / "mbert_metrics.json",
        RESULTS_DIR / "final_model_summary.csv",
        RESULTS_DIR / "model_comparison_summary.csv",
        RESULTS_DIR / "model_comparison_by_language.csv",
        RESULTS_DIR / "upgrade_app_reviews_enriched.csv",
        RESULTS_DIR / "upgrade_theme_recent_summary.csv",
        RESULTS_DIR / "upgrade_governance_theme_summary.csv",
        RESULTS_DIR / "upgrade_export_manifest.json",
        SNAPSHOT_MD,
        SNAPSHOT_CSV,
        SNAPSHOT_JSON,
    ]
    eval_files = [
        RESULTS_DIR / "complaint_state_eval_summary.csv",
        RESULTS_DIR / "complaint_state_confusion_matrix.csv",
        RESULTS_DIR / "neutral_error_analysis_summary.csv",
        RESULTS_DIR / "neutral_error_by_language.csv",
        RESULTS_DIR / "neutral_error_analysis.md",
        RESULTS_DIR / "final_page_manifest.json",
        RESULTS_DIR / "limitations_future_work.md",
        THEME_ROUTING_SAMPLE_CSV,
        THEME_ROUTING_TEMPLATE_CSV,
        THEME_ROUTING_GUIDE_MD,
        THEME_ROUTING_SUMMARY_MD,
        RESULTS_DIR / "figures" / "system_architecture.png",
        RESULTS_DIR / "figures" / "complaint_state_confusion_matrix.png",
        RESULTS_DIR / "figures" / "theme_shift_early_vs_recent.png",
        RESULTS_DIR / "figures" / "code_mixed_model_comparison.png",
        RESULTS_DIR / "figures" / "neutral_class_performance.png",
    ]
    if theme_review_is_current:
        eval_files.extend(
            [
                THEME_ROUTING_REVIEWED_CSV,
                THEME_ROUTING_METRICS_JSON,
                THEME_ROUTING_REPORT_MD,
                THEME_ROUTING_CONFUSION_CSV,
                THEME_ROUTING_DISAGREEMENTS_CSV,
            ]
        )
    testing_files = [
        PROJECT_ROOT / "software_testing" / "SOFTWARE_TEST_REPORT.md",
        PROJECT_ROOT / "software_testing" / "TESTING_SUMMARY_EN.md",
        PROJECT_ROOT / "software_testing" / "test_execution_results.json",
        PROJECT_ROOT / "software_testing" / "MANUAL_UAT_CHECKLIST.md",
        PROJECT_ROOT / "software_testing" / "black_box_test_cases.csv",
        PROJECT_ROOT / "software_testing" / "white_box_test_cases.csv",
        PROJECT_ROOT / "software_testing" / "integration_test_cases.csv",
        PROJECT_ROOT / "software_testing" / "regression_test_cases.csv",
        PROJECT_ROOT / "software_testing" / "data_quality_test_cases.csv",
        PROJECT_ROOT / "software_testing" / "performance_test_cases.csv",
        PROJECT_ROOT / "software_testing" / "compatibility_test_cases.csv",
        PROJECT_ROOT / "software_testing" / "supervised_model_test_cases.csv",
    ]
    report_files = [
        PROJECT_ROOT / "FINAL_REPORT_PACKAGE.md",
        PROJECT_ROOT / "SUPERVISOR_PROGRESS_REPORT_EN.md",
        PROJECT_ROOT / "SUPERVISOR_UPDATE_SHORT_EN.md",
        RESULTS_DIR / "data_source_expansion_report_en.md",
        RESULTS_DIR / "multilingual_source_strategy.md",
    ]

    for src in core_files:
        _copy(src, CORE_DIR / src.name)
    for src in eval_files:
        if src.exists():
            _copy(src, EVAL_DIR / src.name)
    for src in testing_files:
        _copy(src, TEST_DIR / src.name)
    for src in report_files:
        _copy(src, REPORT_DIR / src.name)

    readme_en, readme_cn, review_template_cn, teacher_summary_en = _build_overview_docs(snapshot, theme_eval)
    teacher_message_en = _build_teacher_message_en(snapshot, theme_eval)
    gpt_prompt_en = _build_gpt_prompt_en(snapshot, theme_eval)
    _write(OVERVIEW_DIR / "README_FIRST_EN.md", readme_en)
    _write(OVERVIEW_DIR / "README_FIRST_CN.md", readme_cn)
    _write(OVERVIEW_DIR / "REVIEW_REQUEST_TEMPLATE_CN.md", review_template_cn)
    _write(OVERVIEW_DIR / "TEACHER_MESSAGE_TEMPLATE_EN.md", teacher_message_en)
    _write(OVERVIEW_DIR / "GPT_REVIEW_PROMPT_EN.md", gpt_prompt_en)
    _write(PACKAGE_ROOT / "TEACHER_REVIEW_SUMMARY_EN.md", teacher_summary_en)

    file_list = sorted(
        str(path.relative_to(PACKAGE_ROOT)).replace("\\", "/")
        for path in PACKAGE_ROOT.rglob("*")
        if path.is_file()
    )
    manifest = _package_manifest(snapshot, len(file_list))
    _write(OVERVIEW_DIR / "PACKAGE_MANIFEST.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    _write(OVERVIEW_DIR / "PACKAGE_FILE_LIST.txt", "\n".join(file_list))

    if PACKAGE_ZIP.exists():
        PACKAGE_ZIP.unlink()
    shutil.make_archive(str(PACKAGE_ZIP.with_suffix("")), "zip", PACKAGE_ROOT)

    print(f"Package root: {PACKAGE_ROOT}")
    print(f"Package zip: {PACKAGE_ZIP}")
    print(f"Packaged files: {len(file_list)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
