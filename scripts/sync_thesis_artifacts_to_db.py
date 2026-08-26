from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "db" / "reviews.db"


CSV_TABLES: list[tuple[str, str, str]] = [
    ("thesis_round4_verified_all", "data/complaint_gold_round4/complaint_gold_all_round4.csv", "Round 4 full verified pool"),
    ("thesis_round4_neg_all", "data/complaint_gold_round4/complaint_gold_neg_only_round4.csv", "Round 4 negative-only complaint pool"),
    ("thesis_round4_neg_train", "data/complaint_gold_round4/complaint_gold_neg_only_train.csv", "Round 4 complaint train split"),
    ("thesis_round4_neg_val", "data/complaint_gold_round4/complaint_gold_neg_only_val.csv", "Round 4 complaint validation split"),
    ("thesis_round4_neg_test", "data/complaint_gold_round4/complaint_gold_neg_only_test.csv", "Round 4 complaint test split"),
    ("thesis_round4_neg_audit", "data/complaint_gold_round4/complaint_gold_natural_audit_neg_only.csv", "Round 4 natural audit split"),
    ("thesis_iaa_worksheet_filled", "data/iaa_round4/iaa_worksheet_filled.csv", "Official IAA round-2 filled worksheet"),
    ("thesis_iaa_topic_disagreements", "data/iaa_round4/iaa_topic_disagreements.csv", "IAA topic disagreement rows"),
    ("thesis_error_analysis_50", "error_analysis_50_filled.csv", "User-filled 50-row error analysis worksheet"),
    ("thesis_error_analysis_e2_multi_label", "data/error_analysis/e2_multi_label_cases.csv", "E2 multi-label error cases"),
    ("thesis_error_analysis_e4_gold_noise", "data/error_analysis/e4_annotation_likely_wrong.csv", "E4 likely gold-label error cases"),
    ("thesis_gpt54mini_test_predictions", "results/gpt_zero_shot_mini/seed_0/test_predictions.csv", "gpt-5.4-mini zero-shot test predictions"),
    ("thesis_gpt55_high_test_predictions", "results/gpt_zero_shot_55_high/seed_0/test_predictions.csv", "gpt-5.5 high-reasoning zero-shot test predictions"),
    ("thesis_hard_vote_test_predictions", "results/complaint_topic_training_round4/p5_hard_vote_ensemble/test_hard_vote_predictions.csv", "P5 hard-voting ensemble test predictions"),
    ("thesis_hard_vote_audit_predictions", "results/complaint_topic_training_round4/p5_hard_vote_ensemble/natural_audit_hard_vote_predictions.csv", "P5 hard-voting ensemble natural audit predictions"),
    ("thesis_round5_final_gold_500", "data/round5_multilabel_annotation/final_gold_2026-05-12/round5_multilabel_final_gold_500.csv", "Round 5 four-annotator final multi-label gold set"),
    ("thesis_round5_expansion_final_gold_1000", "data/round5_multilabel_annotation/expansion_final_gold_2026-05-13/round5_expansion_final_gold_1000.csv", "Round 5 1000-row expansion final multi-label gold set"),
    ("thesis_round5_expansion_train_safe", "data/round5_multilabel_annotation/expansion_final_gold_2026-05-13/round5_expansion_train_extension_safe_only.csv", "Round 5 expansion rows safe for train extension"),
    ("thesis_round5_train_extension_safe", "data/round5_multilabel_annotation/final_gold_2026-05-12/round5_multilabel_train_extension_safe_only.csv", "Round 5 safe rows used for train extension"),
    ("thesis_round5_do_not_train_overlap_or_positive", "data/round5_multilabel_annotation/final_gold_2026-05-12/round5_multilabel_do_not_train_overlap_or_positive.csv", "Round 5 rows excluded from train extension"),
    ("thesis_round5_extended_train", "data/complaint_multilabel_round5_extended/train.csv", "Round 5 extended multi-label training split"),
    ("thesis_round5_extended_val", "data/complaint_multilabel_round5_extended/val.csv", "Round 5 extended validation split"),
    ("thesis_round5_extended_test", "data/complaint_multilabel_round5_extended/test.csv", "Round 5 extended unchanged test split"),
    ("thesis_round5_extended_audit", "data/complaint_multilabel_round5_extended/natural_audit.csv", "Round 5 extended natural audit split"),
    ("thesis_round5_clean_train", "data/complaint_multilabel_round5_clean_eval/train.csv", "Round 5 clean-eval training split"),
    ("thesis_round5_clean_val", "data/complaint_multilabel_round5_clean_eval/val.csv", "Round 5 clean-eval validation split"),
    ("thesis_round5_clean_test", "data/complaint_multilabel_round5_clean_eval/test.csv", "Round 5 clean held-out test split"),
    ("thesis_round5_clean_audit", "data/complaint_multilabel_round5_clean_eval/natural_audit.csv", "Round 5 clean-eval natural audit split"),
    ("thesis_round5_expanded1500_train", "data/complaint_multilabel_round5_expanded1500/train.csv", "Round 5 expanded-1500 training split"),
    ("thesis_round5_expanded1500_val", "data/complaint_multilabel_round5_expanded1500/val.csv", "Round 5 expanded-1500 validation split"),
    ("thesis_round5_expanded1500_test", "data/complaint_multilabel_round5_expanded1500/test.csv", "Round 5 expanded-1500 unchanged test split"),
    ("thesis_round5_expanded1500_audit", "data/complaint_multilabel_round5_expanded1500/natural_audit.csv", "Round 5 expanded-1500 natural audit split"),
    ("thesis_round5_extended_len192_per_seed", "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192/per_seed_summary.csv", "Round 5 extended len192 per-seed summary"),
    ("thesis_round5_extended_len256_ep12_per_seed", "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len256_ep12/per_seed_summary.csv", "Round 5 extended len256 ep12 per-seed summary"),
    ("thesis_round5_clean_len192_per_seed", "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len192/per_seed_summary.csv", "Round 5 clean eval len192 per-seed summary"),
    ("thesis_round5_clean_len256_ep12_per_seed", "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len256_ep12/per_seed_summary.csv", "Round 5 clean eval len256 ep12 per-seed summary"),
    ("thesis_round5_expanded1500_len192_per_seed", "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/per_seed_summary.csv", "Round 5 expanded-1500 len192 per-seed summary"),
    ("thesis_round5_expanded1500_len256_ep12_per_seed", "results/round5_expanded1500_multilabel/expanded1500_5seed_len256_ep12_per_label/per_seed_summary.csv", "Round 5 expanded-1500 len256 ep12 per-seed summary"),
]


JSON_ARTIFACTS: list[tuple[str, str, str]] = [
    ("tapt_corpus_summary", "data/tapt_corpus_summary.json", "TAPT corpus construction summary"),
    ("domain_predictability", "p05_p1_tapt_outputs/results/sanity/domain_predictability.json", "P0.5 domain predictability sanity check"),
    ("p2_tapt_vs_xlmr_test", "p2_tapt_vs_xlmr_baseline_bootstrap.json", "P2 TAPT vs XLM-R bootstrap on test"),
    ("p2_tapt_vs_xlmr_test_plus_audit", "p2_tapt_vs_xlmr_baseline_test_plus_audit_bootstrap.json", "P2 TAPT vs XLM-R bootstrap on test+audit"),
    ("p3_dag_vs_xlmr_test", "p3_dag_vs_xlmr_test_only_bootstrap.json", "P3 DAG v2-lite vs XLM-R bootstrap on test"),
    ("p3_dag_vs_xlmr_test_plus_audit", "p3_dag_vs_xlmr_test_plus_audit_bootstrap.json", "P3 DAG v2-lite vs XLM-R bootstrap on test+audit"),
    ("p25_tapt_sentiment_vs_xlmr", "p25_tapt_sentiment_vs_plain_xlmr_bootstrap.json", "P2.5 TAPT sentiment regression bootstrap"),
    ("iaa_report", "data/iaa_round4/iaa_report.json", "IAA report"),
    ("error_analysis_report", "data/error_analysis/error_analysis_report.json", "Error analysis summary"),
    ("tapt_step_ablation_summary", "results/tapt_step_ablation/ablation_summary.json", "TAPT step ablation summary"),
    ("gpt54mini_metrics", "results/gpt_zero_shot_mini/seed_0/metrics.json", "gpt-5.4-mini metrics"),
    ("gpt55_high_metrics", "results/gpt_zero_shot_55_high/seed_0/metrics.json", "gpt-5.5 high metrics"),
    ("gpt54mini_vs_xlmr", "results/gpt_zero_shot_mini/bootstrap_vs_xlmr.json", "gpt-5.4-mini vs XLM-R bootstrap"),
    ("gpt54mini_vs_tapt", "results/gpt_zero_shot_mini/bootstrap_vs_tapt.json", "gpt-5.4-mini vs MY-TourXLM-R bootstrap"),
    ("gpt55_high_vs_xlmr", "results/gpt_zero_shot_55_high/bootstrap_vs_xlmr.json", "gpt-5.5 high vs XLM-R bootstrap"),
    ("gpt55_high_vs_tapt", "results/gpt_zero_shot_55_high/bootstrap_vs_tapt.json", "gpt-5.5 high vs MY-TourXLM-R bootstrap"),
    ("p5_hard_vote_vs_xlmr_test", "results/complaint_topic_training_round4/p5_hard_vote_ensemble/p5_hard_vote_vs_xlmr_test_only_bootstrap.json", "P5 hard vote vs XLM-R bootstrap on test"),
    ("p5_hard_vote_vs_xlmr_test_plus_audit", "results/complaint_topic_training_round4/p5_hard_vote_ensemble/p5_hard_vote_vs_xlmr_test_plus_audit_bootstrap.json", "P5 hard vote vs XLM-R bootstrap on test+audit"),
    ("round5_final_gold_summary", "data/round5_multilabel_annotation/final_gold_2026-05-12/round5_multilabel_final_gold_summary.json", "Round 5 final gold summary"),
    ("round5_expansion_final_gold_summary", "data/round5_multilabel_annotation/expansion_final_gold_2026-05-13/round5_expansion_final_gold_summary.json", "Round 5 expansion final gold summary"),
    ("round5_extended_data_summary", "data/complaint_multilabel_round5_extended/round5_extended_data_summary.json", "Round 5 extended data summary"),
    ("round5_clean_eval_data_summary", "data/complaint_multilabel_round5_clean_eval/round5_clean_eval_data_summary.json", "Round 5 clean held-out data summary"),
    ("round5_expanded1500_data_summary", "data/complaint_multilabel_round5_expanded1500/round5_expanded1500_data_summary.json", "Round 5 expanded-1500 data summary"),
    ("round5_extended_results_interpretation", "results/round5_multilabel_train_extension_reports_only/round5_training_results_interpretation.json", "Round 5 extended result interpretation"),
    ("round5_extended_len192_aggregate", "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192/aggregate_summary.json", "Round 5 extended len192 aggregate summary"),
    ("round5_extended_len192_bootstrap", "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192/bootstrap_my_vs_xlmr_test.json", "Round 5 extended len192 bootstrap"),
    ("round5_extended_len256_ep12_aggregate", "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len256_ep12/aggregate_summary.json", "Round 5 extended len256 ep12 aggregate summary"),
    ("round5_extended_len256_ep12_bootstrap", "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len256_ep12/bootstrap_my_vs_xlmr_test.json", "Round 5 extended len256 ep12 bootstrap"),
    ("round5_clean_eval_results_interpretation", "results/round5_clean_eval_reports_only/round5_clean_eval_interpretation.json", "Round 5 clean held-out result interpretation"),
    ("round5_clean_len192_aggregate", "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len192/aggregate_summary.json", "Round 5 clean len192 aggregate summary"),
    ("round5_clean_len192_bootstrap", "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len192/bootstrap_my_vs_xlmr_clean_test.json", "Round 5 clean len192 bootstrap"),
    ("round5_clean_len256_ep12_aggregate", "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len256_ep12/aggregate_summary.json", "Round 5 clean len256 ep12 aggregate summary"),
    ("round5_clean_len256_ep12_bootstrap", "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len256_ep12/bootstrap_my_vs_xlmr_clean_test.json", "Round 5 clean len256 ep12 bootstrap"),
    ("round5_expanded1500_len192_aggregate", "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/aggregate_summary.json", "Round 5 expanded-1500 len192 aggregate summary"),
    ("round5_expanded1500_len192_bootstrap", "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/bootstrap_my_vs_xlmr_test.json", "Round 5 expanded-1500 len192 test bootstrap"),
    ("round5_expanded1500_len192_audit_bootstrap", "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/bootstrap_my_vs_xlmr_natural_audit.json", "Round 5 expanded-1500 len192 audit bootstrap"),
    ("round5_expanded1500_len256_ep12_aggregate", "results/round5_expanded1500_multilabel/expanded1500_5seed_len256_ep12_per_label/aggregate_summary.json", "Round 5 expanded-1500 len256 ep12 aggregate summary"),
    ("round5_expanded1500_len256_ep12_bootstrap", "results/round5_expanded1500_multilabel/expanded1500_5seed_len256_ep12_per_label/bootstrap_my_vs_xlmr_test.json", "Round 5 expanded-1500 len256 ep12 test bootstrap"),
    ("round5_expanded1500_len256_ep12_audit_bootstrap", "results/round5_expanded1500_multilabel/expanded1500_5seed_len256_ep12_per_label/bootstrap_my_vs_xlmr_natural_audit.json", "Round 5 expanded-1500 len256 ep12 audit bootstrap"),
]


TEXT_ARTIFACTS: list[tuple[str, str, str]] = [
    ("results_frozen", "RESULTS_FROZEN.md", "Frozen final result ledger"),
    ("project_handoff", "PROJECT_HANDOFF_SUMMARY_2026-04-29.md", "Project handoff summary"),
    ("iaa_report_md", "data/iaa_round4/iaa_report.md", "IAA human-readable report"),
    ("error_analysis_report_md", "data/error_analysis/error_analysis_report.md", "Error analysis human-readable report"),
    ("round5_final_gold_report_md", "data/round5_multilabel_annotation/final_gold_2026-05-12/round5_multilabel_final_gold_report.md", "Round 5 final gold report"),
    ("round5_extended_interpretation_md", "results/round5_multilabel_train_extension_reports_only/round5_training_results_interpretation.md", "Round 5 extended result interpretation"),
    ("round5_clean_eval_interpretation_md", "results/round5_clean_eval_reports_only/round5_clean_eval_interpretation.md", "Round 5 clean held-out result interpretation"),
    ("p1_round5_presentation_brief", "thesis_drafts/YANG_JIONG_P1_CURRENT_FINAL_ROUND5_PRESENTATION_BRIEF_2026-05-13.md", "Current P1 Round 5 presentation brief"),
]


PREDICTION_DIRS: list[tuple[str, str]] = [
    ("xlmr_baseline", "results/complaint_topic_training_round4/complaint_topic_round4_multiseed_results_20260424_060226/xlmr_baseline"),
    ("mbert_baseline", "journal_gpu_results/G1_mbert_complaint_round4_5seed/mbert_baseline"),
    ("xlmr_focal", "results/complaint_topic_training_round4/complaint_topic_round4_multiseed_results_20260424_060226/xlmr_focal"),
    ("domain_gated_v1", "journal_gpu_results/G3_domain_gated_xlmr_round4_5seed/xlmr_domain_gated"),
    ("tapt_xlmr", "p2_tapt_xlmr_outputs_REPORTS/p2_tapt_xlmr_results/tapt_xlmr"),
    ("dag_xlmr_v2_lite", "p3_dag_xlmr_v2_lite_outputs_REPORTS/P3_dag_xlmr_v2_lite/dag_xlmr_v2_lite"),
    ("gpt_5_4_mini", "results/gpt_zero_shot_mini"),
    ("gpt_5_5_high", "results/gpt_zero_shot_55_high"),
    ("round5_xlmr_ml_len192", "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192/xlmr_ml"),
    ("round5_my_tourxlm_r_ml_len192", "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192/my_tourxlm_r_ml"),
    ("round5_xlmr_ml_len256_ep12", "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len256_ep12/xlmr_ml"),
    ("round5_my_tourxlm_r_ml_len256_ep12", "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len256_ep12/my_tourxlm_r_ml"),
    ("round5_clean_xlmr_ml_len192", "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len192/xlmr_ml"),
    ("round5_clean_my_tourxlm_r_ml_len192", "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len192/my_tourxlm_r_ml"),
    ("round5_expanded1500_xlmr_ml_len192", "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/xlmr_ml"),
    ("round5_expanded1500_my_tourxlm_r_ml_len192", "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label/my_tourxlm_r_ml"),
    ("round5_expanded1500_xlmr_ml_len256_ep12", "results/round5_expanded1500_multilabel/expanded1500_5seed_len256_ep12_per_label/xlmr_ml"),
    ("round5_expanded1500_my_tourxlm_r_ml_len256_ep12", "results/round5_expanded1500_multilabel/expanded1500_5seed_len256_ep12_per_label/my_tourxlm_r_ml"),
]


FINAL_MODEL_SUMMARY = [
    {"task": "complaint_topic", "model": "TF-IDF + LogReg", "test_macro_f1": 0.5853, "audit_macro_f1": None, "role": "classical baseline", "note": ""},
    {"task": "complaint_topic", "model": "mBERT baseline", "test_macro_f1": 0.5963, "audit_macro_f1": 0.5638, "role": "neural baseline", "note": ""},
    {"task": "complaint_topic", "model": "XLM-R baseline", "test_macro_f1": 0.6430, "audit_macro_f1": 0.6418, "role": "main supervised baseline", "note": ""},
    {"task": "complaint_topic", "model": "XLM-R + Focal Loss", "test_macro_f1": 0.6362, "audit_macro_f1": 0.6158, "role": "ablation", "note": "failed"},
    {"task": "complaint_topic", "model": "Domain-Gated XLM-R v1", "test_macro_f1": 0.6328, "audit_macro_f1": 0.6296, "role": "ablation", "note": "failed"},
    {"task": "complaint_topic", "model": "DAG-XLM-R v2-lite", "test_macro_f1": 0.6513, "audit_macro_f1": None, "role": "ablation", "note": "failed vs MY-TourXLM-R"},
    {"task": "complaint_topic", "model": "MY-TourXLM-R", "test_macro_f1": 0.6549, "audit_macro_f1": 0.6429, "role": "proposed model", "note": "stable positive trend vs XLM-R; significant vs zero-shot LLMs"},
    {"task": "complaint_topic", "model": "Hard-voting ensemble", "test_macro_f1": 0.6715, "audit_macro_f1": None, "role": "secondary ensemble", "note": "test-only borderline"},
    {"task": "sentiment", "model": "TF-IDF + MultinomialNB", "test_macro_f1": 0.5701, "audit_macro_f1": None, "role": "classical baseline", "note": ""},
    {"task": "sentiment", "model": "TF-IDF + LinearSVC", "test_macro_f1": 0.6384, "audit_macro_f1": None, "role": "classical baseline", "note": ""},
    {"task": "sentiment", "model": "XLM-R baseline", "test_macro_f1": 0.7264, "audit_macro_f1": None, "role": "neural baseline", "note": ""},
    {"task": "sentiment", "model": "mBERT baseline", "test_macro_f1": 0.7668, "audit_macro_f1": None, "role": "best sentiment model", "note": ""},
    {"task": "sentiment", "model": "TAPT XLM-R", "test_macro_f1": 0.6847, "audit_macro_f1": None, "role": "negative finding", "note": "-3.94 pts vs plain XLM-R"},
    {"task": "llm_zero_shot", "model": "gpt-5.4-mini", "test_macro_f1": 0.5285, "audit_macro_f1": None, "role": "fixed-prompt LLM baseline", "note": "significantly below MY-TourXLM-R"},
    {"task": "llm_zero_shot", "model": "gpt-5.5 high", "test_macro_f1": 0.4771, "audit_macro_f1": None, "role": "fixed-prompt LLM baseline", "note": "significantly below MY-TourXLM-R"},
    {"task": "complaint_topic_multilabel_round5", "model": "XLM-R-ML", "test_macro_f1": 0.6255, "audit_macro_f1": 0.6588, "role": "Round 5 multi-label supervised baseline", "note": "extended-train len192 5-seed"},
    {"task": "complaint_topic_multilabel_round5", "model": "MY-TourXLM-R-ML", "test_macro_f1": 0.6467, "audit_macro_f1": 0.6844, "role": "Round 5 final proposed model", "note": "significant vs XLM-R-ML; delta +0.0212, CI [0.0071, 0.0351], 5/5 seed wins"},
    {"task": "complaint_topic_multilabel_round5_clean_eval", "model": "XLM-R-ML", "test_macro_f1": 0.6567, "audit_macro_f1": 0.6200, "role": "Round 5 clean held-out baseline", "note": "clean held-out len192 5-seed"},
    {"task": "complaint_topic_multilabel_round5_clean_eval", "model": "MY-TourXLM-R-ML", "test_macro_f1": 0.6829, "audit_macro_f1": 0.6212, "role": "Round 5 clean held-out proposed model", "note": "macro trend vs XLM-R-ML; micro-F1 significant"},
    {"task": "complaint_topic_multilabel_round5_expanded1500", "model": "XLM-R-ML", "test_macro_f1": 0.6032, "audit_macro_f1": 0.6420, "role": "Round 5 expanded-1500 baseline", "note": "len192 5-seed"},
    {"task": "complaint_topic_multilabel_round5_expanded1500", "model": "MY-TourXLM-R-ML", "test_macro_f1": 0.6188, "audit_macro_f1": 0.6423, "role": "Round 5 expanded-1500 proposed model", "note": "significant vs XLM-R-ML; delta +0.0152, CI [0.0026, 0.0294], 5/5 seed wins"},
]


ROUND5_MODEL_SUMMARY = [
    {
        "experiment": "round5_extended_len192",
        "model": "XLM-R-ML",
        "test_macro_f1": 0.6255279151557191,
        "test_micro_f1": 0.6363951521431966,
        "test_samples_f1": 0.6517929292929293,
        "test_subset_accuracy": 0.4121212121212121,
        "test_hamming_loss": 0.13484848484848483,
        "audit_macro_f1": 0.6588024055842678,
        "role": "baseline",
        "source": "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192",
    },
    {
        "experiment": "round5_extended_len192",
        "model": "MY-TourXLM-R-ML",
        "test_macro_f1": 0.6467244651958101,
        "test_micro_f1": 0.656857456451369,
        "test_samples_f1": 0.6741919191919192,
        "test_subset_accuracy": 0.45,
        "test_hamming_loss": 0.12478354978354977,
        "audit_macro_f1": 0.6844077687127246,
        "role": "final_proposed_model",
        "source": "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len192",
    },
    {
        "experiment": "round5_extended_len256_ep12",
        "model": "XLM-R-ML",
        "test_macro_f1": 0.6318526550803119,
        "test_micro_f1": 0.6426567924383477,
        "test_samples_f1": 0.6583964646464645,
        "test_subset_accuracy": 0.4325757575757576,
        "test_hamming_loss": 0.13127705627705627,
        "audit_macro_f1": 0.6648035707923237,
        "role": "baseline_longer_context",
        "source": "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len256_ep12",
    },
    {
        "experiment": "round5_extended_len256_ep12",
        "model": "MY-TourXLM-R-ML",
        "test_macro_f1": 0.6501045957843432,
        "test_micro_f1": 0.6626804517729964,
        "test_samples_f1": 0.678219696969697,
        "test_subset_accuracy": 0.4590909090909091,
        "test_hamming_loss": 0.1225108225108225,
        "audit_macro_f1": 0.6503009019131265,
        "role": "robustness_variant",
        "source": "results/round5_multilabel_train_extension_reports_only/round5_extended_5seed_per_label_len256_ep12",
    },
    {
        "experiment": "round5_clean_eval_len192",
        "model": "XLM-R-ML",
        "test_macro_f1": 0.65671926722886,
        "test_micro_f1": 0.6758440101923453,
        "test_samples_f1": 0.6898299319727891,
        "test_subset_accuracy": 0.2,
        "test_hamming_loss": 0.2064625850340136,
        "audit_macro_f1": 0.5796799398232209,
        "role": "clean_eval_baseline",
        "source": "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len192",
    },
    {
        "experiment": "round5_clean_eval_len192",
        "model": "MY-TourXLM-R-ML",
        "test_macro_f1": 0.6829200715421085,
        "test_micro_f1": 0.715763963513646,
        "test_samples_f1": 0.7291043083900226,
        "test_subset_accuracy": 0.27380952380952384,
        "test_hamming_loss": 0.16700680272108842,
        "audit_macro_f1": 0.6212332514026878,
        "role": "clean_eval_proposed_model",
        "source": "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len192",
    },
    {
        "experiment": "round5_clean_eval_len256_ep12",
        "model": "XLM-R-ML",
        "test_macro_f1": 0.6847629123004294,
        "test_micro_f1": 0.7115640495215505,
        "test_samples_f1": 0.7227607709750565,
        "test_subset_accuracy": 0.2357142857142857,
        "test_hamming_loss": 0.18027210884353742,
        "audit_macro_f1": 0.5983751669398168,
        "role": "clean_eval_baseline_longer_context",
        "source": "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len256_ep12",
    },
    {
        "experiment": "round5_clean_eval_len256_ep12",
        "model": "MY-TourXLM-R-ML",
        "test_macro_f1": 0.6993441690759004,
        "test_micro_f1": 0.729684580939103,
        "test_samples_f1": 0.7377664399092969,
        "test_subset_accuracy": 0.2880952380952381,
        "test_hamming_loss": 0.16122448979591836,
        "audit_macro_f1": 0.6225236321851368,
        "role": "clean_eval_proposed_model_longer_context",
        "source": "results/round5_clean_eval_reports_only/round5_clean_eval_5seed_per_label_len256_ep12",
    },
    {
        "experiment": "round5_expanded1500_len192",
        "model": "XLM-R-ML",
        "test_macro_f1": 0.6032142853099275,
        "test_micro_f1": 0.614715146420682,
        "test_samples_f1": 0.6302272727272727,
        "test_subset_accuracy": 0.33598484848484844,
        "test_hamming_loss": 0.1527597402597403,
        "audit_macro_f1": 0.6420112476122727,
        "role": "expanded1500_baseline",
        "source": "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label",
    },
    {
        "experiment": "round5_expanded1500_len192",
        "model": "MY-TourXLM-R-ML",
        "test_macro_f1": 0.6187868513587772,
        "test_micro_f1": 0.6361320952487531,
        "test_samples_f1": 0.6495454545454546,
        "test_subset_accuracy": 0.40681818181818186,
        "test_hamming_loss": 0.13571428571428573,
        "audit_macro_f1": 0.6423365543002453,
        "role": "expanded1500_proposed_model",
        "source": "results/round5_expanded1500_multilabel/expanded1500_5seed_len192_per_label",
    },
    {
        "experiment": "round5_expanded1500_len256_ep12",
        "model": "XLM-R-ML",
        "test_macro_f1": 0.6020283416674949,
        "test_micro_f1": 0.6074359685344284,
        "test_samples_f1": 0.6240025252525252,
        "test_subset_accuracy": 0.33825757575757576,
        "test_hamming_loss": 0.15432900432900432,
        "audit_macro_f1": 0.6487301450001006,
        "role": "expanded1500_baseline_longer_context",
        "source": "results/round5_expanded1500_multilabel/expanded1500_5seed_len256_ep12_per_label",
    },
    {
        "experiment": "round5_expanded1500_len256_ep12",
        "model": "MY-TourXLM-R-ML",
        "test_macro_f1": 0.617414225708039,
        "test_micro_f1": 0.63315528407503,
        "test_samples_f1": 0.6454166666666666,
        "test_subset_accuracy": 0.4003787878787879,
        "test_hamming_loss": 0.1382034632034632,
        "audit_macro_f1": 0.6436273326925285,
        "role": "expanded1500_proposed_model_longer_context",
        "source": "results/round5_expanded1500_multilabel/expanded1500_5seed_len256_ep12_per_label",
    },
]


ROUND5_MODEL_INVENTORY = [
    {
        "model_key": "round5_demo_model_seed42",
        "model_name": "MY-TourXLM-R-ML",
        "path": "models/my_tourxlm_r_ml_round5_seed42",
        "purpose": "Default Streamlit demo model; seed 42 checkpoint from Round 5 extended training",
    },
    {
        "model_key": "round5_expanded1500_demo_seed42",
        "model_name": "MY-TourXLM-R-ML",
        "path": "models/my_tourxlm_r_ml_round5_expanded1500_seed42/seed_42",
        "purpose": "Current Streamlit demo model; seed 42 checkpoint after 1500-row Round 5 expansion",
    },
    {
        "model_key": "round5_all_seed_models",
        "model_name": "MY-TourXLM-R-ML",
        "path": "models/my_tourxlm_r_ml_round5_all_seeds/my_tourxlm_r_ml",
        "purpose": "All five Round 5 seed checkpoints for reproducibility",
    },
    {
        "model_key": "round5_clean_all_seed_models",
        "model_name": "MY-TourXLM-R-ML-clean",
        "path": "models/my_tourxlm_r_ml_round5_clean_all_seeds/my_tourxlm_r_ml_clean",
        "purpose": "Clean held-out evaluation checkpoints",
    },
    {
        "model_key": "my_tourxlm_r_encoder",
        "model_name": "MY-TourXLM-R",
        "path": "models/my_tourxlm_r",
        "purpose": "Domain-adapted XLM-R encoder used by Round 5 multi-label model",
    },
]


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def backup_db(db_path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = db_path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / f"reviews_before_thesis_sync_{timestamp}.db"
    shutil.copy2(db_path, backup_path)
    return backup_path


def write_manifest(conn: sqlite3.Connection, records: list[dict]) -> None:
    pd.DataFrame(records).to_sql("thesis_artifact_manifest", conn, if_exists="replace", index=False)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def sync_csv_tables(conn: sqlite3.Connection, manifest: list[dict]) -> None:
    synced_at = datetime.now().isoformat(timespec="seconds")
    for table_name, rel_path, description in CSV_TABLES:
        path = PROJECT_ROOT / rel_path
        if not path.exists():
            manifest.append({"artifact_key": table_name, "artifact_type": "csv_table", "source_path": rel_path, "row_count": None, "status": "missing", "description": description, "synced_at": synced_at})
            continue
        df = read_csv(path)
        df.to_sql(table_name, conn, if_exists="replace", index=False)
        manifest.append({"artifact_key": table_name, "artifact_type": "csv_table", "source_path": rel_path, "row_count": len(df), "status": "synced", "description": description, "synced_at": synced_at})


def sync_json_artifacts(conn: sqlite3.Connection, manifest: list[dict]) -> None:
    synced_at = datetime.now().isoformat(timespec="seconds")
    rows = []
    for artifact_key, rel_path, description in JSON_ARTIFACTS:
        path = PROJECT_ROOT / rel_path
        if not path.exists():
            manifest.append({"artifact_key": artifact_key, "artifact_type": "json", "source_path": rel_path, "row_count": None, "status": "missing", "description": description, "synced_at": synced_at})
            continue
        text = path.read_text(encoding="utf-8")
        parsed = json.loads(text)
        rows.append({"artifact_key": artifact_key, "source_path": rel_path, "description": description, "json_text": json.dumps(parsed, ensure_ascii=False), "synced_at": synced_at})
        manifest.append({"artifact_key": artifact_key, "artifact_type": "json", "source_path": rel_path, "row_count": 1, "status": "synced", "description": description, "synced_at": synced_at})
    pd.DataFrame(rows, columns=["artifact_key", "source_path", "description", "json_text", "synced_at"]).to_sql("thesis_json_artifacts", conn, if_exists="replace", index=False)


def sync_text_artifacts(conn: sqlite3.Connection, manifest: list[dict]) -> None:
    synced_at = datetime.now().isoformat(timespec="seconds")
    rows = []
    for artifact_key, rel_path, description in TEXT_ARTIFACTS:
        path = PROJECT_ROOT / rel_path
        if not path.exists():
            manifest.append({"artifact_key": artifact_key, "artifact_type": "text", "source_path": rel_path, "row_count": None, "status": "missing", "description": description, "synced_at": synced_at})
            continue
        rows.append({"artifact_key": artifact_key, "source_path": rel_path, "description": description, "content": path.read_text(encoding="utf-8"), "synced_at": synced_at})
        manifest.append({"artifact_key": artifact_key, "artifact_type": "text", "source_path": rel_path, "row_count": 1, "status": "synced", "description": description, "synced_at": synced_at})
    pd.DataFrame(rows, columns=["artifact_key", "source_path", "description", "content", "synced_at"]).to_sql("thesis_text_artifacts", conn, if_exists="replace", index=False)


def iter_seed_prediction_files(model_dir: Path) -> Iterable[tuple[str, str, Path]]:
    for seed_dir in sorted(model_dir.glob("seed_*")):
        if not seed_dir.is_dir():
            continue
        seed = seed_dir.name.replace("seed_", "")
        for split, filename in [("test", "test_predictions.csv"), ("natural_audit", "natural_audit_predictions.csv"), ("val", "val_predictions.csv")]:
            path = seed_dir / filename
            if path.exists():
                yield seed, split, path


def sync_predictions(conn: sqlite3.Connection, manifest: list[dict]) -> None:
    synced_at = datetime.now().isoformat(timespec="seconds")
    frames = []
    for model_name, rel_dir in PREDICTION_DIRS:
        model_dir = PROJECT_ROOT / rel_dir
        if not model_dir.exists():
            manifest.append({"artifact_key": f"predictions:{model_name}", "artifact_type": "predictions", "source_path": rel_dir, "row_count": None, "status": "missing", "description": "Model prediction directory", "synced_at": synced_at})
            continue
        model_rows = 0
        for seed, split, path in iter_seed_prediction_files(model_dir):
            df = read_csv(path)
            df.insert(0, "model_name", model_name)
            df.insert(1, "seed", seed)
            df.insert(2, "split", split)
            df.insert(3, "source_path", rel(path))
            frames.append(df)
            model_rows += len(df)
        manifest.append({"artifact_key": f"predictions:{model_name}", "artifact_type": "predictions", "source_path": rel_dir, "row_count": model_rows, "status": "synced" if model_rows else "no_prediction_files", "description": "Model prediction files", "synced_at": synced_at})

    if frames:
        pd.concat(frames, ignore_index=True, sort=False).to_sql("thesis_complaint_model_predictions", conn, if_exists="replace", index=False)
    else:
        pd.DataFrame().to_sql("thesis_complaint_model_predictions", conn, if_exists="replace", index=False)


def sync_final_model_summary(conn: sqlite3.Connection) -> None:
    pd.DataFrame(FINAL_MODEL_SUMMARY).to_sql("thesis_final_model_summary", conn, if_exists="replace", index=False)


def sync_round5_model_summary(conn: sqlite3.Connection, manifest: list[dict]) -> None:
    synced_at = datetime.now().isoformat(timespec="seconds")
    pd.DataFrame(ROUND5_MODEL_SUMMARY).to_sql("thesis_round5_model_summary", conn, if_exists="replace", index=False)
    manifest.append(
        {
            "artifact_key": "thesis_round5_model_summary",
            "artifact_type": "derived_table",
            "source_path": "results/round5_*",
            "row_count": len(ROUND5_MODEL_SUMMARY),
            "status": "synced",
            "description": "Round 5 multi-label model comparison summary",
            "synced_at": synced_at,
        }
    )


def sync_round5_model_inventory(conn: sqlite3.Connection, manifest: list[dict]) -> None:
    synced_at = datetime.now().isoformat(timespec="seconds")
    rows = []
    for item in ROUND5_MODEL_INVENTORY:
        model_path = PROJECT_ROOT / item["path"]
        row = dict(item)
        row["path_exists"] = model_path.exists()
        row["model_state_exists"] = (model_path / "model_state.pt").exists()
        row["metrics_exists"] = (model_path / "metrics.json").exists()
        row["tokenizer_exists"] = (model_path / "tokenizer").exists()
        row["synced_at"] = synced_at
        rows.append(row)
    pd.DataFrame(rows).to_sql("thesis_round5_model_inventory", conn, if_exists="replace", index=False)
    manifest.append(
        {
            "artifact_key": "thesis_round5_model_inventory",
            "artifact_type": "derived_table",
            "source_path": "models/my_tourxlm_r*",
            "row_count": len(rows),
            "status": "synced",
            "description": "Round 5 model directories available for demo and reproducibility",
            "synced_at": synced_at,
        }
    )


def sync_tapt_step_ablation(conn: sqlite3.Connection, manifest: list[dict]) -> None:
    synced_at = datetime.now().isoformat(timespec="seconds")
    path = PROJECT_ROOT / "results/tapt_step_ablation/ablation_summary.json"
    if not path.exists():
        manifest.append({"artifact_key": "tapt_step_ablation_points", "artifact_type": "derived_table", "source_path": rel(path), "row_count": None, "status": "missing", "description": "TAPT step ablation curve points", "synced_at": synced_at})
        return
    summary = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for step, macro in summary.get("test_macro_f1_by_step", {}).items():
        rows.append({
            "tapt_steps": int(step),
            "test_macro_f1": macro,
            "test_accuracy": summary.get("test_accuracy_by_step", {}).get(step),
            "audit_macro_f1": summary.get("audit_macro_f1_by_step", {}).get(step),
            "seed": summary.get("seed"),
            "note": "; ".join(summary.get("notes", [])),
        })
    pd.DataFrame(rows).sort_values("tapt_steps").to_sql("thesis_tapt_step_ablation", conn, if_exists="replace", index=False)
    manifest.append({"artifact_key": "tapt_step_ablation_points", "artifact_type": "derived_table", "source_path": rel(path), "row_count": len(rows), "status": "synced", "description": "TAPT step ablation curve points", "synced_at": synced_at})


def sync_derived_round4_tables(conn: sqlite3.Connection, manifest: list[dict]) -> None:
    synced_at = datetime.now().isoformat(timespec="seconds")
    valid_langs = {"en", "zh", "ms_related"}
    base = PROJECT_ROOT / "data/complaint_gold_round4"
    neg_all_path = base / "complaint_gold_neg_only_round4.csv"
    test_path = base / "complaint_gold_neg_only_test.csv"
    train_path = base / "complaint_gold_neg_only_train.csv"
    val_path = base / "complaint_gold_neg_only_val.csv"
    audit_path = base / "complaint_gold_natural_audit_neg_only.csv"

    if neg_all_path.exists():
        neg_all = read_csv(neg_all_path)
        neg_all_tri = neg_all[neg_all["lang_group_final"].isin(valid_langs)].copy()
        neg_all_tri.to_sql("thesis_round4_neg_all_trilingual", conn, if_exists="replace", index=False)
        manifest.append({"artifact_key": "thesis_round4_neg_all_trilingual", "artifact_type": "derived_table", "source_path": rel(neg_all_path), "row_count": len(neg_all_tri), "status": "synced", "description": "Negative-only Round 4 rows filtered to en/zh/ms_related", "synced_at": synced_at})

    if test_path.exists():
        test = read_csv(test_path)
        test_tri = test[test["lang_group_final"].isin(valid_langs)].copy()
        test_tri.to_sql("thesis_round4_neg_test_trilingual", conn, if_exists="replace", index=False)
        manifest.append({"artifact_key": "thesis_round4_neg_test_trilingual", "artifact_type": "derived_table", "source_path": rel(test_path), "row_count": len(test_tri), "status": "synced", "description": "Test split filtered to en/zh/ms_related; official n=528", "synced_at": synced_at})

    split_frames = []
    for split, path in [("train", train_path), ("val", val_path), ("test", test_path), ("audit", audit_path)]:
        if not path.exists():
            continue
        df = read_csv(path)
        df = df[df["lang_group_final"].isin(valid_langs)].copy()
        df.insert(0, "split_name", split)
        split_frames.append(df)
    if split_frames:
        combined = pd.concat(split_frames, ignore_index=True, sort=False)
        combined.to_sql("thesis_round4_model_eval_subset", conn, if_exists="replace", index=False)
        manifest.append({"artifact_key": "thesis_round4_model_eval_subset", "artifact_type": "derived_table", "source_path": "data/complaint_gold_round4/*.csv", "row_count": len(combined), "status": "synced", "description": "Combined trilingual train/val/test/audit subset used in thesis modelling narrative", "synced_at": synced_at})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sync thesis datasets/results into the local SQLite review database.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    parser.add_argument("--no-backup", action="store_true", help="Do not create a database backup before syncing.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    db_path = Path(args.db)
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    backup_path = None if args.no_backup else backup_db(db_path)
    manifest: list[dict] = []

    with sqlite3.connect(db_path) as conn:
        sync_csv_tables(conn, manifest)
        sync_json_artifacts(conn, manifest)
        sync_text_artifacts(conn, manifest)
        sync_predictions(conn, manifest)
        sync_final_model_summary(conn)
        sync_round5_model_summary(conn, manifest)
        sync_round5_model_inventory(conn, manifest)
        sync_tapt_step_ablation(conn, manifest)
        sync_derived_round4_tables(conn, manifest)
        write_manifest(conn, manifest)

    print(f"Database synced: {db_path}")
    if backup_path:
        print(f"Backup created: {backup_path}")
    synced = sum(1 for item in manifest if item["status"] == "synced")
    missing = sum(1 for item in manifest if item["status"] == "missing")
    print(f"Artifacts synced: {synced}; missing optional artifacts: {missing}")
    print("New/updated tables use prefix: thesis_*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
