# Reproducibility and Claim Discipline

## Final controlled comparison

- Models: XLM-R-ML and MY-TourXLM-R-ML v2
- Seeds: 13, 42, 77, 123, 3407
- Primary metric: multi-label macro-F1
- Primary difference: +0.0198
- Sample-level row-aligned paired bootstrap 95% CI: [0.0074, 0.0322]
- Bootstrap resamples: 1,000
- Interpretation: conditional on the five trained seeds

The five concordant seed directions are reported as a stability observation. The paired bootstrap interval is the primary uncertainty statement.

## Exposure audit

The continued-pretraining corpus predates the final v2 benchmark. Exact normalized-text auditing found final controlled rows that had appeared as unlabeled text during earlier continued pretraining. No labels were exposed, but the exposure is asymmetric between the adapted and baseline encoders.

Two post-hoc checks are therefore retained:

- 413 unmatched controlled test rows: +0.0167, CI [0.0038, 0.0298].
- Unmatched validation threshold reselection followed by unmatched testing: +0.0153, CI [0.0020, 0.0286].

These are nested sensitivity analyses, not independent replications. A future publication-grade rerun should freeze all evaluation sets before reconstructing the continued-pretraining corpus and training checkpoints.

## External evaluation

The architecture effect does not reproduce on every held-out set:

- Path B: XLM-R-ML 0.6510 versus MY-TourXLM-R-ML 0.6318; difference -0.0192; CI [-0.0628, 0.0196].
- Native Malay: XLM-R-ML 0.5894 versus MY-TourXLM-R-ML 0.5674; difference -0.0219; CI [-0.0482, 0.0406].

Both intervals cross zero. The repository therefore does not claim universal external superiority. Data augmentation, gate behavior, deployment-pipeline effects, and architecture effects are described separately.

## Annotation evidence

Raw pre-adjudication agreement differs by stage:

- Blind pilot: MASI alpha 0.7553.
- Path A scale-up: 0.2397.
- Path B public-source held-out annotation: 0.5965.
- Native Malay annotation: 0.2808.

Final benchmark reliability rests on auditable logic validation, additional review, majority resolution, and adjudication. Agreement is never recomputed after adjudication and presented as if it were independent agreement.

## Leakage controls

- Normalized-text grouping is used for the final sentiment split.
- Final complaint split manifests have zero normalized-text overlap across train/validation/test/held-out partitions.
- TAPT/evaluation exposure is reported separately as described above.
- Thresholds are selected on validation data, never on held-out evaluation sets.

## Reproduction order

1. Audit source schemas and normalized-text hashes.
2. Build grouped and locked datasets.
3. Train matched baselines and adapted models with the same five seeds.
4. Select per-label thresholds on validation predictions.
5. Evaluate controlled and held-out partitions without tuning them.
6. Run row-aligned paired bootstrap analyses.
7. Run software integration, browser, stress, and synchronization checks.
