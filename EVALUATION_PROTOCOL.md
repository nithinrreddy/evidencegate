# EvidenceGate Final Evaluation Protocol

This protocol was finalized after development experiments
and before official held-out test evaluation.

## Dataset

RAGTruth official test split, QA task, quality = good.

## Frozen detector

TF-IDF response features and lexical evidence features,
logistic regression and Platt probability calibration.

## Comparisons

- Generator-identity-only baseline.
- Learned EvidenceGate detector.
- Global abstention policy.
- Generator-specific abstention policy.
- Conservative statistical policy.
- Generator-identity-only decision policy.

## Evaluation metrics

ROC AUC, average precision, macro F1, Brier score,
expected calibration error, coverage and hallucination
rate among accepted responses.

Source-level bootstrap intervals use 1,000 resamples.

## Rules

No model fitting, threshold tuning or feature selection
using official test outcomes.

Abstaining on every response does not establish zero risk.

Negative findings will be retained and reported.