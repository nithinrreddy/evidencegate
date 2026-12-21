
# EvidenceGate

[![CI](https://github.com/nithinrreddy/evidencegate/actions/workflows/ci.yml/badge.svg)](https://github.com/nithinrreddy/evidencegate/actions/workflows/ci.yml)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-EvidenceGate-green)](https://evidencegate-p3pz.onrender.com)

Hallucination detection and selective answering for RAG systems.

I started this project with a simple question: can we identify
when an AI-generated answer is unreliable before showing it
to the user?

Rather than building another RAG chatbot, this project focuses
on evaluating the answers themselves. It compares classical
ML and transformer-based approaches, investigates confidence
calibration, and tests when a system should abstain from
answering.

## Results

Evaluated on the official RAGTruth QA test split:
875 responses across 150 source groups.

| Metric | Generator-only baseline | EvidenceGate |
|---|---:|---:|
| ROC AUC | 0.7166 | **0.8295** |
| Average precision | 0.2983 | **0.5918** |
| Macro F1 | 0.5972 | **0.7361** |
| Accuracy | 76.57% | **83.89%** |
| Brier score | 0.1565 | **0.1259** |

The global abstention policy reduced the observed hallucination
rate among accepted answers from 18.29% to 8.07%, while
retaining 68% of responses.

The 95% source-bootstrap confidence interval for accepted-answer
risk was 5.68%–10.54%, so the experiment does not establish
a guaranteed risk below 10%.

## What I found

A few results were different from what I initially expected.

- The combined TF-IDF and evidence-feature classifier
  outperformed MiniLM NLI and their fixed hybrid on the
  full validation set.
- Probability calibration reduced expected calibration error
  from 0.0601 to 0.0377, but the threshold selected to target
  10% hallucination risk produced 17.36% risk on validation.
- Leaving one LLM generator out of development had relatively
  little impact on average ROC AUC, but calibration worsened.
- Generator-specific thresholds performed identically to
  simply accepting responses from lower-risk generators.
- The conservative statistical policy abstained on every
  response.

These findings are retained in the repository rather than
discarded in favor of better-looking results.

## Model comparison

Development validation set: 971 responses.

| Model | Macro F1 | ROC AUC |
|---|---:|---:|
| Majority class | 0.4025 | 0.5000 |
| TF-IDF response only | 0.6436 | 0.7397 |
| Evidence features only | 0.6871 | 0.7743 |
| TF-IDF + evidence features | **0.7292** | **0.8143** |
| MiniLM NLI | — | 0.6265 |
| Classical + NLI hybrid | — | 0.7972 |

The NLI experiment evaluated 9,548 evidence–claim pairs.

A paired source-level bootstrap estimated the ROC AUC
difference between the hybrid and classical model as
-0.0171 (95% CI: [-0.0313, -0.0033]).

For this implementation, the simpler model was both faster
and better on validation.

## Architecture

```mermaid
flowchart TD
    A[Question + Evidence + Answer] --> B[TF-IDF Features]
    A --> C[Evidence Features]
    B --> D[Logistic Regression]
    C --> D
    D --> E[Platt Calibration]
    E --> F[Decision Policy]
    F --> G[Release Recommendation]
    F --> H[Abstain / Review]
```

The final detector combines lexical evidence features with
TF-IDF representations of the answer. Logistic regression
produces classification scores, which are calibrated using
Platt scaling before being passed to the decision policy.

FastAPI serves the saved model through a small interactive
web application.

## Risk–coverage curve

![Official QA test risk–coverage curve](results/official_risk_coverage.png)

The curve is computed from saved, frozen official test predictions. It shows
the observed hallucination rate as the model accepts more answers, starting
with the lowest estimated risk. The marked operating point was selected
before test evaluation. The curve is descriptive, not a threshold-tuning
exercise or a guarantee on new data. Recreate the figure with
`python plot_risk_coverage.py` using the saved predictions.

## Live application review rules

During a manual demo check, an answer changed the refund period from 30 to
90 days and reversed other policy details. Although unsupported, it received
an estimated risk of 11.43%, below the frozen 36.48% threshold. This is a
failure of the original detector, not an improvement in the benchmark.

The application now requests review when a numeric expression in the answer
is absent from the supplied evidence. It retains the original risk score
and exposes the model-only decision alongside the final recommendation.
The rule can flag valid calculations or differently formatted numbers,
and cannot detect every contradiction (especially negation without numbers).

This is an application-level heuristic, not a retrained model. The official
test metrics and threshold have not changed; the added rule's precision,
recall and coverage are not yet evaluated on an independent benchmark.

## Abstention policies

Official held-out test results:

| Policy | Coverage | Accepted hallucination rate |
|---|---:|---:|
| Accept everything | 100% | 18.29% |
| Global threshold | 68.00% | 8.07% |
| Generator-specific | 33.26% | 2.06% |
| Generator identity only | 33.26% | 2.06% |
| Conservative | 0% | Undefined |

The generator-specific policy did not demonstrate additional
decision-making benefit over generator identity alone.

The conservative policy used an upper confidence bound
with a multiple-comparison correction. It found insufficient
evidence to accept responses under the chosen risk target.

## Evidence stress tests

To check whether the classifier reacts to changes in
supporting evidence, I ran several controlled perturbations
on the validation set.

| Evidence condition | Mean estimated risk |
|---|---:|
| Original | 32.20% |
| Reordered passages | 32.20% |
| Half removed | 72.61% |
| Different source | 84.03% |
| No evidence | 94.17% |

These are model risk scores, not measured hallucination
rates. Modifying the evidence may invalidate the original
human annotations.

## Dataset

[RAGTruth](https://github.com/ParticleMedia/RAGTruth) is a
human-annotated hallucination detection benchmark.

This project uses its completed question-answering responses.

- 17,790 responses in the original corpus.
- 4,892 usable development responses.
- 875 official held-out test responses.
- Six historical LLM generators.

The target indicates whether a response contains at least
one annotated hallucination span.

Splits are grouped by source ID to avoid data leakage between
related responses. Separate development partitions are used
for fitting, calibration and threshold selection.

The official test set was kept separate throughout
development.

See [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md).

## Run locally

The verification application does not require a GPU or
an external LLM API.

```bash
git clone https://github.com/nithinrreddy/evidencegate.git
cd evidencegate
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

Linux / macOS:

```bash
.venv/bin/python -m pip install -r requirements-app.txt
.venv/bin/python -m uvicorn app:app --port 8000
```

Open http://127.0.0.1:8000.

The interface accepts a question, supporting evidence and
a generated answer. It displays an estimated hallucination
risk, an abstention recommendation and evidence-overlap
indicators.

API documentation: http://127.0.0.1:8000/docs

The saved checkpoint is verified against the official
evaluation manifest using SHA-256 at application startup.

## Reproduce the experiments

Download RAGTruth into the external directory:

```bash
git clone https://github.com/ParticleMedia/RAGTruth.git external/RAGTruth
```

Install the application dependencies and the compatible
PyTorch and Transformers research dependencies recorded
in requirements.txt.

Run the experiments in order:

```bash
python baseline.py
python transformer_verifier.py --groups 0
python calibration.py
python generalization.py
python risk_control.py
python stress_test.py
python final_evaluation.py
```

The original dependency snapshot was collected on Windows,
so research dependencies may require platform-specific
adjustments.

Experiment outputs, individual predictions and split
assignments are stored in `results/`.

## Tests

17 automated tests passed locally, covering API endpoints,
input validation, model inference, evidence guardrails,
feature calculations and evaluation integrity.

```bash
python -m pytest -v
```

Docker configuration and a GitHub Actions workflow are
included.

```bash
docker build -t evidencegate .
docker run --rm -p 8000:8000 evidencegate
```

## Repository structure

```text
.
├── baseline.py
├── transformer_verifier.py
├── calibration.py
├── generalization.py
├── risk_control.py
├── stress_test.py
├── final_evaluation.py
├── app.py
├── static/
├── models/
├── results/
├── tests/
├── .github/workflows/
├── Dockerfile
├── requirements-app.txt
├── requirements.txt
└── EVALUATION_PROTOCOL.md
```

## Limitations

- Evaluation is limited to the selected RAGTruth QA subset.
- Lexical overlap is not proof of factual correctness.
- The NLI implementation checks a limited number of claims
  and retrieved evidence chunks.
- Calibration and risk thresholds may not generalize under
  distribution shift.
- The statistical policy depends on sampling assumptions.
- The live application adds a missing-evidence guardrail
  beyond the original benchmark policy.
- This is an answer-verification prototype, not a complete
  RAG generation system or a production safety guarantee.




## Reference

Niu, C., Wu, Y., Zhu, J., Xu, S., Shum, K., Zhong, R., Song, J., & Zhang, T.
(2024). [RAGTruth: A Hallucination Corpus for Developing Trustworthy
Retrieval-Augmented Language Models](https://aclanthology.org/2024.acl-long.585/).
ACL 2024, pp. 10862–10878. DOI: 10.18653/v1/2024.acl-long.585.
