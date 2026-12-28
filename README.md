# EvidenceGate

Hallucination detection for LLM-generated answers.

I built this project to explore whether we can identify
unsupported AI-generated answers before showing them to users.

The project compares classical NLP, fine-tuned transformers
and hybrid models. It also includes a working RAG application
that retrieves evidence, generates an answer and estimates
its hallucination risk.

[Live verification demo](https://evidencegate-p3pz.onrender.com)

## How it works

1. The user provides a document and asks a question.
2. TF-IDF and cosine similarity retrieve relevant passages.
3. Qwen 2.5 generates an answer using the retrieved evidence.
4. A trained classifier estimates hallucination risk.
5. The system displays or withholds the answer based on
   its decision threshold.

```mermaid
flowchart TD
    A[Question + Document] --> B[TF-IDF Retrieval]
    B --> C[Retrieved Evidence]
    C --> D[Qwen 2.5]
    D --> E[Generated Answer]
    C --> F[EvidenceGate Verifier]
    E --> F
    F --> G[Accept Answer]
    F --> H[Abstain]
```

## Dataset

I used the [RAGTruth](https://github.com/ParticleMedia/RAGTruth)
dataset, which contains human-annotated hallucinations in
LLM-generated responses.

After filtering for usable question-answering examples:

| Split | Responses |
|---|---:|
| Training | 3,921 |
| Validation | 971 |
| Original held-out test | 875 |

Responses are grouped by source ID during splitting to
prevent leakage between related examples.

## Model comparison

I started with TF-IDF and Logistic Regression, added
12 evidence-based features, and then experimented with
transformer fine-tuning and model fusion.

Results on the 971-example development validation set:

| Model | Macro F1 | ROC AUC |
|---|---:|---:|
| Majority-class baseline | 0.4025 | 0.5000 |
| TF-IDF only | 0.6436 | 0.7397 |
| Evidence features only | 0.6871 | 0.7743 |
| TF-IDF + Evidence + Logistic Regression | 0.7292 | 0.8143 |
| MiniLM NLI | - | 0.6265 |
| Classical + MiniLM | - | 0.7972 |
| DistilBERT | 0.6575 | 0.7179 |
| DistilBERT + Evidence | 0.6772 | 0.7516 |
| DeBERTa-v3-base | 0.7171 | 0.7921 |
| Classical + DeBERTa (70:30) | 0.7334 | **0.8255** |

The hybrid combines prediction scores from the classical
model and DeBERTa using weighted soft voting.

An interesting finding was that the transformer models did
not consistently outperform classical NLP on their own.
However, combining DeBERTa with the classical classifier
improved validation ROC AUC.

These hybrid results are exploratory because the weights
were selected using validation data.

## Held-out evaluation

The original calibrated classical classifier achieved the
following results on 875 held-out RAGTruth responses:

| Metric | Score |
|---|---:|
| ROC AUC | 0.8295 |
| Accuracy | 83.89% |
| Macro F1 | 0.7361 |
| Average precision | 0.5918 |
| Brier score | 0.1259 |

The majority-class baseline accuracy was approximately 81.7%.

With a risk-based abstention policy, the observed
hallucination rate among accepted answers decreased from
18.29% to 8.07%, while retaining 68% of responses.

The 95% confidence interval for accepted-answer risk was
5.68% to 10.54%, so this does not guarantee risk below 10%.

![Risk coverage curve](results/official_risk_coverage.png)

## Application

The application has two modes:

- Document Q&A: retrieves evidence, generates an answer
  using Qwen and verifies it.
- Manual verification: checks a supplied answer against
  supporting evidence.

The current application uses the calibrated classical
classifier. The hybrid remains an experimental candidate
until it has been separately calibrated and evaluated.

## Tech stack

- Python, Pandas, NumPy
- Scikit-learn, TF-IDF, Logistic Regression
- PyTorch, Hugging Face Transformers
- DistilBERT, DeBERTa
- Qwen 2.5, Ollama
- FastAPI, HTML, CSS, JavaScript
- Pytest, Docker, GitHub Actions

## Repository structure

- `classical/` - Classical ML, calibration and risk estimation
- `experiments/` - Transformer and hybrid model experiments
- `evaluation/` - Model evaluation and robustness tests
- `rag/` - Document retrieval and answer generation
- `models/` - Inference model checkpoint
- `results/` - Experiment results and evaluation metrics
- `static/` - Web interface
- `tests/` - Automated tests
- `app.py` - FastAPI application

## Run locally

```bash
git clone https://github.com/nithinrreddy/evidencegate.git
cd evidencegate
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-app.txt
python -m uvicorn app:app --port 8000
```

Open http://127.0.0.1:8000 for manual verification.

For document Q&A, install Ollama, ensure it is running,
and download Qwen:

```bash
ollama pull qwen2.5:1.5b-instruct
```

Open http://127.0.0.1:8000/rag.

The Qwen-powered demo runs locally and does not require
a paid LLM API. The public verification demo does not
run the local Ollama instance.

## Reproduce the V2 experiments

Download the dataset:

```bash
git clone https://github.com/ParticleMedia/RAGTruth.git external/RAGTruth
```

Install the research dependencies in a compatible Python
environment with PyTorch and Transformers.

```bash
python -m experiments.transformers.prepare_v2_data
python -m experiments.transformers.train_distilbert_v2
python -m experiments.transformers.train_deberta_v2 --epochs 3 --batch-size 4
python -m experiments.hybrid.hybrid_v2
python -m experiments.hybrid.hybrid_deberta_v2
```

The transformer training scripts require a GPU for full
training. Large model checkpoints are not included in Git.

Training histories and validation predictions are available
in the results directory.

## Tests

25 automated tests passed locally, including tests for
retrieval, answer verification and abstention.

```bash
python -m pytest tests -q
```

## Limitations

- High vocabulary overlap does not always mean an answer
  is factually correct.
- The classical model can struggle with negation and
  semantic contradictions.
- Transformer inputs are limited to 512 tokens.
- The hybrid needs independent evaluation and calibration.
- The end-to-end Qwen pipeline has been functionally tested,
  but its hallucination detection performance has not yet
  been established on a separate benchmark.

This is a learning and research project, not a production
fact-checking system.