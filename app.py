import hashlib
import io
import json
import time
from pathlib import Path

from fastapi import HTTPException
from rag.retrieval_v2 import split_text, retrieve_evidence
from rag.generator_v2 import generate_answer
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from classical.baseline import calculate_features
from classical.risk_control import predict_risk

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "models" / "evidencegate.joblib"
HTML_PATH = ROOT / "static" / "index.html"


def load_verified_checkpoint(model_path, expected_hash):
    """Load only the trusted, evaluated artifact after checking its bytes."""
    payload = model_path.read_bytes()
    actual_hash = hashlib.sha256(payload).hexdigest()
    if actual_hash != expected_hash:
        raise RuntimeError(
            "Model differs from officially evaluated checkpoint."
        )
    # The manifest must itself come from a trusted repository.
    # Joblib is not a safe format for untrusted model uploads.
    return joblib.load(io.BytesIO(payload))


with open(RESULTS / "official_test_manifest.json", encoding="utf-8") as f:
    manifest = json.load(f)

checkpoint = load_verified_checkpoint(
    MODEL_PATH, manifest["model_sha256"]
)
threshold = float(checkpoint["threshold"])

app = FastAPI(
    title="EvidenceGate",
    description=(
        "Evidence-aware hallucination detection "
        "and selective answer verification"
    ),
    version="1.1.0",
)


class VerificationRequest(BaseModel):
    question: str = Field(min_length=1, max_length=3000)
    evidence: str = Field(max_length=30000)
    answer: str = Field(min_length=1, max_length=10000)


@app.get("/")
def home():
    return FileResponse(HTML_PATH)

@app.get("/rag")
def rag_page():
    return FileResponse(ROOT / "static" / "rag.html")

@app.get("/api/health")
def health():
    return {
        "status": "healthy",
        "model": "EvidenceGate Classical",
        "evaluated_checkpoint_verified": True,
        "threshold": threshold,
        "application_policy": "numeric_review_v1",
    }


@app.post("/api/verify")
def verify(request: VerificationRequest):
    start = time.perf_counter()

    df = pd.DataFrame([{
        "question": request.question,
        "evidence": request.evidence,
        "response": request.answer,
    }])

    features = calculate_features(
        request.answer, request.evidence, request.question
    )
    risk = float(predict_risk(df, checkpoint)[0])
    missing_numbers = int(features[4])

    # Preserve the original, evaluated model decision.
    model_decision = "ACCEPT" if risk <= threshold else "ABSTAIN"

    # Extra application policy: not evaluated on the official test set.
    # Missing numbers can also arise from valid calculations/paraphrases.
    # Therefore request review rather than declare hallucination.
    guardrail = None
    if not request.answer.strip():
        guardrail = "empty_answer"
        reason = "The answer is empty."
    elif not request.question.strip():
        guardrail = "empty_question"
        reason = "The question is empty."
    elif not request.evidence.strip():
        guardrail = "missing_evidence"
        reason = "No supporting evidence was supplied."
    elif missing_numbers > 0:
        guardrail = "unsupported_number"
        reason = (
            "At least one numeric expression in the answer is absent "
            "from the supplied evidence. Review the original source; "
            "this may be a contradiction or a legitimate calculation."
        )
    elif model_decision == "ACCEPT":
        reason = (
            "The estimated risk is below the selected threshold. "
            "This is not proof of factual correctness."
        )
    else:
        reason = "The estimated risk exceeds the selected threshold."

    decision = "ABSTAIN" if guardrail else model_decision

    return {
        "decision": decision,
        "model_decision": model_decision,
        "guardrail": guardrail,
        "reason": reason,
        "risk_score": risk,
        "threshold": threshold,
        "features": {
            "word_overlap": float(features[0]),
            "unsupported_word_fraction": float(features[1]),
            "jaccard_similarity": float(features[2]),
            "question_overlap": float(features[3]),
            "numbers_absent_from_evidence": missing_numbers,
            "bigram_overlap": float(features[5]),
            "minimum_sentence_overlap": float(features[6]),
        },
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "disclaimer": (
            "Research prototype. Estimated risk is not proof of "
            "factual correctness. Application review rules are "
            "additional to the evaluated model policy."
        ),
    }

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=3000)
    document: str = Field(min_length=1, max_length=100000)
    top_k: int = Field(default=3, ge=1, le=5)
    
@app.post("/api/ask")
def ask(request: AskRequest):

    # 1. Retrieve evidence
    chunks = split_text(request.document)

    try:
        passages = retrieve_evidence(
            request.question,
            chunks,
            request.top_k
        )

    except ValueError as exc:
        if "empty vocabulary" not in str(exc).lower():
            raise
        passages = []

    if not passages:
        return {
            "decision": "ABSTAIN",
            "answer": None,
            "reason": "No matching evidence retrieved.",
            "passages": [],
            "risk_score": None
        }

    evidence = "\n\n".join(
        passage["text"] for passage in passages
    )

    if len(evidence) > 30000:
        raise HTTPException(
            status_code=422,
            detail="Retrieved evidence is too long."
        )

    # 2. Generate answer using Qwen
    try:
        answer = generate_answer(
            request.question,
            evidence
        )

    except (OSError, ValueError, KeyError, RuntimeError):
        raise HTTPException(
            status_code=503,
            detail="Qwen generation unavailable. Check Ollama."
        )

    if answer.strip().upper().rstrip(".") == "INSUFFICIENT_EVIDENCE":
        return {
            "decision": "ABSTAIN",
            "answer": None,
            "reason": "The LLM reported insufficient evidence.",
            "passages": passages,
            "risk_score": None
        }

    # 3. Verify the generated answer
    verification = verify(
        VerificationRequest(
            question=request.question,
            evidence=evidence,
            answer=answer
        )
    )

    # 4. Return the final decision
    return {
        "decision": verification["decision"],
        "answer": (
            answer
            if verification["decision"] == "ACCEPT"
            else None
        ),
        "reason": verification["reason"],
        "risk_score": verification["risk_score"],
        "threshold": verification["threshold"],
        "passages": passages,
        "verification": verification
    }
def read_results(filename):
    df = pd.read_csv(RESULTS / filename)
    return json.loads(df.to_json(orient="records"))


@app.get("/api/results")
def results():
    return {
        "manifest": manifest,
        "test_metrics": read_results("official_test_metrics.csv"),
        "test_policies": read_results("official_test_policies.csv"),
        "test_intervals": read_results("official_test_intervals.csv"),
        "validation_baselines": read_results("baseline_comparison.csv"),
        "nli_comparison": read_results("nli_comparison_full.csv"),
        "calibration": read_results("calibration_metrics.csv"),
        "stress_tests": read_results("stress_test_results.csv"),
        "generator_generalization": read_results("generator_generalization.csv"),
        "distilbert_training": read_results( "v2_distilbert/training_history.csv"),
        "deberta_training": read_results(
        "v2_deberta/training_history.csv"),
        "deberta_hybrid": read_results(
        "v2_deberta/hybrid_comparison.csv"
        ),
    }
