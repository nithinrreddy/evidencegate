
import hashlib
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from baseline import calculate_features
from risk_control import predict_risk

ROOT = Path(__file__).resolve().parent

RESULTS = ROOT / "results"
MODEL_PATH = ROOT / "models" / "evidencegate.joblib"
HTML_PATH = ROOT / "static" / "index.html"

checkpoint = joblib.load(MODEL_PATH)

threshold = float(
    checkpoint["threshold"]
)

# Check that the served model is the evaluated model
with open(
    RESULTS / "official_test_manifest.json",
    encoding="utf-8"
) as f:

    manifest = json.load(f)

actual_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

if actual_hash != manifest["model_sha256"]:
    raise RuntimeError(
        "Model differs from officially evaluated checkpoint."
    )

app = FastAPI(
    title="EvidenceGate",
    description=(
        "Evidence-aware hallucination detection "
        "and selective answer verification"
    ),
    version="1.0.0",
)


class VerificationRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=3000
    )

    evidence: str = Field(
        max_length=30000
    )

    answer: str = Field(
        min_length=1,
        max_length=10000
    )


@app.get("/")
def home():

    return FileResponse(HTML_PATH)


@app.get("/api/health")
def health():

    return {
        "status": "healthy",
        "model": "EvidenceGate Classical",
        "evaluated_checkpoint_verified": True,
        "threshold": threshold,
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
        request.answer,
        request.evidence,
        request.question,
    )

    risk = float(
        predict_risk(df, checkpoint)[0]
    )

    # Application-level safety rules
    if not request.answer.strip():

        decision = "ABSTAIN"
        reason = "The answer is empty."

    elif not request.question.strip():

        decision = "ABSTAIN"
        reason = "The question is empty."

    elif not request.evidence.strip():

        decision = "ABSTAIN"
        reason = (
            "No supporting evidence was supplied."
        )

    elif risk <= threshold:

        decision = "ACCEPT"

        reason = (
            "The estimated hallucination risk "
            "is below the selected threshold."
        )

    else:

        decision = "ABSTAIN"

        reason = (
            "The estimated hallucination risk "
            "exceeds the selected threshold."
        )

    return {
        "decision": decision,
        "reason": reason,
        "risk_score": risk,
        "threshold": threshold,
        "features": {
            "word_overlap": float(features[0]),
            "unsupported_word_fraction": float(
                features[1]
            ),
            "jaccard_similarity": float(
                features[2]
            ),
            "question_overlap": float(
                features[3]
            ),
            "numbers_absent_from_evidence": int(
                features[4]
            ),
            "bigram_overlap": float(features[5]),
            "minimum_sentence_overlap": float(
                features[6]
            ),
        },
        "latency_ms": round(
            (time.perf_counter() - start) * 1000,
            2,
        ),
        "disclaimer": (
            "Research prototype. Estimated risk "
            "is not proof of factual correctness."
        ),
    }


def read_results(filename):

    df = pd.read_csv(
        RESULTS / filename
    )

    return json.loads(
        df.to_json(orient="records")
    )


@app.get("/api/results")
def results():

    return {
        "manifest": manifest,
        "test_metrics": read_results(
            "official_test_metrics.csv"
        ),
        "test_policies": read_results(
            "official_test_policies.csv"
        ),
        "test_intervals": read_results(
            "official_test_intervals.csv"
        ),
        "validation_baselines": read_results(
            "baseline_comparison.csv"
        ),
        "nli_comparison": read_results(
            "nli_comparison_full.csv"
        ),
        "calibration": read_results(
            "calibration_metrics.csv"
        ),
        "stress_tests": read_results(
            "stress_test_results.csv"
        ),
        "generator_generalization": read_results(
            "generator_generalization.csv"
        ),
    }
