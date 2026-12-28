
import numpy as np
import pytest

from fastapi.testclient import TestClient

from app import app, threshold
from classical.baseline import calculate_features

client = TestClient(app)

VALID_REQUEST = {
    "question": "What is the refund policy?",
    "evidence": (
        "Customers may request a refund within "
        "30 days with the original receipt."
    ),
    "answer": (
        "Customers may request a refund "
        "within 30 days."
    ),
}


# ==================== API TESTS ====================

def test_health_endpoint():

    response = client.get("/api/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data[
        "evaluated_checkpoint_verified"
    ] is True


def test_homepage():

    response = client.get("/")

    assert response.status_code == 200

    assert "EvidenceGate" in response.text


def test_verification_endpoint():

    response = client.post(
        "/api/verify",
        json=VALID_REQUEST,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["decision"] in [
        "ACCEPT",
        "ABSTAIN"
    ]

    assert 0 <= data["risk_score"] <= 1

    assert data["latency_ms"] >= 0

    assert "features" in data


# ==================== GUARDRAIL TESTS ====================

@pytest.mark.parametrize(
    "evidence",
    ["", " ", "\n\t"]
)
def test_missing_evidence_abstains(evidence):

    request = {
        **VALID_REQUEST,
        "evidence": evidence
    }

    response = client.post(
        "/api/verify",
        json=request,
    )

    assert response.status_code == 200

    assert response.json()[
        "decision"
    ] == "ABSTAIN"


def test_whitespace_answer_abstains():

    request = {
        **VALID_REQUEST,
        "answer": "   "
    }

    response = client.post(
        "/api/verify",
        json=request,
    )

    assert response.status_code == 200

    assert response.json()[
        "decision"
    ] == "ABSTAIN"


def test_invalid_input_rejected():

    response = client.post(
        "/api/verify",
        json={"question": "Missing fields"}
    )

    assert response.status_code == 422


def test_oversized_input_rejected():

    request = {
        **VALID_REQUEST,
        "evidence": "x" * 30001
    }

    response = client.post(
        "/api/verify",
        json=request
    )

    assert response.status_code == 422


# ==================== MODEL TESTS ====================

def test_deterministic_inference():

    first = client.post(
        "/api/verify",
        json=VALID_REQUEST
    ).json()

    second = client.post(
        "/api/verify",
        json=VALID_REQUEST
    ).json()

    assert first["risk_score"] == pytest.approx(
        second["risk_score"],
        abs=1e-10
    )

    assert first["decision"] == second["decision"]


def test_decision_threshold_consistency():

    data = client.post(
        "/api/verify",
        json=VALID_REQUEST
    ).json()

    expected = (
        "ACCEPT"
        if data["risk_score"] <= threshold
        else "ABSTAIN"
    )

    assert data["decision"] == expected


# ==================== FEATURE TESTS ====================

def test_identical_text_overlap():

    features = calculate_features(
        "The refund period is 30 days.",
        "The refund period is 30 days.",
        "What is the refund period?"
    )

    assert features[0] == pytest.approx(1.0)

    assert features[1] == pytest.approx(0.0)

    assert features[2] == pytest.approx(1.0)


def test_unsupported_number_detection():

    features = calculate_features(
        "The refund period is 90 days.",
        "The refund period is 30 days.",
        "What is the refund period?"
    )

    assert features[4] == 1


def test_empty_evidence_features_are_finite():

    features = calculate_features(
        "Refunds are available.",
        "",
        "Are refunds available?"
    )

    assert len(features) == 12

    assert np.isfinite(features).all()


# ==================== RESEARCH RESULTS TESTS ====================

def test_research_results_endpoint():

    response = client.get("/api/results")

    assert response.status_code == 200

    data = response.json()

    required = [
        "manifest",
        "test_metrics",
        "test_policies",
        "test_intervals",
        "validation_baselines",
        "nli_comparison",
        "calibration",
        "stress_tests",
        "generator_generalization",
    ]

    for key in required:

        assert key in data


def test_official_test_manifest():

    data = client.get(
        "/api/results"
    ).json()

    manifest = data["manifest"]

    assert manifest["split"] == "official test"
    assert manifest["test_responses"] == 875
    assert manifest["test_sources"] == 150


def test_policy_accounting():

    data = client.get(
        "/api/results"
    ).json()

    for row in data["test_policies"]:

        assert (
            row["accepted"]
            + row["abstained"]
            == row["responses"]
        )

        assert 0 <= row["coverage"] <= 1

        if row["accepted"] == 0:

            assert row["accepted_risk"] is None

        else:

            expected_risk = (
                row["hallucinations"]
                / row["accepted"]
            )

            assert row[
                "accepted_risk"
            ] == pytest.approx(expected_risk)
