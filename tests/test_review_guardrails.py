"""Regression tests for the application policy, not benchmark claims."""
import hashlib
import io

import pytest
from fastapi.testclient import TestClient

import app as backend

client = TestClient(backend.app)

EXAMPLE = {
    "question": "What is the refund policy?",
    "evidence": (
        "Customers may request a refund within 30 days of purchase. "
        "The original receipt is required. Refunds are returned to the "
        "original payment method. Shipping fees are non-refundable."
    ),
    "answer": (
        "Customers can request refunds within 90 days without a receipt. "
        "Shipping fees are refunded."
    ),
}


def test_unsupported_number_requests_review_even_at_low_model_risk(monkeypatch):
    monkeypatch.setattr(backend, "predict_risk", lambda *_: [0.01])
    data = client.post("/api/verify", json=EXAMPLE).json()
    assert data["risk_score"] == pytest.approx(0.01)
    assert data["model_decision"] == "ACCEPT"
    assert data["decision"] == "ABSTAIN"
    assert data["guardrail"] == "unsupported_number"
    assert data["features"]["numbers_absent_from_evidence"] == 1


def test_supported_number_does_not_trigger_numeric_rule(monkeypatch):
    monkeypatch.setattr(backend, "predict_risk", lambda *_: [0.01])
    request = dict(EXAMPLE, answer="Customers may request a refund within 30 days.")
    data = client.post("/api/verify", json=request).json()
    assert data["guardrail"] is None
    assert data["decision"] == "ACCEPT"


def test_actual_demo_contradiction_requests_review():
    response = client.post("/api/verify", json=EXAMPLE)
    assert response.status_code == 200
    data = response.json()
    assert data["decision"] == "ABSTAIN"
    assert data["guardrail"] == "unsupported_number"


def test_mismatched_hash_rejected_before_deserialization(tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"untrusted bytes")

    def must_not_load(*args, **kwargs):
        pytest.fail("Deserialization happened before integrity verification")

    monkeypatch.setattr(backend.joblib, "load", must_not_load)
    with pytest.raises(RuntimeError, match="differs"):
        backend.load_verified_checkpoint(path, "0" * 64)


def test_verified_bytes_are_passed_to_loader(tmp_path, monkeypatch):
    payload = b"test fixture"
    path = tmp_path / "model.joblib"
    path.write_bytes(payload)

    def fake_load(stream):
        assert isinstance(stream, io.BytesIO)
        assert stream.read() == payload
        return {"threshold": 0.5}

    monkeypatch.setattr(backend.joblib, "load", fake_load)
    result = backend.load_verified_checkpoint(
        path, hashlib.sha256(payload).hexdigest()
    )
    assert result["threshold"] == 0.5
