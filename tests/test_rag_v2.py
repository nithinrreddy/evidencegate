from fastapi.testclient import TestClient
import app

client = TestClient(app.app)

DOCUMENT = (
    "Customers can request refunds within 30 days of purchase.\n\n"
    "Shipping takes five business days.\n\n"
    "Customers requesting refunds must provide their original receipt."
)


def test_supported_answer(monkeypatch):

    monkeypatch.setattr(
        app,
        "generate_answer",
        lambda question, evidence: (
            "Customers can request a refund within 30 days "
            "of purchase and must provide their original receipt."
        )
    )

    response = client.post("/api/ask", json={
        "question": "What is the refund policy?",
        "document": DOCUMENT,
        "top_k": 2
    })

    assert response.status_code == 200
    result = response.json()

    assert result["decision"] == "ACCEPT"
    assert result["answer"] is not None
    assert len(result["passages"]) == 2


def test_unsupported_number(monkeypatch):

    monkeypatch.setattr(
        app,
        "generate_answer",
        lambda question, evidence: (
            "Customers can request refunds within 90 days."
        )
    )

    response = client.post("/api/ask", json={
        "question": "What is the refund policy?",
        "document": DOCUMENT,
        "top_k": 2
    })

    assert response.status_code == 200
    result = response.json()

    assert result["decision"] == "ABSTAIN"
    assert result["answer"] is None
    assert result["verification"]["guardrail"] == "unsupported_number"


def test_no_matching_evidence():

    response = client.post("/api/ask", json={
        "question": "Who founded Microsoft?",
        "document": DOCUMENT,
        "top_k": 2
    })

    assert response.status_code == 200
    result = response.json()

    assert result["decision"] == "ABSTAIN"
    assert result["answer"] is None
    assert result["risk_score"] is None