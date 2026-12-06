"""
API tests for the model service. Train a model first, then from the ml/ folder:
    python -m pytest tests -q
"""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import app  # noqa: E402

client = TestClient(app)

SPAM = {
    "subject": "Congratulations, you won!",
    "content": "Claim your FREE gift card now! Limited time offer, click here to claim your cash prize.",
}
PHISHING = {
    "subject": "Account suspended",
    "content": "Your account has been suspended. We noticed unusual activity on your PayPal account. "
    "Please verify your identity within 24 hours to restore access. Log in here to confirm "
    "your billing information or your account will be permanently closed.",
}
NORMAL = {
    "subject": "Meeting notes",
    "content": "Hi team, attaching the notes from today's meeting. Let me know if I missed anything before Thursday.",
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_info():
    info = client.get("/model-info").json()
    assert {"model", "model_name", "feature_set"} <= info.keys()


@pytest.mark.parametrize("email", [SPAM, PHISHING])
def test_flags_spam_and_phishing(email):
    body = client.post("/predict", json=email).json()
    assert body["label"] == "spam"
    assert 0.5 <= body["probability"] <= 1
    assert body["warning_signs"], "spam results should explain why"


def test_normal_email_is_ham():
    body = client.post("/predict", json=NORMAL).json()
    assert body["label"] == "ham"
    assert body["probability"] < 0.5
    assert body["warning_signs"] == []


def test_subject_is_optional():
    response = client.post("/predict", json={"content": NORMAL["content"]})
    assert response.status_code == 200


def test_empty_content_is_rejected():
    response = client.post("/predict", json={"subject": "hi", "content": ""})
    assert response.status_code == 422
