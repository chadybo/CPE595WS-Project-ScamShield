"""
ScamShield model service.

Uses the best tuned model from train_models.py if it exists,
otherwise the logistic regression baseline from train_baseline.py.

Run from the ml/ folder:
    uvicorn serve:app --port 8000
"""

import json
import re
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from explain import term_weights, top_terms

MODELS_DIR = Path(__file__).resolve().parent / "models"
BEST_MODEL = MODELS_DIR / "best_app.joblib"
BASELINE_MODEL = MODELS_DIR / "baseline_app.joblib"

if BEST_MODEL.exists():
    MODEL_PATH = BEST_MODEL
    MODEL_INFO = json.loads((MODELS_DIR / "best_app.json").read_text())
elif BASELINE_MODEL.exists():
    MODEL_PATH = BASELINE_MODEL
    MODEL_INFO = {"model": "logreg", "model_name": "Logistic regression (baseline)", "feature_set": "text_only"}
else:
    raise SystemExit("No model found. Run `python train_models.py` (or train_baseline.py) first.")

model = joblib.load(MODEL_PATH)
vectorizer = model.named_steps["features"].named_transformers_["text"]
weights = term_weights(model.named_steps["clf"])

URGENCY = re.compile(r"\b(urgent|immediately|act now|limited|expires?|final notice|asap|suspended)\b", re.I)
MONEY = re.compile(r"\b(cash|prize|win|winner|free|money|\$\d+|reward|refund|gift card|fee)\b", re.I)
LINK = re.compile(r"https?://|www\.|click (here|below)|link below", re.I)
CREDENTIALS = re.compile(r"\b(password|verify your (account|identity)|log ?in|ssn|bank account|billing information)\b", re.I)

app = FastAPI(title="ScamShield model service")


class Message(BaseModel):
    subject: str = ""
    content: str = Field(min_length=1, max_length=20000)


def warning_signs(text: str, flagged: list[str]) -> list[str]:
    signs = []
    if URGENCY.search(text):
        signs.append("Uses urgent or time-pressure language")
    if MONEY.search(text):
        signs.append("Mentions money, prizes, fees, or free offers")
    if LINK.search(text):
        signs.append("Contains a link. Check where it really goes before clicking")
    if CREDENTIALS.search(text):
        signs.append("Asks about passwords, logins, or account details")
    if flagged:
        signs.append("Words the model flagged: " + ", ".join(flagged))
    return signs


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_INFO["model_name"]}


@app.get("/model-info")
def model_info():
    return MODEL_INFO


@app.post("/predict")
def predict(msg: Message):
    text = f"{msg.subject} {msg.content}"
    prob = float(model.predict_proba(pd.DataFrame({"text": [text]}))[0, 1])
    label = "spam" if prob >= 0.5 else "ham"
    signs = warning_signs(text, top_terms(vectorizer, weights, text)) if label == "spam" else []
    return {
        "label": label,
        "probability": round(prob, 4),
        "warning_signs": signs,
        "model": MODEL_INFO["model_name"],
    }
