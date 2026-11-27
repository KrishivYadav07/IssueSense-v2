import re
import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

bundle = joblib.load("issuesense_v2.pkl")
pipe, THRESHOLD = bundle["model"], bundle["threshold"]
tfidf = pipe.steps[0][1]
cal = pipe.steps[-1][1]
CLASSES = list(pipe.classes_)


def _base_coef(c):
    # newer scikit-learn uses .estimator, older uses .base_estimator
    est = getattr(c, "estimator", None) or getattr(c, "base_estimator")
    return est.coef_


# average the linear weights of the calibrated SVMs, used for the explanations
COEF = np.mean([_base_coef(c) for c in cal.calibrated_classifiers_], axis=0)
FEATURES = np.array(tfidf.get_feature_names_out())

TEMPLATE = (
    r"#+\s*(Describe the bug|Steps/Code to Reproduce|Expected Results|Actual Results|"
    r"Versions|Describe the workflow you want to enable|Describe your proposed solution|"
    r"Describe alternatives you've considered|Additional context|"
    r"Issue with current documentation|Idea or request for content)[^\n]*"
)


def clean_text(text):
    text = re.sub(r"```.*?```", " CODEBLOCK ", str(text), flags=re.S)
    text = re.sub(TEMPLATE, " ", text, flags=re.I)
    text = re.sub(r"https?://\S+", " URL ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_tags(t):
    t = re.sub(r"^\s*(\[[^\]]*\]\s*)+", "", t)
    return re.sub(r"^\s*(DOC|BUG|ENH|FEA|FEAT|MNT|API|CI|DOCS)\b[:\s\-]*", "", t, flags=re.I)


class Issue(BaseModel):
    title: str
    body: str = ""


app = FastAPI(title="IssueSense")


@app.get("/")
def home():
    return {"status": "IssueSense API is running"}


@app.post("/predict")
def predict(issue: Issue):
    text = strip_tags(issue.title) + " . " + clean_text(issue.body)[:3000]
    proba = pipe.predict_proba([text])[0]
    i = int(proba.argmax())
    x = tfidf.transform([text]).toarray()[0]
    contrib = x * COEF[i]
    top = [FEATURES[j] for j in np.argsort(contrib)[::-1][:5] if contrib[j] > 0]
    return {
        "label": CLASSES[i],
        "confidence": round(float(proba[i]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, proba)},
        "needs_review": bool(proba[i] < THRESHOLD),
        "top_words": top,
    }
