"""SageMaker inference handler for the claims anomaly model (SKLearn framework container).

Self-contained on purpose: the container only needs numpy/scikit-learn/joblib.
Request  (application/json): {"instances": [[f1, f2, ...], ...]}
Response (application/json): {"scores": [0.12, 0.91, ...], "model_version": "..."}
Scores are calibrated to [0, 1]; higher = more anomalous.
"""

from __future__ import annotations

import json
import os

import joblib
import numpy as np


def model_fn(model_dir: str):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body, content_type: str = "application/json"):
    if content_type != "application/json":
        raise ValueError(f"Unsupported content type: {content_type}")
    payload = json.loads(request_body)
    return np.asarray(payload["instances"], dtype=np.float64)


def score(bundle: dict, x: np.ndarray) -> np.ndarray:
    raw = -bundle["pipeline"].decision_function(x)  # higher = more anomalous
    lo, hi = bundle["calibration"]["p01"], bundle["calibration"]["p99"]
    return np.clip((raw - lo) / (hi - lo + 1e-9), 0.0, 1.0)


def predict_fn(x: np.ndarray, bundle: dict) -> dict:
    return {"scores": score(bundle, x).round(4).tolist(), "model_version": bundle.get("version", "unknown")}


def output_fn(prediction: dict, accept: str = "application/json"):
    return json.dumps(prediction), "application/json"
