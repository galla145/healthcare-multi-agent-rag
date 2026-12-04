"""Anomaly scoring clients: Amazon SageMaker real-time endpoint or local model artifact."""

from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np

from healthcare_agents.anomaly import inference
from healthcare_agents.config import get_settings


class AnomalyScorer(Protocol):
    endpoint: str

    def score(self, features: np.ndarray) -> list[float]: ...


class SageMakerAnomalyScorer:
    def __init__(self, endpoint_name: str, region: str) -> None:
        import boto3
        from botocore.config import Config

        self.endpoint = f"sagemaker:{endpoint_name}"
        self._name = endpoint_name
        self._client = boto3.client("sagemaker-runtime", region_name=region,
                                    config=Config(retries={"max_attempts": 3, "mode": "standard"},
                                                  connect_timeout=2, read_timeout=5))

    def score(self, features: np.ndarray) -> list[float]:
        body = json.dumps({"instances": np.atleast_2d(features).tolist()})
        resp = self._client.invoke_endpoint(EndpointName=self._name, ContentType="application/json",
                                            Accept="application/json", Body=body)
        return json.loads(resp["Body"].read())["scores"]


class LocalAnomalyScorer:
    """Loads ``artifacts/anomaly/model.joblib``; trains a model on first use if it is missing."""

    _lock = threading.Lock()

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path or get_settings().artifacts_dir / "anomaly" / "model.joblib"
        self.endpoint = f"local:{self.model_path.name}"
        self._bundle: dict | None = None

    def _load(self) -> dict:
        with self._lock:
            if self._bundle is None:
                if not self.model_path.exists():
                    from healthcare_agents.anomaly.train import package, train

                    bundle, _ = train(n=3000)
                    package(bundle, self.model_path.parent)
                self._bundle = joblib.load(self.model_path)
        return self._bundle

    def score(self, features: np.ndarray) -> list[float]:
        return inference.score(self._load(), np.atleast_2d(features)).round(4).tolist()


@lru_cache
def get_scorer() -> AnomalyScorer:
    s = get_settings()
    if s.is_aws:
        return SageMakerAnomalyScorer(s.anomaly_endpoint_name, s.aws_region)
    return LocalAnomalyScorer()
