"""Embeddings: Amazon Titan Text Embeddings V2 on Bedrock, or a local hashing embedder."""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from typing import Protocol

import numpy as np

from healthcare_agents.config import get_settings
from healthcare_agents.llm import tokenize


class Embedder(Protocol):
    model_id: str
    dimensions: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class TitanEmbedder:
    """`amazon.titan-embed-text-v2:0` — normalised vectors, configurable 256/512/1024 dims."""

    def __init__(self, model_id: str, region: str, dimensions: int = 1024) -> None:
        import boto3

        self.model_id = model_id
        self.dimensions = dimensions
        self._client = boto3.client("bedrock-runtime", region_name=region)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            body = json.dumps({"inputText": text[:40000], "dimensions": self.dimensions, "normalize": True})
            resp = self._client.invoke_model(modelId=self.model_id, body=body,
                                             accept="application/json", contentType="application/json")
            vectors.append(json.loads(resp["body"].read())["embedding"])
        return np.asarray(vectors, dtype=np.float32)


class HashingEmbedder:
    """Deterministic feature-hashing embedder (unigrams + bigrams, sublinear TF, L2 norm).

    Lexical rather than semantic, but stable, dependency-free and good enough to
    exercise the full retrieval pipeline offline.
    """

    model_id = "local-hashing-embedder"

    def __init__(self, dimensions: int = 1024) -> None:
        self.dimensions = dimensions

    def _bucket(self, token: str) -> int:
        return int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimensions

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = tokenize(text)
            # light stemming keeps "fever"/"fevers", "treat"/"treatment" close
            toks = [t[:6] for t in toks]
            grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
            counts: dict[int, float] = {}
            for g in grams:
                b = self._bucket(g)
                counts[b] = counts.get(b, 0.0) + (1.0 if "_" not in g else 0.5)
            for b, c in counts.items():
                out[i, b] = 1.0 + math.log(c)
            norm = np.linalg.norm(out[i])
            if norm:
                out[i] /= norm
        return out


@lru_cache
def get_embedder() -> Embedder:
    s = get_settings()
    if s.is_aws:
        return TitanEmbedder(s.embedding_model_id, s.aws_region, s.embedding_dimensions)
    return HashingEmbedder(s.embedding_dimensions)
