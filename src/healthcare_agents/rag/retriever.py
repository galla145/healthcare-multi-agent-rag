"""Retrievers: Amazon Bedrock Knowledge Bases (AWS) and an in-memory vector index (local)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np

from healthcare_agents.config import get_settings
from healthcare_agents.rag.embeddings import Embedder, get_embedder
from healthcare_agents.rag.ingest import Chunk, load_corpus


@dataclass
class RetrievedChunk:
    chunk_id: str
    title: str
    text: str
    score: float
    metadata: dict[str, str]


class Retriever(Protocol):
    def retrieve(self, query: str, *, top_k: int = 5, patient_id: str | None = None) -> list[RetrievedChunk]: ...


class LocalVectorIndex:
    """Brute-force cosine index — fine for thousands of chunks, zero infrastructure."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = embedder.embed([f"{c.title}\n{c.text}" for c in chunks]) if chunks else np.zeros((0, 1))

    def retrieve(self, query: str, *, top_k: int = 5, patient_id: str | None = None) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        q = self.embedder.embed([query])[0]
        scores = self.matrix @ q
        # Access control: EHR chunks are only visible when the caller is scoped to that patient.
        mask = np.array([
            c.metadata.get("doc_type") != "ehr_summary" or c.metadata.get("patient_id") == patient_id
            for c in self.chunks
        ])
        scores = np.where(mask, scores, -1.0)
        # Boost the scoped patient's own record so it is not crowded out by guidelines.
        if patient_id:
            boost = np.array([0.15 if c.metadata.get("patient_id") == patient_id else 0.0 for c in self.chunks])
            scores = scores + boost
        order = np.argsort(-scores)[:top_k]
        return [
            RetrievedChunk(self.chunks[i].chunk_id, self.chunks[i].title, self.chunks[i].text,
                           float(min(scores[i], 1.0)), self.chunks[i].metadata)
            for i in order if scores[i] > 0
        ]


class BedrockKnowledgeBaseRetriever:
    """Hybrid (semantic + keyword) retrieval over one or more Bedrock Knowledge Bases.

    The clinical-guidelines KB is queried for every request; the EHR-summary KB
    is only queried when the request is scoped to a patient, and always with a
    ``patient_id`` metadata filter so one patient's record can never leak into
    another patient's answer.
    """

    def __init__(self, clinical_kb_id: str, ehr_kb_id: str | None, region: str) -> None:
        import boto3

        self.clinical_kb_id = clinical_kb_id
        self.ehr_kb_id = ehr_kb_id
        self._client = boto3.client("bedrock-agent-runtime", region_name=region)

    def _query(self, kb_id: str, query: str, top_k: int, flt: dict | None) -> list[RetrievedChunk]:
        cfg: dict = {"numberOfResults": top_k, "overrideSearchType": "HYBRID"}
        if flt:
            cfg["filter"] = flt
        resp = self._client.retrieve(
            knowledgeBaseId=kb_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={"vectorSearchConfiguration": cfg},
        )
        out = []
        for r in resp.get("retrievalResults", []):
            meta = {k: str(v) for k, v in (r.get("metadata") or {}).items()}
            uri = r.get("location", {}).get("s3Location", {}).get("uri", "")
            out.append(RetrievedChunk(
                chunk_id=meta.get("x-amz-bedrock-kb-chunk-id", uri),
                title=meta.get("title", uri.rsplit("/", 1)[-1]),
                text=r["content"]["text"],
                score=float(r.get("score", 0.0)),
                metadata=meta,
            ))
        return out

    def retrieve(self, query: str, *, top_k: int = 5, patient_id: str | None = None) -> list[RetrievedChunk]:
        results = self._query(self.clinical_kb_id, query, top_k, None)
        if patient_id and self.ehr_kb_id:
            results += self._query(self.ehr_kb_id, query, top_k,
                                   {"equals": {"key": "patient_id", "value": patient_id}})
        return sorted(results, key=lambda r: -r.score)[:top_k]


@lru_cache
def get_retriever() -> Retriever:
    s = get_settings()
    if s.is_aws and s.clinical_kb_id:
        return BedrockKnowledgeBaseRetriever(s.clinical_kb_id, s.ehr_kb_id, s.aws_region)
    return LocalVectorIndex(load_corpus(), get_embedder())
