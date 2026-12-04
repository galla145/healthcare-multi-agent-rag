"""Clinical RAG agent — thin agent wrapper over the HIPAA-aligned RAG pipeline."""

from __future__ import annotations

from healthcare_agents.models import ClinicalAnswer, ClinicalQuery
from healthcare_agents.rag.pipeline import ClinicalRAGPipeline


class ClinicalRAGAgent:
    name = "clinical_rag_agent"

    def __init__(self, pipeline: ClinicalRAGPipeline | None = None) -> None:
        self.pipeline = pipeline or ClinicalRAGPipeline()

    def run(self, query: ClinicalQuery, session_id: str | None = None) -> ClinicalAnswer:
        return self.pipeline.answer(query.question, patient_id=query.patient_id, top_k=query.top_k,
                                    session_id=session_id)
