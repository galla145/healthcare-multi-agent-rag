"""Tests for the HIPAA-aligned Clinical RAG pipeline."""

from __future__ import annotations

from healthcare_agents.rag.ingest import export_for_bedrock_kb, load_corpus
from healthcare_agents.rag.pipeline import ClinicalRAGPipeline, validate_citations


def test_corpus_loads_guidelines_and_ehr():
    chunks = load_corpus()
    types = {c.metadata["doc_type"] for c in chunks}
    assert types == {"guideline", "ehr_summary"}
    assert len(chunks) >= 15


def test_bedrock_kb_export_writes_metadata_sidecars(tmp_path):
    chunks = load_corpus()[:3]
    n = export_for_bedrock_kb(chunks, tmp_path)
    assert n == 3
    assert len(list(tmp_path.glob("*.txt"))) == 3
    assert len(list(tmp_path.glob("*.txt.metadata.json"))) == 3


def test_rag_answers_guideline_with_citations():
    rag = ClinicalRAGPipeline()
    ans = rag.answer("What is the first-line pharmacologic treatment for type 2 diabetes?")
    assert ans.grounded
    assert "metformin" in ans.answer.lower()
    assert ans.citations
    assert any("type2_diabetes" in c.source_id for c in ans.citations)


def test_rag_scopes_ehr_by_patient_id_and_blocks_cross_patient_leak():
    rag = ClinicalRAGPipeline()
    scoped = rag.answer("What were this patient's discharge medications?", patient_id="SYN-1001")
    assert scoped.grounded
    assert "empagliflozin" in scoped.answer.lower()

    cross = rag.answer("What anticoagulant is patient SYN-1003 taking?", patient_id="SYN-1001")
    assert "apixaban" not in cross.answer.lower()
    assert not cross.grounded


def test_rag_abstains_on_out_of_scope_question():
    rag = ClinicalRAGPipeline()
    ans = rag.answer("What is the pembrolizumab dosing schedule for metastatic melanoma?")
    assert not ans.grounded
    assert "could not find" in ans.answer.lower()


def test_validate_citations_strips_unknown_markers():
    cleaned, invalid = validate_citations("Metformin is first-line [1] and safe [9].", n_sources=2)
    assert invalid == 1
    assert "[1]" in cleaned and "[9]" not in cleaned
