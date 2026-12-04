"""Tests for PHI redaction and HIPAA audit logging."""

from __future__ import annotations

import json

from healthcare_agents.config import get_settings
from healthcare_agents.security.audit import audit
from healthcare_agents.security.phi import contains_phi, redact_phi


def test_redacts_common_phi_entities():
    text = (
        "Patient John Doe (SSN 123-45-6789, MRN: AB12345) called from 555-234-5678 "
        "or john.doe@example.com, DOB: 04/12/1980, living at 120 Oak Street, 60601-1234."
    )
    res = redact_phi(text)
    assert res.redacted
    for secret in ("John Doe", "123-45-6789", "AB12345", "555-234-5678", "john.doe@example.com", "04/12/1980"):
        assert secret not in res.text
    assert {"NAME", "SSN", "MRN", "PHONE", "EMAIL", "DATE", "ADDRESS", "ZIP"} <= set(res.entity_types)


def test_clinical_text_without_phi_is_untouched():
    text = "What is the first-line pharmacologic treatment for type 2 diabetes?"
    assert not contains_phi(text)
    assert redact_phi(text).text == text


def test_audit_writes_hashed_record_without_raw_phi(tmp_path, monkeypatch):
    log_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("HC_AUDIT_LOG_PATH", str(log_path))
    get_settings.cache_clear()
    try:
        rec = audit("clinical_rag.answer", session_id="s1", input_obj="secret clinical text", output_obj="answer")
        assert rec["input_sha256"] and "secret clinical text" not in log_path.read_text(encoding="utf-8")
        line = json.loads(log_path.read_text(encoding="utf-8").strip())
        assert line["event"] == "clinical_rag.answer"
        assert line["session_id"] == "s1"
    finally:
        get_settings.cache_clear()
