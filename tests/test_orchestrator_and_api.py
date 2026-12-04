"""Tests for multi-agent orchestration, FastAPI service and AgentCore entrypoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from healthcare_agents.agentcore_app import invoke as agentcore_invoke
from healthcare_agents.agents.orchestrator import LocalSupervisor, ResilientSupervisor
from healthcare_agents.api.main import app
from healthcare_agents.config import get_settings
from healthcare_agents.models import AssistRequest


def test_api_endpoints_end_to_end():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        ui = client.get("/")
        assert ui.status_code == 200
        assert "Healthcare Multi-Agent Assistant" in ui.text

        res = client.post("/v1/assist", json={
            "message": "I have crushing chest pain radiating to my left arm and I'm sweating.",
            "age": 58,
        })
        assert res.status_code == 200
        body = res.json()
        assert "triage" in body["intents"]
        assert body["triage"]["acuity"] == "emergent"
        assert body["trace"]

        claim_res = client.post("/v1/claims/validate", json={
            "claim_id": "CLM-API-1",
            "patient_id": "SYN-2004",
            "provider_npi": "1234567890",
            "date_of_service": "2026-04-04",
            "place_of_service": "11",
            "patient_age": 58,
            "patient_sex": "F",
            "lines": [
                {"cpt_code": "99213", "icd10_codes": ["E11.9"], "units": 1, "charge_amount": 150.0},
                {"cpt_code": "80053", "icd10_codes": ["E11.9"], "units": 1, "charge_amount": 20.0},
                {"cpt_code": "80048", "icd10_codes": ["E11.9"], "units": 1, "charge_amount": 16.0},
            ],
        })
        assert claim_res.status_code == 200
        assert claim_res.json()["status"] in {"review", "deny"}


def test_api_key_enforcement(monkeypatch):
    monkeypatch.setenv("HC_API_KEY", "secret-token")
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            assert client.post("/v1/triage", json={"symptoms": "cough"}).status_code == 401
            ok = client.post("/v1/triage", json={"symptoms": "cough"}, headers={"X-API-Key": "secret-token"})
            assert ok.status_code == 200
    finally:
        get_settings.cache_clear()


def test_resilient_supervisor_falls_back_on_error():
    class BrokenPrimary:
        name = "broken-strands"

        def run(self, req):
            raise RuntimeError("bedrock unavailable")

    sup = ResilientSupervisor(BrokenPrimary(), LocalSupervisor())
    resp = sup.run(AssistRequest(message="What is the first-line pharmacologic treatment for type 2 diabetes?"))
    assert "fallback" in resp.orchestrator
    assert resp.clinical is not None


def test_agentcore_entrypoint_contract(monkeypatch):
    monkeypatch.setenv("HC_MODE", "local")
    monkeypatch.setenv("HC_ORCHESTRATOR", "local")
    get_settings.cache_clear()
    try:
        out = agentcore_invoke({"prompt": "What is the first-line vasopressor for septic shock?"}, None)
        assert "norepinephrine" in out["reply"].lower()
    finally:
        get_settings.cache_clear()
