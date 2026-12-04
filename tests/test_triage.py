"""Tests for the Triage safety layer and vitals escalation."""

from __future__ import annotations

from healthcare_agents.agents.triage import TriageAgent
from healthcare_agents.models import Acuity, TriageRequest


def test_chest_pain_red_flag_is_emergent():
    res = TriageAgent().run(TriageRequest(
        symptoms="I have crushing chest pain radiating to my left arm and I am sweating", age=58))
    assert res.acuity == Acuity.EMERGENT
    assert "possible acute coronary syndrome" in res.red_flags
    assert res.suggested_specialty == "Cardiology"


def test_vitals_override_mild_text():
    res = TriageAgent().run(TriageRequest(
        symptoms="I feel a little tired today", age=65, vitals={"spo2": 87}))
    assert res.acuity == Acuity.EMERGENT
    assert any("SpO2" in f for f in res.red_flags)


def test_mild_cold_is_self_care():
    res = TriageAgent().run(TriageRequest(symptoms="Mild runny nose and sneezing for 2 days", age=30))
    assert res.acuity == Acuity.SELF_CARE
    assert not res.red_flags


def test_high_risk_age_escalates_routine_to_urgent():
    res = TriageAgent().run(TriageRequest(symptoms="I have had a cough for 3 days", age=84))
    assert res.acuity == Acuity.URGENT
    assert "high-risk age group" in res.red_flags
