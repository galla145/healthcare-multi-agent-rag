"""Triage agent: deterministic red-flag safety layer + LLM refinement.

Safety principle: the rule engine sets an acuity *floor*. The LLM may escalate
acuity or add context but can never downgrade a rule-detected emergency.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from healthcare_agents.config import get_settings
from healthcare_agents.llm import LLMClient, get_llm
from healthcare_agents.models import Acuity, TriageRequest, TriageResult
from healthcare_agents.security.audit import audit
from healthcare_agents.security.phi import redact_phi

_ORDER = [Acuity.SELF_CARE, Acuity.ROUTINE, Acuity.URGENT, Acuity.EMERGENT]


def max_acuity(a: Acuity, b: Acuity) -> Acuity:
    return a if _ORDER.index(a) >= _ORDER.index(b) else b


@dataclass(frozen=True)
class RedFlagRule:
    name: str
    acuity: Acuity
    all_of: tuple[str, ...] = ()
    any_of: tuple[str, ...] = ()
    specialty: str | None = None

    def matches(self, text: str) -> bool:
        has_all = all(re.search(p, text) for p in self.all_of)
        has_any = not self.any_of or any(re.search(p, text) for p in self.any_of)
        return has_all and has_any


RULES: list[RedFlagRule] = [
    RedFlagRule("possible acute coronary syndrome", Acuity.EMERGENT, ("chest (pain|pressure|tightness)",),
                ("short(ness)? of breath", "sweat", "diaphore", "arm", "jaw", "nausea", "radiat"), "Cardiology"),
    RedFlagRule("possible stroke (BE-FAST)", Acuity.EMERGENT, (),
                ("face (droop|drooping)", "slurred speech", "one side", "sudden (weakness|numbness)",
                 "arm weakness", "sudden (vision|confusion)"), "Neurology"),
    RedFlagRule("anaphylaxis", Acuity.EMERGENT, (),
                (r"throat\s+(?:is\s+)?(swelling|closing)", "tongue swelling", "anaphyla", "hives.*(breath|wheez)"), "Emergency Medicine"),
    RedFlagRule("suicidal ideation", Acuity.EMERGENT, (),
                ("suicid", "kill myself", "end(ing)? my life", "self[- ]harm"), "Psychiatry"),
    RedFlagRule("severe respiratory distress", Acuity.EMERGENT, (),
                ("can'?t breathe", "cannot breathe", "gasping", "blue lips", "cyanosis"), "Emergency Medicine"),
    RedFlagRule("possible sepsis", Acuity.URGENT, ("fever",),
                ("confus", "rapid heart", "chills", "low blood pressure", "shaking"), "Emergency Medicine"),
    RedFlagRule("thunderclap headache", Acuity.EMERGENT, (),
                ("worst headache", "thunderclap", "sudden severe headache"), "Neurology"),
    RedFlagRule("significant bleeding", Acuity.EMERGENT, (),
                ("vomiting blood", "coughing (up )?blood", "black (tarry )?stool", "won'?t stop bleeding"),
                "Emergency Medicine"),
    RedFlagRule("possible appendicitis", Acuity.URGENT, (),
                ("right lower (quadrant|abdominal|abdomen)", "rlq pain"), "General Surgery"),
    RedFlagRule("persistent high fever", Acuity.URGENT, (),
                (r"fever .*(3|4|5|several) days", r"(103|104|105)\s*(f|°)"), "Primary Care"),
    RedFlagRule("possible fracture", Acuity.URGENT, (),
                ("deformed", "can'?t bear weight", "bone (sticking|visible)"), "Orthopedics"),
]

ROUTINE_HINTS = ("rash", "cough", "sore throat", "back pain", "fatigue", "headache", "ear", "joint", "urinat")
SELF_CARE_HINTS = ("mild", "runny nose", "sneez", "minor", "small cut", "bruise")

VITAL_RULES = [
    ("spo2", lambda v: v < 90, Acuity.EMERGENT, "SpO2 < 90%"),
    ("spo2", lambda v: v < 94, Acuity.URGENT, "SpO2 < 94%"),
    ("hr", lambda v: v > 130 or v < 40, Acuity.EMERGENT, "heart rate critically abnormal"),
    ("hr", lambda v: v > 110, Acuity.URGENT, "tachycardia > 110 bpm"),
    ("sbp", lambda v: v < 90, Acuity.EMERGENT, "systolic BP < 90 mmHg"),
    ("sbp", lambda v: v > 180, Acuity.URGENT, "systolic BP > 180 mmHg"),
    ("temp_c", lambda v: v >= 40, Acuity.URGENT, "temperature >= 40 C"),
    ("rr", lambda v: v > 28, Acuity.EMERGENT, "respiratory rate > 28"),
]

ACTIONS = {
    Acuity.EMERGENT: "Call 911 or go to the nearest emergency department now.",
    Acuity.URGENT: "Seek same-day evaluation (urgent care or same-day clinic visit).",
    Acuity.ROUTINE: "Schedule a primary-care appointment within the next few days.",
    Acuity.SELF_CARE: "Home care is reasonable; seek care if symptoms worsen or persist.",
}

LLM_SYSTEM = """You are a nurse-triage assistant. Given symptoms and a preliminary rule-based assessment,
return ONLY JSON: {"acuity": "emergent|urgent|routine|self_care", "rationale": "...", "suggested_specialty": "..."}.
You may escalate acuity but must never lower it below the preliminary assessment."""


class TriageAgent:
    name = "triage_agent"

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.settings = get_settings()
        self.llm = llm or get_llm("fast")

    def rule_assess(self, req: TriageRequest) -> tuple[Acuity, list[str], str | None]:
        text = req.symptoms.lower()
        acuity, flags, specialty = Acuity.SELF_CARE, [], None
        for rule in RULES:
            if rule.matches(text):
                flags.append(rule.name)
                if _ORDER.index(rule.acuity) > _ORDER.index(acuity):
                    specialty = rule.specialty
                acuity = max_acuity(acuity, rule.acuity)
        seen_vitals: set[str] = set()
        for key, pred, level, label in VITAL_RULES:  # most severe rule per vital listed first
            if key in req.vitals and key not in seen_vitals and pred(req.vitals[key]):
                seen_vitals.add(key)
                flags.append(label)
                acuity = max_acuity(acuity, level)
        if acuity == Acuity.SELF_CARE and any(h in text for h in ROUTINE_HINTS) and \
                not any(h in text for h in SELF_CARE_HINTS):
            acuity = Acuity.ROUTINE
        if req.age is not None and (req.age < 1 or req.age >= 80) and acuity == Acuity.ROUTINE:
            acuity = Acuity.URGENT
            flags.append("high-risk age group")
        return acuity, flags, specialty

    def run(self, req: TriageRequest, session_id: str | None = None) -> TriageResult:
        t0 = time.perf_counter()
        acuity, flags, specialty = self.rule_assess(req)
        rationale = (f"Red flags detected: {', '.join(flags)}." if flags
                     else "No red-flag symptoms or abnormal vitals detected by the rule engine.")
        confidence = 0.9 if flags else 0.7

        if self.settings.is_aws:
            safe = redact_phi(req.symptoms).text
            prompt = json.dumps({"symptoms": safe, "age": req.age, "vitals": req.vitals,
                                 "preliminary": {"acuity": acuity.value, "red_flags": flags}})
            try:
                raw = self.llm.generate(LLM_SYSTEM, prompt, max_tokens=300).text
                data = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
                acuity = max_acuity(acuity, Acuity(data["acuity"]))  # floor enforced
                rationale = data.get("rationale", rationale)
                specialty = data.get("suggested_specialty") or specialty
                confidence = max(confidence, 0.8)
            except Exception:  # noqa: BLE001 - fall back to deterministic result
                pass

        result = TriageResult(acuity=acuity, red_flags=flags, recommended_action=ACTIONS[acuity],
                              suggested_specialty=specialty, rationale=rationale, confidence=confidence)
        audit("triage.assess", session_id=session_id, input_obj=req.model_dump(), output_obj=result.model_dump(),
              acuity=acuity.value, latency_ms=round((time.perf_counter() - t0) * 1000, 2))
        return result
