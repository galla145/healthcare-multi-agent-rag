"""Deterministic billing & coding edits (explainable layer next to the ML score)."""

from __future__ import annotations

from collections import Counter

from healthcare_agents.anomaly.features import dx_complexity
from healthcare_agents.anomaly.reference import (
    BYPASS_MODIFIERS,
    CPT_REFERENCE,
    EM_LEVEL,
    UNBUNDLING_PAIRS,
)
from healthcare_agents.models import Claim, Finding


def run_rules(claim: Claim) -> list[Finding]:
    findings: list[Finding] = []
    cpts = [ln.cpt_code for ln in claim.lines]

    for i, ln in enumerate(claim.lines):
        ref = CPT_REFERENCE.get(ln.cpt_code)
        if ref is None:
            findings.append(Finding(rule="UNKNOWN_CODE", severity="warning", line_index=i,
                                    message=f"CPT/HCPCS {ln.cpt_code} not in reference set; manual review."))
            continue
        desc, fee, max_units, sex, min_age, max_age = ref
        if sex and claim.patient_sex not in (sex, "U"):
            findings.append(Finding(rule="SEX_MISMATCH", severity="error", line_index=i,
                                    message=f"{ln.cpt_code} ({desc}) is sex-specific ({sex}); patient is {claim.patient_sex}."))
        if not (min_age <= claim.patient_age <= max_age):
            findings.append(Finding(rule="AGE_MISMATCH", severity="error", line_index=i,
                                    message=f"{ln.cpt_code} expected for ages {min_age}-{max_age}; patient is {claim.patient_age}."))
        if ln.units > max_units:
            findings.append(Finding(rule="MUE_EXCEEDED", severity="error", line_index=i,
                                    message=f"{ln.units} units of {ln.cpt_code} exceeds the medically-unlikely limit of {max_units}."))
        per_unit = ln.charge_amount / max(ln.units, 1)
        if fee and per_unit > 4 * fee:
            findings.append(Finding(rule="CHARGE_OUTLIER", severity="warning", line_index=i,
                                    message=f"Charge ${per_unit:,.2f}/unit is >4x the reference amount (${fee:,.2f})."))

    for a, b in UNBUNDLING_PAIRS:
        if a in cpts and b in cpts:
            idx = cpts.index(b)
            if not BYPASS_MODIFIERS & set(claim.lines[idx].modifiers):
                findings.append(Finding(rule="UNBUNDLING", severity="error", line_index=idx,
                                        message=f"{b} is a component of {a} and should not be billed separately."))

    dup = [c for c, n in Counter((ln.cpt_code, tuple(ln.modifiers)) for ln in claim.lines).items() if n > 1]
    for code, _mods in dup:
        findings.append(Finding(rule="DUPLICATE_LINE", severity="error",
                                message=f"{code} billed more than once on the same date of service."))

    em_levels = [EM_LEVEL[c] for c in cpts if c in EM_LEVEL]
    if em_levels:
        all_dx = [d for ln in claim.lines for d in ln.icd10_codes]
        cx = dx_complexity(all_dx)
        if max(em_levels) - cx >= 3:
            findings.append(Finding(rule="POSSIBLE_UPCODING", severity="warning",
                                    message=f"E/M level {max(em_levels)} is high relative to documented "
                                            f"diagnosis complexity ({cx}/5)."))
    return findings
