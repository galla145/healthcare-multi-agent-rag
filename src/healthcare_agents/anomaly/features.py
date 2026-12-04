"""Claim → numeric feature vector for the anomaly model.

The SageMaker endpoint receives *only* these de-identified numeric features —
never patient identifiers — which keeps the model endpoint out of PHI scope.
"""

from __future__ import annotations

import numpy as np

from healthcare_agents.anomaly.reference import (
    CPT_REFERENCE,
    EM_LEVEL,
    HIGH_COMPLEXITY_DX_PREFIXES,
    PLACE_OF_SERVICE,
    UNBUNDLING_PAIRS,
)
from healthcare_agents.models import Claim

FEATURE_NAMES = [
    "n_lines",
    "log_total_charge",
    "max_charge_ratio",
    "mean_charge_ratio",
    "max_units_ratio",
    "em_level",
    "dx_complexity",
    "em_minus_complexity",
    "n_dx",
    "duplicate_lines",
    "unbundled_pairs",
    "bypass_modifiers",
    "unknown_codes",
    "patient_age",
    "place_of_service",
]


def dx_complexity(icd_codes: list[str]) -> int:
    """Coarse 1–5 medical-decision-making proxy from diagnosis codes."""
    high = sum(any(c.startswith(p) for p in HIGH_COMPLEXITY_DX_PREFIXES) for c in icd_codes)
    return int(min(5, 1 + len(set(icd_codes)) // 2 + 2 * high))


def featurize(claim: Claim) -> np.ndarray:
    charge_ratios, unit_ratios, ems, unknown = [], [], [], 0
    all_dx: list[str] = []
    seen, dupes, bypass = set(), 0, 0
    cpts = {ln.cpt_code for ln in claim.lines}
    for ln in claim.lines:
        ref = CPT_REFERENCE.get(ln.cpt_code)
        if ref is None:
            unknown += 1
            charge_ratios.append(1.0)
            unit_ratios.append(1.0)
        else:
            per_unit = ln.charge_amount / max(ln.units, 1)
            charge_ratios.append(per_unit / ref[1] if ref[1] else 1.0)
            unit_ratios.append(ln.units / ref[2])
        if ln.cpt_code in EM_LEVEL:
            ems.append(EM_LEVEL[ln.cpt_code])
        key = (ln.cpt_code, tuple(sorted(ln.modifiers)))
        dupes += key in seen
        seen.add(key)
        bypass += sum(m in {"59", "XS", "XU", "XE", "XP", "25"} for m in ln.modifiers)
        all_dx.extend(ln.icd10_codes)
    unbundled = sum(a in cpts and b in cpts for a, b in UNBUNDLING_PAIRS)
    em = max(ems) if ems else 0
    cx = dx_complexity(all_dx)
    total = sum(ln.charge_amount for ln in claim.lines)
    return np.array([
        len(claim.lines),
        float(np.log1p(total)),
        max(charge_ratios),
        float(np.mean(charge_ratios)),
        max(unit_ratios),
        em,
        cx,
        (em - cx) if em else 0,
        len(set(all_dx)),
        dupes,
        unbundled,
        bypass,
        unknown,
        claim.patient_age,
        PLACE_OF_SERVICE.get(claim.place_of_service, 5),
    ], dtype=np.float64)
