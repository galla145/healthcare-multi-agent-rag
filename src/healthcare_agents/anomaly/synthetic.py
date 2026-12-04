"""Synthetic claims generator with labelled, injected anomalies.

No real patient or provider data is used anywhere in this repository.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from healthcare_agents.anomaly.reference import CPT_REFERENCE
from healthcare_agents.models import Claim, ClaimLine

COMMON_DX = ["J06.9", "I10", "E11.9", "M54.5", "R05.9", "J20.9", "K21.9", "E78.5", "F41.1", "N39.0", "Z00.00"]
HIGH_DX = ["I50.9", "I21.4", "J96.01", "N17.9", "A41.9", "E11.65"]

VISIT_TEMPLATES = [
    (["99213"], 0.35),
    (["99214", "36415", "80053"], 0.2),
    (["99212"], 0.15),
    (["99213", "85025", "36415"], 0.12),
    (["99214", "93000"], 0.08),
    (["97110"], 0.06),
    (["99283", "71046"], 0.04),
]
ANOMALY_TYPES = ["upcoding", "unbundling", "excess_units", "charge_inflation", "duplicate", "sex_mismatch"]


def _line(cpt: str, dx: list[str], rng: random.Random, units: int = 1) -> ClaimLine:
    fee = CPT_REFERENCE[cpt][1]
    return ClaimLine(cpt_code=cpt, icd10_codes=dx, units=units,
                     charge_amount=round(fee * units * rng.uniform(1.1, 2.2), 2))


def make_claim(idx: int, rng: random.Random, anomaly: str | None = None) -> Claim:
    templates, weights = zip(*VISIT_TEMPLATES, strict=False)
    cpts = list(rng.choices(templates, weights=weights)[0])
    n_dx = rng.randint(1, 3)
    dx = rng.sample(COMMON_DX, n_dx)
    if "99214" in cpts or "99283" in cpts:
        dx = dx + (rng.sample(HIGH_DX, 1) if rng.random() < 0.5 else rng.sample(COMMON_DX, 1))
    sex = rng.choice("MF")
    lines = [_line(c, dx, rng, units=rng.randint(1, 3) if c == "97110" else 1) for c in cpts]

    if anomaly == "upcoding":
        lines[0] = _line("99215", [rng.choice(COMMON_DX)], rng)
    elif anomaly == "unbundling":
        lines += [_line("80053", dx, rng), _line("80048", dx, rng)]
    elif anomaly == "excess_units":
        lines.append(_line("97110", dx, rng, units=rng.randint(8, 16)))
    elif anomaly == "charge_inflation":
        lines[0] = lines[0].model_copy(update={"charge_amount": round(lines[0].charge_amount * rng.uniform(6, 12), 2)})
    elif anomaly == "duplicate":
        lines.append(lines[0].model_copy())
    elif anomaly == "sex_mismatch":
        lines.append(_line("G0101" if sex == "M" else "G0103", dx, rng))

    return Claim(
        claim_id=f"CLM-{idx:06d}",
        patient_id=f"SYN-{rng.randint(1, 99999):05d}",
        provider_npi=f"{rng.randint(10**9, 10**10 - 1)}",
        date_of_service=date(2026, 1, 1) + timedelta(days=rng.randint(0, 300)),
        place_of_service=rng.choice(["11", "11", "11", "22", "02"]) if "99283" not in cpts else "23",
        patient_age=rng.randint(45, 85) if anomaly != "sex_mismatch" else rng.randint(45, 70),
        patient_sex=sex,
        lines=lines,
    )


def generate(n: int = 4000, anomaly_rate: float = 0.06, seed: int = 7) -> tuple[list[Claim], list[int], list[str]]:
    rng = random.Random(seed)
    claims, labels, kinds = [], [], []
    for i in range(n):
        kind = rng.choice(ANOMALY_TYPES) if rng.random() < anomaly_rate else None
        claims.append(make_claim(i, rng, kind))
        labels.append(int(kind is not None))
        kinds.append(kind or "normal")
    return claims, labels, kinds
