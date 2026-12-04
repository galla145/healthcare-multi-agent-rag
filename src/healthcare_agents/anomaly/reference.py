"""Reference data for claims edits (illustrative subset, not a production fee schedule).

Descriptions are short paraphrases written for this project. Fees are synthetic
"reference allowed amounts" used only to compute charge-ratio features.
"""

from __future__ import annotations

# cpt -> (short description, reference fee USD, max units per day, sex restriction, min_age, max_age)
CPT_REFERENCE: dict[str, tuple[str, float, int, str | None, int, int]] = {
    "99211": ("Office visit, est. patient, minimal", 25.0, 1, None, 0, 120),
    "99212": ("Office visit, est. patient, straightforward", 57.0, 1, None, 0, 120),
    "99213": ("Office visit, est. patient, low complexity", 92.0, 1, None, 0, 120),
    "99214": ("Office visit, est. patient, moderate complexity", 131.0, 1, None, 0, 120),
    "99215": ("Office visit, est. patient, high complexity", 184.0, 1, None, 0, 120),
    "99283": ("Emergency dept visit, moderate", 140.0, 1, None, 0, 120),
    "99285": ("Emergency dept visit, high severity", 320.0, 1, None, 0, 120),
    "36415": ("Routine venipuncture", 3.0, 2, None, 0, 120),
    "80053": ("Comprehensive metabolic panel", 11.0, 1, None, 0, 120),
    "80048": ("Basic metabolic panel", 9.0, 1, None, 0, 120),
    "85025": ("Complete blood count w/ differential", 8.0, 1, None, 0, 120),
    "93000": ("Electrocardiogram, complete", 17.0, 1, None, 0, 120),
    "93005": ("Electrocardiogram, tracing only", 8.0, 1, None, 0, 120),
    "71046": ("Chest X-ray, 2 views", 30.0, 1, None, 0, 120),
    "97110": ("Therapeutic exercise, each 15 min", 30.0, 4, None, 0, 120),
    "G0101": ("Cervical/vaginal cancer screening", 40.0, 1, "F", 0, 120),
    "88150": ("Cytopathology, cervical smear", 18.0, 1, "F", 0, 120),
    "G0103": ("Prostate cancer screening, PSA", 25.0, 1, "M", 40, 120),
    "76805": ("Obstetric ultrasound", 120.0, 1, "F", 12, 60),
    "90460": ("Immunization admin, pediatric w/ counseling", 22.0, 4, None, 0, 18),
    "J1100": ("Injection, dexamethasone 1 mg", 0.2, 20, None, 0, 120),
}

# Column-1 / column-2 pairs that should not be billed together without a valid modifier
# (NCCI-style procedure-to-procedure edits; illustrative).
UNBUNDLING_PAIRS: list[tuple[str, str]] = [
    ("80053", "80048"),  # CMP includes BMP components
    ("93000", "93005"),  # complete ECG includes tracing
]
BYPASS_MODIFIERS = {"59", "XS", "XU", "XE", "XP"}

EM_LEVEL = {"99211": 1, "99212": 2, "99213": 3, "99214": 4, "99215": 5, "99283": 3, "99285": 5}

# ICD-10 chapters used as a coarse complexity proxy for E/M level plausibility
HIGH_COMPLEXITY_DX_PREFIXES = ("I21", "I50", "J96", "N17", "A41", "C", "E10.1", "E11.6", "I63")

PLACE_OF_SERVICE = {"11": 0, "22": 1, "23": 2, "21": 3, "02": 4}  # office, outpatient, ED, inpatient, telehealth
