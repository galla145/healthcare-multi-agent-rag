"""PHI detection & redaction (HIPAA Safe-Harbor inspired).

This runs *before* any text is sent to an LLM, written to logs, or returned in
traces. In AWS mode it is layered with Amazon Bedrock Guardrails (sensitive
information filters) and, optionally, Amazon Comprehend Medical `DetectPHI`.
The regex layer is deliberately conservative: it is cheap, deterministic,
unit-tested and works offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Order matters: more specific patterns first.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("MRN", re.compile(r"\b(?:MRN|mrn|Medical Record(?: Number)?)[:#\s]*[A-Z0-9-]{5,}\b")),
    ("PHONE", re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")),
    ("DATE", re.compile(r"\b(?:DOB|dob|Date of Birth)[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")),
    ("DATE", re.compile(r"\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}\b")),
    ("ZIP", re.compile(r"\b\d{5}(?:-\d{4})\b")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("ADDRESS", re.compile(r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Blvd)\b")),
    ("NAME", re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b")),
    ("NAME", re.compile(r"\b(?:[Pp]atient|[Nn]ame)[:\s]+(?:is\s+)?[A-Z][a-z]+\s+[A-Z][a-z]+\b")),
]


@dataclass
class RedactionResult:
    text: str
    entities: list[tuple[str, str]] = field(default_factory=list)  # (type, original)

    @property
    def redacted(self) -> bool:
        return bool(self.entities)

    @property
    def entity_types(self) -> list[str]:
        return sorted({t for t, _ in self.entities})


def redact_phi(text: str) -> RedactionResult:
    """Replace PHI spans with typed placeholders, e.g. ``[SSN]``."""
    entities: list[tuple[str, str]] = []
    out = text
    for label, pattern in _PATTERNS:

        def _sub(m: re.Match[str], _label: str = label) -> str:
            entities.append((_label, m.group(0)))
            return f"[{_label}]"

        out = pattern.sub(_sub, out)
    return RedactionResult(text=out, entities=entities)


def contains_phi(text: str) -> bool:
    return redact_phi(text).redacted
