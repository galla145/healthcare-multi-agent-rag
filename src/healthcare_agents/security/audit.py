"""Append-only audit trail (HIPAA §164.312(b) audit controls).

Every agent invocation is logged with *who / what / when* and hashes of the
input and output — never the raw clinical text. In AWS this file sink is
replaced by CloudWatch Logs (KMS-encrypted) + CloudTrail data events.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from healthcare_agents.config import get_settings

_lock = threading.Lock()


def _digest(value: Any) -> str:
    raw = value if isinstance(value, str) else json.dumps(value, default=str, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def audit(event: str, *, actor: str = "system", session_id: str | None = None,
          input_obj: Any = None, output_obj: Any = None, **meta: Any) -> dict[str, Any]:
    record = {
        "id": str(uuid.uuid4()),
        "ts": time.time(),
        "event": event,
        "actor": actor,
        "session_id": session_id,
        "input_sha256": _digest(input_obj) if input_obj is not None else None,
        "output_sha256": _digest(output_obj) if output_obj is not None else None,
        **meta,
    }
    path: Path = get_settings().audit_log_path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except OSError:  # pragma: no cover - audit must never break the request path
        pass
    return record
