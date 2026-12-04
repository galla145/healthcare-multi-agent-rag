"""Amazon Bedrock AgentCore Runtime entrypoint.

Deploy with the AgentCore starter toolkit:

    agentcore configure --entrypoint src/healthcare_agents/agentcore_app.py --name healthcare_supervisor
    agentcore launch
    agentcore invoke '{"prompt": "I have crushing chest pain and my left arm is numb"}'

Payload schema (superset of :class:`AssistRequest`)::

    {"prompt": "...", "session_id": "...", "patient_id": "...", "claim": {...}, "vitals": {...}, "age": 54}
"""

from __future__ import annotations

import os

from bedrock_agentcore.runtime import BedrockAgentCoreApp

from healthcare_agents.agents.orchestrator import get_supervisor
from healthcare_agents.models import AssistRequest

app = BedrockAgentCoreApp()


@app.entrypoint
def invoke(payload: dict, context=None) -> dict:
    session_id = payload.get("session_id") or getattr(context, "session_id", None)
    req = AssistRequest(
        message=payload.get("prompt") or payload.get("message", ""),
        session_id=session_id,
        patient_id=payload.get("patient_id"),
        claim=payload.get("claim"),
        vitals=payload.get("vitals") or {},
        age=payload.get("age"),
    )
    return get_supervisor().run(req).model_dump(mode="json")


if __name__ == "__main__":
    # Inside AgentCore Runtime we default to AWS mode unless explicitly overridden.
    os.environ.setdefault("HC_MODE", "aws")
    app.run()  # serves POST /invocations and GET /ping on :8080 (AgentCore contract)
