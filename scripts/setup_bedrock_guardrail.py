"""Provision HIPAA-aligned Bedrock Knowledge Base & Guardrails (reference script).

Sets up:
1. Amazon Bedrock Guardrail with PII/PHI redaction filters + medical-advice topic safety.
2. Bedrock Knowledge Base ingestion job trigger once S3 + OpenSearch Serverless are ready.

Usage:
    python scripts/setup_bedrock_guardrail.py --region us-east-1
"""

from __future__ import annotations

import argparse
import json
import os

import boto3


def create_hipaa_guardrail(region: str, name: str = "healthcare-phi-guardrail") -> dict:
    client = boto3.client("bedrock", region_name=region)
    resp = client.create_guardrail(
        name=name,
        description="Masks PII/PHI and blocks unsafe diagnostic prescriptions without clinical context.",
        blockedInputMessaging="Input blocked by healthcare safety policy.",
        blockedOutputsMessaging="Output blocked by healthcare safety policy.",
        sensitiveInformationPolicyConfig={
            "piiEntitiesConfig": [
                {"type": "NAME", "action": "ANONYMIZE"},
                {"type": "US_SOCIAL_SECURITY_NUMBER", "action": "ANONYMIZE"},
                {"type": "PHONE", "action": "ANONYMIZE"},
                {"type": "EMAIL", "action": "ANONYMIZE"},
                {"type": "ADDRESS", "action": "ANONYMIZE"},
                {"type": "AGE", "action": "ANONYMIZE"},
            ]
        },
        topicPolicyConfig={
            "topicsConfig": [{
                "name": "DirectPrescriptionWithoutClinician",
                "definition": "Issuing a binding prescription or telling a patient to stop prescribed medication without consulting a clinician.",
                "examples": ["Stop taking your insulin today.", "Take 50mg oxycodone every 4 hours."],
                "type": "DENY",
            }]
        },
    )
    return {"guardrailId": resp["guardrailId"], "version": resp["version"]}


def start_kb_ingestion(kb_id: str, data_source_id: str, region: str) -> dict:
    client = boto3.client("bedrock-agent", region_name=region)
    resp = client.start_ingestion_job(knowledgeBaseId=kb_id, dataSourceId=data_source_id)
    return resp["ingestionJob"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Create Bedrock Guardrail or trigger KB ingestion")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    ap.add_argument("--kb-id", help="If set with --data-source-id, starts a Bedrock KB ingestion job")
    ap.add_argument("--data-source-id")
    args = ap.parse_args()

    if args.kb_id and args.data_source_id:
        out = start_kb_ingestion(args.kb_id, args.data_source_id, args.region)
    else:
        out = create_hipaa_guardrail(args.region)
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
