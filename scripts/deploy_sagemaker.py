"""Deploy the packaged claims anomaly model (`artifacts/anomaly/model.tar.gz`) to Amazon SageMaker.

Prerequisites:
    - AWS credentials with SageMaker + S3 + IAM permissions
    - An IAM execution role ARN (`SAGEMAKER_ROLE_ARN` or `--role-arn`)
    - Run `hc-train-anomaly` first to produce `artifacts/anomaly/model.tar.gz`

Usage:
    python scripts/deploy_sagemaker.py --bucket my-ml-artifacts-bucket --role-arn arn:aws:iam::123456789012:role/SageMakerExecRole
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import boto3


def deploy(
    *,
    model_tar: Path,
    bucket: str,
    prefix: str,
    role_arn: str,
    endpoint_name: str,
    instance_type: str,
    region: str,
) -> str:
    if not model_tar.exists():
        raise FileNotFoundError(f"{model_tar} not found. Run `hc-train-anomaly` first.")

    s3 = boto3.client("s3", region_name=region)
    sm = boto3.client("sagemaker", region_name=region)

    key = f"{prefix.rstrip('/')}/{endpoint_name}-{int(time.time())}/model.tar.gz"
    s3.upload_file(str(model_tar), bucket, key, ExtraArgs={"ServerSideEncryption": "aws:kms"})
    model_data_url = f"s3://{bucket}/{key}"
    print(f"Uploaded model artifact to {model_data_url}")

    # AWS managed SKLearn inference image URI (us-east-1 example; adjust account/region map as needed)
    image_uri = os.environ.get(
        "SM_SKLEARN_IMAGE",
        f"683313688378.dkr.ecr.{region}.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3",
    )
    ts = time.strftime("%Y%m%d-%H%M%S")
    model_name = f"{endpoint_name}-model-{ts}"
    cfg_name = f"{endpoint_name}-cfg-{ts}"

    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": image_uri,
            "ModelDataUrl": model_data_url,
            "Environment": {
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": model_data_url,
            },
        },
        ExecutionRoleArn=role_arn,
    )
    sm.create_endpoint_config(
        EndpointConfigName=cfg_name,
        ProductionVariants=[{
            "VariantName": "AllTraffic",
            "ModelName": model_name,
            "InitialInstanceCount": 1,
            "InstanceType": instance_type,
        }],
    )

    existing = sm.list_endpoints(NameContains=endpoint_name).get("Endpoints", [])
    if any(e["EndpointName"] == endpoint_name for e in existing):
        sm.update_endpoint(EndpointName=endpoint_name, EndpointConfigName=cfg_name)
        print(f"Updating existing SageMaker endpoint {endpoint_name}...")
    else:
        sm.create_endpoint(EndpointName=endpoint_name, EndpointConfigName=cfg_name)
        print(f"Creating SageMaker endpoint {endpoint_name}...")

    waiter = sm.get_waiter("endpoint_in_service")
    waiter.wait(EndpointName=endpoint_name)
    print(f"Endpoint {endpoint_name} is InService.")
    return endpoint_name


def main() -> None:
    ap = argparse.ArgumentParser(description="Deploy claims anomaly detector to SageMaker")
    ap.add_argument("--model-tar", type=Path, default=Path("artifacts/anomaly/model.tar.gz"))
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--prefix", default="sagemaker/claims-anomaly")
    ap.add_argument("--role-arn", default=os.environ.get("SAGEMAKER_ROLE_ARN"))
    ap.add_argument("--endpoint-name", default="claims-anomaly-detector")
    ap.add_argument("--instance-type", default="ml.t3.medium")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    args = ap.parse_args()
    if not args.role_arn:
        ap.error("--role-arn or SAGEMAKER_ROLE_ARN is required")

    deploy(
        model_tar=args.model_tar,
        bucket=args.bucket,
        prefix=args.prefix,
        role_arn=args.role_arn,
        endpoint_name=args.endpoint_name,
        instance_type=args.instance_type,
        region=args.region,
    )


if __name__ == "__main__":
    main()
