
import boto3
import os

from datetime import datetime, timedelta, timezone


REGION = os.getenv("AWS_REGION", "us-east-1")

INSTANCE_ID = os.getenv("TARGET_INSTANCE_ID")


def get_cpu_metrics():

    if not INSTANCE_ID:
        raise ValueError("TARGET_INSTANCE_ID is missing")

    client = boto3.client(
        "cloudwatch",
        region_name=REGION
    )

    end_time = datetime.now(timezone.utc)
    start_time = end_time - timedelta(hours=1)

    response = client.get_metric_data(
        MetricDataQueries=[
            {
                "Id": "cpu",
                "MetricStat": {
                    "Metric": {
                        "Namespace": "AWS/EC2",
                        "MetricName": "CPUUtilization",
                        "Dimensions": [
                            {
                                "Name": "InstanceId",
                                "Value": INSTANCE_ID
                            }
                        ]
                    },
                    "Period": 300,
                    "Stat": "Average"
                },
                "ReturnData": True
            }
        ],
        StartTime=start_time,
        EndTime=end_time,
        ScanBy="TimestampDescending"
    )

    results = response["MetricDataResults"]

    if not results or not results[0]["Values"]:
        raise RuntimeError(
            "No CloudWatch CPU metrics available"
        )

    values = results[0]["Values"]
    timestamps = results[0]["Timestamps"]

    metrics = []

    for timestamp, value in zip(timestamps, values):
        metrics.append({
            "timestamp": timestamp.isoformat(),
            "cpu": round(value, 2)
        })

    return metrics

