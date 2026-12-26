
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.aws_metrics import get_cpu_metrics


# Load trained ML model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Model not found. Run: python train.py"
    )

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="AWS EC2 CPU Anomaly Detection API",
    description="ML-based EC2 CPU anomaly detection using CloudWatch",
    version="1.0.0"
)


class CPUInput(BaseModel):
    cpu: float = Field(..., ge=0, le=100)


@app.get("/")
def home():
    return {
        "message": "AWS EC2 CPU Anomaly Detection API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict")
def predict_cpu(data: CPUInput):
    try:
        input_data = pd.DataFrame({"cpu": [data.cpu]})
        prediction = model.predict(input_data)[0]

        return {
            "cpu_utilization": data.cpu,
            "prediction": (
                "Anomaly Detected"
                if prediction == -1
                else "Normal"
            )
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/aws/cpu")
def get_aws_cpu():
    try:
        metrics = get_cpu_metrics()

        if not metrics:
            return {
                "message": "No CloudWatch CPU metrics found",
                "metrics": []
            }

        input_data = pd.DataFrame({
            "cpu": [metric["cpu"] for metric in metrics]
        })

        predictions = model.predict(input_data)

        results = []

        for metric, prediction in zip(metrics, predictions):
            results.append({
                "timestamp": metric["timestamp"],
                "cpu_utilization": metric["cpu"],
                "prediction": (
                    "Anomaly Detected"
                    if prediction == -1
                    else "Normal"
                )
            })

        return {
            "instance_id": "CloudWatch target instance",
            "total_metrics": len(results),
            "results": results
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

