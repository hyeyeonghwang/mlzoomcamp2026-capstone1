"""FastAPI service that serves the diabetes-risk model."""
import os
import pickle
from pathlib import Path

import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_FILE = Path(__file__).parent / "model.bin"

with open(MODEL_FILE, "rb") as f:
    bundle = pickle.load(f)
dv, model, THRESHOLD = bundle["dv"], bundle["model"], bundle["threshold"]

app = FastAPI(title="Diabetes Risk Screening API")


class Patient(BaseModel):
    HighBP: int = Field(..., ge=0, le=1, description="High blood pressure (0/1)")
    HighChol: int = Field(..., ge=0, le=1)
    CholCheck: int = Field(..., ge=0, le=1, description="Cholesterol check in last 5 years")
    BMI: float = Field(..., ge=10, le=100)
    Smoker: int = Field(..., ge=0, le=1)
    Stroke: int = Field(..., ge=0, le=1)
    HeartDiseaseorAttack: int = Field(..., ge=0, le=1)
    PhysActivity: int = Field(..., ge=0, le=1)
    Fruits: int = Field(..., ge=0, le=1)
    Veggies: int = Field(..., ge=0, le=1)
    HvyAlcoholConsump: int = Field(..., ge=0, le=1)
    AnyHealthcare: int = Field(..., ge=0, le=1)
    NoDocbcCost: int = Field(..., ge=0, le=1)
    GenHlth: int = Field(..., ge=1, le=5, description="1=excellent ... 5=poor")
    MentHlth: int = Field(..., ge=0, le=30, description="Days of poor mental health (last 30)")
    PhysHlth: int = Field(..., ge=0, le=30, description="Days of poor physical health (last 30)")
    DiffWalk: int = Field(..., ge=0, le=1)
    Sex: int = Field(..., ge=0, le=1, description="0=female, 1=male")
    Age: int = Field(..., ge=1, le=13, description="13-level age category")
    Education: int = Field(..., ge=1, le=6)
    Income: int = Field(..., ge=1, le=8)


class Prediction(BaseModel):
    diabetes_probability: float
    high_risk: bool
    threshold: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient) -> Prediction:
    X = dv.transform([patient.model_dump()])
    prob = float(model.predict(xgb.DMatrix(X, feature_names=list(dv.get_feature_names_out())))[0])
    return Prediction(diabetes_probability=round(prob, 4), high_risk=prob >= THRESHOLD, threshold=THRESHOLD)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 9696)))
