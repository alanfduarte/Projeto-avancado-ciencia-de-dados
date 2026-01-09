import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import ARTIFACTS_DIR
from src.models.predict import load_model

MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"

app = FastAPI(title="Churn Prediction API", version="1.0.0")

try:
    MODEL = load_model(MODEL_PATH)
except FileNotFoundError as exc:
    MODEL = None
    MODEL_ERROR = str(exc)


class CustomerInput(BaseModel):
    customer_id: str | None = Field(default=None, description="Optional customer identifier")
    gender: str
    senior_citizen: int
    partner: str
    dependents: str
    tenure_months: int
    phone_service: str
    internet_service: str
    contract: str
    payment_method: str
    monthly_charges: float
    total_charges: float


@app.get("/health")
def health_check():
    if MODEL is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model artifact not found. Run training first. {MODEL_ERROR}",
        )
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: CustomerInput):
    if MODEL is None:
        raise HTTPException(
            status_code=500,
            detail=f"Model artifact not found. Run training first. {MODEL_ERROR}",
        )
    input_df = pd.DataFrame([payload.model_dump(exclude_none=True)])
    churn_probability = float(MODEL.predict_proba(input_df)[:, 1][0])
    return {"churn_probability": churn_probability}
