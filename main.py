import math
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "flight_delay_model_v1.pkl"


app = FastAPI(title="Flight Delay Prediction API", version="1.0.0")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


def load_model() -> object:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


model = load_model()


class FlightInput(BaseModel):
    AIRLINE: str = Field(..., min_length=1)
    ORIGIN_AIRPORT: str = Field(..., min_length=1)
    DESTINATION_AIRPORT: str = Field(..., min_length=1)
    DISTANCE: float = Field(..., gt=0)
    MONTH: int = Field(..., ge=1, le=12)
    DAY_OF_WEEK: int = Field(..., ge=1, le=7)
    SCHEDULED_DEPARTURE: str = Field(..., min_length=3, max_length=4)

    @field_validator("SCHEDULED_DEPARTURE")
    @classmethod
    def validate_hhmm(cls, value: str) -> str:
        if not value.isdigit():
            raise ValueError("SCHEDULED_DEPARTURE must be numeric in HHMM format")

        padded = value.zfill(4)
        hour = int(padded[:2])
        minute = int(padded[2:])
        if hour > 23 or minute > 59:
            raise ValueError("SCHEDULED_DEPARTURE must be a valid HHMM time")
        return padded


def create_feature_row(payload: FlightInput) -> pd.DataFrame:
    scheduled = payload.SCHEDULED_DEPARTURE.zfill(4)
    hour = int(scheduled[:2])

    hour_sin = math.sin(2 * math.pi * hour / 24)
    hour_cos = math.cos(2 * math.pi * hour / 24)
    month_sin = math.sin(2 * math.pi * payload.MONTH / 12)
    month_cos = math.cos(2 * math.pi * payload.MONTH / 12)

    row = {
        "AIRLINE": payload.AIRLINE,
        "ORIGIN_AIRPORT": payload.ORIGIN_AIRPORT,
        "DESTINATION_AIRPORT": payload.DESTINATION_AIRPORT,
        "DISTANCE": payload.DISTANCE,
        "DAY_OF_WEEK": payload.DAY_OF_WEEK,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "month_sin": month_sin,
        "month_cos": month_cos,
    }
    return pd.DataFrame([row])


@app.get("/", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
def predict_delay(payload: FlightInput) -> dict:
    try:
        features = create_feature_row(payload)
        proba = model.predict_proba(features)[0][1]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return {"delay_probability": round(float(proba), 4)}