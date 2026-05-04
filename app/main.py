import os
import joblib
import pandas as pd

from fastapi import FastAPI, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.database import SessionLocal, Prediction, init_db


MODEL_PATH = os.getenv("MODEL_PATH", "models/insurance_model.pkl")

model = joblib.load(MODEL_PATH)

app = FastAPI(title="Medical Cost Prediction API")


@app.on_event("startup")
def startup():
    init_db()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class InsuranceFeatures(BaseModel):
    age: int
    sex: str
    bmi: float
    children: int
    smoker: str
    region: str


@app.get("/")
def root():
    return {"message": "Medical Cost Prediction API is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(data: InsuranceFeatures, db: Session = Depends(get_db)):
    input_df = pd.DataFrame([data.dict()])

    prediction = model.predict(input_df)[0]
    predicted_charges = round(float(prediction), 2)

    record = Prediction(
        age=data.age,
        sex=data.sex,
        bmi=data.bmi,
        children=data.children,
        smoker=data.smoker,
        region=data.region,
        predicted_charges=predicted_charges
    )

    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "prediction_id": record.id,
        "predicted_charges": predicted_charges
    }


@app.get("/predictions")
def get_predictions(db: Session = Depends(get_db)):
    records = db.query(Prediction).all()

    return [
        {
            "id": item.id,
            "age": item.age,
            "sex": item.sex,
            "bmi": item.bmi,
            "children": item.children,
            "smoker": item.smoker,
            "region": item.region,
            "predicted_charges": item.predicted_charges
        }
        for item in records
    ]