from fastapi import FastAPI
from app.predictor import model
from app.schema import Passenger
import pandas as pd

app = FastAPI()


@app.get("/")
def home():
    return {"message": "Titanic Model API"}


@app.post("/predict")
def predict(passenger: Passenger):

    df = pd.DataFrame([passenger.model_dump()])

    prediction = model.predict(df)

    return {
        "prediction": int(prediction[0])
    }