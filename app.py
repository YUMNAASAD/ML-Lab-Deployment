
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Create FastAPI application
app = FastAPI()

# Load trained ML model
model = joblib.load("model.pkl")


# Define input data
class Flower(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# Home route
@app.get("/")
def home():
    return {
        "message": "Machine Learning API is running!"
    }


# Prediction route
@app.post("/predict")
def predict(data: Flower):

    input_data = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    prediction = model.predict(input_data)

    return {
        "prediction": str(prediction[0])
    }
