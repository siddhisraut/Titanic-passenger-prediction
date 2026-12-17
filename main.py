
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pickle
import pandas as pd

# Create Application
app = FastAPI(title="Titanic Survival Prediction API")

# Load Model
with open("titanic_model.pkl", "rb") as file:
    data = pickle.load(file)

model = data['model']
le_sex = data['le_sex']
le_ticket = data['le_ticket']
le_cabin = data['le_cabin']


# Input Schema
class Passenger(BaseModel):
    pclass: int = Field(ge=1, le=3)
    sex: str
    parch: int = Field(ge=0)
    ticket: str
    fare: float = Field(ge=0)
    cabin: str


# Home API
@app.get("/")
def home():
    return {
        "message": "Welcome to Titanic Survival Prediction API"
    }


# Health API
@app.get("/health")
def health():
    return {
        "status": "API is running"
    }


# Prediction API
@app.post("/titanic-prediction")
def predict_survival(passenger: Passenger):

    # Encode Sex
    if passenger.sex in le_sex.classes_:
        sex_value = int(le_sex.transform([passenger.sex])[0])
    else:
        sex_value = 0

    # Encode Ticket
    if passenger.ticket in le_ticket.classes_:
        ticket_value = int(le_ticket.transform([passenger.ticket])[0])
    else:
        ticket_value = 0

    # Encode Cabin
    if passenger.cabin in le_cabin.classes_:
        cabin_value = int(le_cabin.transform([passenger.cabin])[0])
    else:
        cabin_value = 0

    # Prepare Input Data
    input_data = pd.DataFrame([[
        passenger.pclass,
        sex_value,
        passenger.parch,
        ticket_value,
        passenger.fare,
        cabin_value
    ]], columns=[
        'Pclass', 'Sex', 'Parch', 'Ticket', 'Fare', 'Cabin'
    ])

    # Prediction
    prediction = model.predict(input_data)

    # Prediction Result
    if int(prediction[0]) == 1:
        result = "YES - Passenger Survived"
    else:
        result = "NO - Passenger Not Survived"

    return {
        "Passenger Class": passenger.pclass,
        "Sex": passenger.sex,
        "Prediction": int(prediction[0]),
        "Result": result,
        "Status": "Success"
    }
