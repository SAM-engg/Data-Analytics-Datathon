from fastapi import FastAPI 
import joblib
from pydantic import BaseModel
import numpy as np
import pandas as pd

app=FastAPI()

class MovieData(BaseModel):
    budget: float
    gross: float
    num_voted_users: int
    duration: int
    num_critic_for_reviews: int
    num_user_for_reviews: int
    movie_facebook_likes: int
    cast_total_facebook_likes: int
    genres: str
    content_rating: str
    language: str

    

log_reg_model=joblib.load(r"models/log_reg_model.pkl")
knn_model=joblib.load(r"models/knn_model.pkl")
scaler=joblib.load(r"models/scaler.pkl")
trained_columns = joblib.load(r"models/trained_columns.pkl")

@app.post("/predict_logistic_regression")
def predict_logistic_regression(data: MovieData):
    input_df = pd.DataFrame([data.dict()])
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=trained_columns, fill_value=0)
    input_scaled = scaler.transform(input_df)

    prediction = log_reg_model.predict(input_scaled)

    return {"prediction": int(prediction[0])}

@app.post("/predict_knn")
def predict_knn(data: MovieData):
    input_df = pd.DataFrame([data.dict()])
    
    input_df = pd.get_dummies(input_df)
    input_df = input_df.reindex(columns=trained_columns, fill_value=0)

    input_scaled = scaler.transform(input_df)

    prediction = knn_model.predict(input_scaled)

    return {"prediction": int(prediction[0])}


