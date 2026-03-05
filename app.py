from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import numpy as np
import json
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

app = FastAPI(title="Volatility Predictor API")

import joblib

tsla_model = joblib.load("tsla_stack.joblib")
doge_model = joblib.load("doge_stack.joblib")
pca = joblib.load("pca.joblib")
scaler = joblib.load("scaler.joblib")

embedder = SentenceTransformer("all-MiniLM-L6-v2")


class PredictionRequest(BaseModel):
    tweets_window: List[List[str]]
    asset: str
    lag_features_window: List[List[float]]


class PredictionResponse(BaseModel):
    asset: str
    high_volatility_probability: float
    prediction: str
    threshold_used: float


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    assert len(request.tweets_window) == 5, "Need exactly 5 days of tweets"
    assert len(request.lag_features_window) == 5, "Need exactly 5 days of features"

    daily_vectors = []
    for day_tweets in request.tweets_window:
        if day_tweets:
            embs = embedder.encode(day_tweets)
            daily_vectors.append(embs.mean(axis=0))
        else:
            daily_vectors.append(np.zeros(384))

    scaled = scaler.transform(np.array(daily_vectors))
    pca_components = pca.transform(scaled)

    sequence = []
    for i in range(5):
        day_features = np.concatenate([
            np.array(request.lag_features_window[i]),
            pca_components[i]
        ])
        sequence.append(day_features)

    X = np.array(sequence).flatten().reshape(1, -1)

    model = tsla_model if request.asset.upper() == "TSLA" else doge_model
    prob = model.predict_proba(X)[0, 1]
    threshold = 0.3
    prediction = "HIGH" if prob >= threshold else "CALM"

    return PredictionResponse(
        asset=request.asset.upper(),
        high_volatility_probability=round(float(prob), 4),
        prediction=prediction,
        threshold_used=threshold
    )


@app.get("/health")
def health():
    return {"status": "ok"}