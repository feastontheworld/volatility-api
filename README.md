# Elon Musk Tweet Volatility Predictor

A machine learning system that predicts next-day TSLA and DOGE price volatility 
from Elon Musk's tweets. Elon's public statements as CEO and largest shareholder 
have demonstrated measurable market impact, making his Twitter activity a 
meaningful signal for short-term volatility risk.

## Problem

Quantifying the relationship between Elon Musk's tweet behavior and next-day 
stock volatility — framed as a binary classification task (high vs. calm 
volatility) optimized for recall, since missing a high-volatility day is more 
costly than a false alarm.

## Architecture

**Feature Engineering**
- 42 engineered features: VADER sentiment, engagement metrics, attention 
  concentration (HHI), topic flags, style signals (caps ratio, exclamation marks)
- Sentence transformer embeddings (all-MiniLM-L6-v2) averaged per trading day, 
  compressed to 20 dimensions via PCA

**Modeling**
- 5-day sliding window sequences capture temporal context
- Stacking ensemble: LightGBM + XGBoost + Random Forest base learners, 
  Logistic Regression meta-learner
- Hyperparameter tuning via Optuna (Bayesian optimization, 10 trials)
- Chronological train/test split to prevent data leakage

**Deployment**
- FastAPI REST endpoint accepting 5 days of tweet text + engineered features
- Returns volatility probability and HIGH/CALM prediction

## Results

| Asset | ROC-AUC | Notes |
|-------|---------|-------|
| TSLA  | 0.77    | Stacking ensemble, held-out chronological test set |
| DOGE  | 0.57    | Weaker signal — meme-driven volatility less tweet-dependent |

Model performance degrades post-Twitter acquisition (Oct 2022), suggesting 
Elon's communication patterns shifted in ways that alter the tweet-volatility 
relationship.

## Limitations

- Small test set (127 observations) — AUC estimate has high variance
- Dataset covers 2020–2022; extending to 2024 is a clear next step
- regime_post_oct2022 feature captures acquisition as binary dummy but 
  doesn't fully model the behavioral shift

## Stack

Python · LightGBM · XGBoost · scikit-learn · sentence-transformers · 
FastAPI · Optuna · pandas · numpy

## API Usage
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tweets_window": [["TSLA looking strong"], ["Big announcement soon"], 
                      ["Love what the team built"], ["Model S is insane"], 
                      ["Autopilot update dropping"]],
    "asset": "TSLA",
    "lag_features_window": [[0,...], [0,...], [0,...], [0,...], [0,...]]
  }'
```