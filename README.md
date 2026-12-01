# Optiver Realized Volatility Prediction

A systematic investigation of numerical optimization and deep
learning for short-horizon financial volatility forecasting.

## Project Overview

This project investigates how optimization algorithms, learning
rates, neural network architecture, feature representation, and
objective functions affect realized volatility prediction.

The dataset contains 428,932 stock-time observations across
112 stocks, with 22 engineered financial predictors.

## Results

| Model | Test RMSPE | Test RMSE | R² |
|---|---:|---:|---:|
| Persistence | 0.339750 | 0.001820 | 0.581419 |
| Log-Log OLS | 0.272307 | 0.001297 | 0.787466 |
| MSPE Neural Network | 0.240038 | 0.001365 | 0.764558 |

The final neural network achieves a 29.35% reduction in RMSPE
relative to the persistence baseline and an 11.85% reduction
relative to log-log regression.

## Dataset

Optiver Realized Volatility Prediction:

https://www.kaggle.com/competitions/optiver-realized-volatility-prediction

The original dataset is not included in this repository.

## Technologies

Python, PyTorch, Polars, Pandas, NumPy, Scikit-learn,
Matplotlib, Jupyter and Git.

## Academic Context

STAT 243 — Statistical Computing
University of California, Berkeley, Fall 2026.