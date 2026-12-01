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

| Model | Test RMSPE | Test RMSE | R² |a# Optiver Realized Volatility Prediction

A systematic study of neural network optimization for short-horizon financial volatility forecasting, using market microstructure data from the Optiver Realized Volatility Prediction competition.

**Key result:** The selected neural network achieves a held-out test RMSPE of **0.240038**, a **29.35%** reduction relative to volatility persistence and an **11.85%** reduction relative to multiple log-log regression.

## Overview

Realized volatility forecasting is relevant to market making, derivatives pricing, and risk management. This project predicts the realized volatility of a stock over the next 10-minute interval using order book and trade information from the preceding interval.

Rather than maximizing model complexity, the project investigates how the numerical formulation and optimization of a neural network affect convergence, computational efficiency, numerical stability, and out-of-sample predictive performance.

## Data and methodology

- **Dataset:** [Optiver Realized Volatility Prediction (Kaggle)](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction)
- **Sample:** 428,932 stock-time observations across 112 stocks.
- **Predictors:** 22 engineered features capturing historical realized volatility, weighted average price, bid-ask spreads, order book imbalance, market depth, trading volume, order activity, and missing-trade information.
- **Data split:** Approximately 70% training, 15% validation, and 15% testing, grouped by anonymized `time_id` to prevent the same time bucket from appearing in multiple splits.
- **Preprocessing:** Median imputation and feature standardization fitted using training data only; nonlinear feature transformations are evaluated separately.
- **Baselines:** Volatility persistence, univariate and multivariate OLS, log-target regression, transformed-feature regression, and weighted least squares.

The validation set is used for experimental comparisons and checkpoint selection. The held-out test set is reserved for final model evaluation.

## Numerical optimization experiments

| Experiment | Main observation |
|---|---|
| Optimization algorithms | Compared SGD, momentum SGD, RMSprop, and Adam; performance varied with learning rate. |
| Learning rate | Evaluated learning rates from 0.0001 to 0.1; some configurations exhibited poor convergence despite remaining numerically finite. |
| Network depth | Three hidden layers achieved the lowest observed validation RMSPE in the depth experiment. |
| Network width | Increasing width substantially increased parameter count and runtime, with limited predictive improvement under fixed settings. |
| Width–learning rate interaction | Smaller learning rates reduced training loss in wider networks, partially explaining their earlier optimization difficulties. |
| Feature representation | Unscaled features encountered numerical failure; standardization enabled successful training. Additional log transformations did not improve the neural network's best validation RMSPE in this comparison. |
| Outcome transformation and loss | MSPE achieved lower and more consistent validation RMSPE than log-target MSE and original-scale MSE under the tested settings. |

## Selected model

| Component | Configuration |
|---|---|
| Architecture | 22 → 64 → 32 → 32 → 1 |
| Trainable parameters | 4,641 |
| Hidden activation | ReLU |
| Optimizer | RMSprop |
| Learning rate | 0.001 |
| Batch size | 512 |
| Training budget | 30 epochs |
| Selected checkpoint | Epoch 27 (minimum validation RMSPE) |
| Feature representation | Standardized predictors |
| Target normalization | Training-set median |
| Output transformation | Exponential |
| Training objective | Mean squared percentage error (MSPE) |
| Random seed | 42 |

The training objective is MSPE, which equals the square of the evaluation metric RMSPE. Predictions are positive and are returned to the original volatility scale using the training-set median.

## Results

### Held-out test performance

| Model | Validation RMSPE ↓ | Test RMSPE ↓ | Test RMSE ↓ | Test R² ↑ |
|---|---:|---:|---:|---:|
| Volatility persistence | 0.340739 | 0.339750 | 0.001820 | 0.581419 |
| Multiple log-log OLS | 0.277575 | 0.272307 | **0.001297** | **0.787466** |
| MSPE neural network | **0.237436** | **0.240038** | 0.001365 | 0.764558 |

### Predictive trade-offs

The neural network outperforms log-log OLS in eight of ten realized-volatility deciles. Improvements are strongest at low volatility levels, while OLS achieves lower RMSPE in the two highest deciles. In the highest decile, the neural network's mean relative prediction error is approximately -19.60%, versus -9.84% for OLS.

The MSPE objective improves relative prediction accuracy but does not minimize absolute error. This distinction is relevant when choosing a forecasting model for applications concerned with extreme volatility. Deciles are defined using realized outcomes and are descriptive diagnostics, not ex-ante trading regimes.

## Repository structure

```text
optiver-volatility-prediction/
├── notebooks/                 # Five notebooks, in execution order
│   ├── 01_...ipynb             # Data preparation and feature engineering
│   ├── 02_baseline_models.ipynb
│   ├── 03_neural_network.ipynb
│   ├── 04_optimization_experiments.ipynb
│   └── 05_final_evaluation.ipynb
├── results/                   # Experiment summaries and training histories (CSV)
├── requirements.txt
├── .gitignore
└── README.md
```

Raw and processed data, virtual environments, and model checkpoints are excluded from version control.

## Reproducing the analysis

The feature engineering notebook was executed on Kaggle; the subsequent modeling experiments were executed locally. A CPU is sufficient for the main optimization experiments.

1. Clone this repository and create a Python environment. The local analysis used Python 3.12.

   ```bash
   git clone https://github.com/EvelynHuang00/optiver-volatility-prediction.git
   cd optiver-volatility-prediction
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   mkdir -p data results
   ```

2. Obtain access to the competition dataset on Kaggle and run Notebook 01 with the competition data attached. Export the resulting `features.parquet` to the local `data/` directory. If running the notebook outside Kaggle, update the input and output paths accordingly.
3. Open the subsequent notebooks in Jupyter or VS Code using the project environment. Run from the `notebooks/` directory so relative paths resolve correctly.
4. Execute Notebook 02 to regenerate the training/validation split, fitted preprocessing, statistical baselines, `data/preprocessed.npz`, and `data/test_data.npz`.
5. Execute Notebook 03 to reproduce the initial neural network, and Notebook 04 to reproduce the optimization experiments and regenerate `results/objective_checkpoints.pt`.
6. Execute Notebook 05 to load the selected checkpoint, evaluate the held-out test set, and reproduce the residual and volatility-decile diagnostics.

The committed CSV results can be inspected without downloading the dataset or retraining the models. The dependency file records the local environment; platform-specific packages may require adjustment on other systems.

## Limitations

- The anonymized time-bucket split is not a chronological backtest and does not establish live trading performance.
- Most experiments use one random seed and a fixed training budget. The observed rankings are conditional on these settings and the tested configurations.
- Model tuning and checkpoint selection use the validation set. Preliminary exploratory analysis of stock 0 preceded the split, so the held-out test set was not completely isolated from exploratory decisions.
- The MSPE model tends to underpredict high realized volatility, and OLS retains an advantage in absolute-error metrics.
- No trading strategy, transaction cost analysis, or risk-adjusted return evaluation is claimed.

## Technologies

Python · PyTorch · Polars · Pandas · NumPy · SciPy · scikit-learn · Matplotlib · Jupyter · Git

## Academic context

STAT 243 — Statistical Computing, University of California, Berkeley, Fall 2026.

Competition data are provided by Optiver through Kaggle and are not redistributed in this repository.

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
