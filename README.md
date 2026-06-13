"ML system for sector-aware cross-stock signal prediction on NSE — Random Forest + FinBERT"
# Sector-Aware Cross-Stock Signal Propagation System

A machine learning system that predicts next-day stock price direction (and expected magnitude) for NSE-listed stocks, using two complementary approaches: **self-prediction** (a stock's own historical patterns) and **cross-stock signal propagation** (using a sector peer's movement as a leading indicator).

Built on 8 years of daily price/volume data across **75 NSE stocks spanning 8 sectors** (IT, Banking, Pharma, Auto, Energy, FMCG, Finance, Metal).

---

## Why this project

Sector peers often move together — when one IT stock reports strong earnings or shows momentum, others in the same sector frequently follow within a day. This project tests that idea systematically using Random Forest models, rather than relying on manual observation.

---

## What it does

**Mode 1 — Self Prediction**
Trains a Random Forest classifier (+ regressor) on a single stock's own historical return, momentum, volatility, RSI, and volume features to predict whether it goes UP or DOWN the next trading day, and by roughly how much.

**Mode 2 — Cross-Stock Signal Propagation**
Uses a "signal" stock's today features + a "target" stock's own features to predict the target's next-day movement. Before predicting, the system checks the historical correlation between the two stocks and flags whether the signal is statistically meaningful (STRONG / MODERATE / WEAK).

Both modes output:
- Direction (UP / DOWN) with probability split
- Expected percentage move (regression)
- Correct "today vs tomorrow" framing based on current time relative to market close (3:30 PM IST)

---

## Results

| Sector | Cross-Stock Direction Accuracy |
|---|---|
| IT | 79.1% |
| FMCG | 76.0% |
| Banking, Pharma, Energy | ~70-75% |

| Sector | Regression MAE (next-day % move) |
|---|---|
| IT | ±0.72% |
| Pharma | ±0.96% |
| Banking / Energy | ±0.97% |
| Auto | ±1.01% |

Self-prediction (single stock, no cross-stock signal) baseline: **46-57%**, with INFY and HINDALCO showing the strongest individual predictability (~56-57%).

---

## Tech Stack

- **Data**: `yfinance` (daily OHLCV, 2018-present)
- **Modeling**: scikit-learn (`RandomForestClassifier`, `RandomForestRegressor`)
- **NLP**: FinBERT (`ProsusAI/finbert`) for financial news sentiment scoring
- **Feature Engineering**: returns, 5/10/20-day moving averages, volatility (rolling std), RSI, volume change
- **Visualization**: Matplotlib (correlation heatmaps, feature importance plots)

---

## Features Used

**Self-prediction model (9 features):** `return_today`, `ma5`, `ma10`, `ma20`, `volatility`, `volume_change`, `rsi`, `return_2d`, `return_3d`

**Cross-stock model (8 features):** signal stock's `return`, `ma5`, `ma10`, `volatility`, `volume_change` + target stock's `return`, `ma5`, `ma10`

---

## Limitations & Honest Notes

- **Sentiment data is synthetic** for the historical backtest (FinBERT scores real headline templates, but daily sentiment over 8 years was simulated due to lack of a free historical news API). Real news feeds would likely improve results further.
- **Historical accuracy ≠ future guarantee.** Models are trained on 2018-2026 data; market regimes shift, so live performance should be monitored and models periodically retrained.
- **This is a research/educational project**, not a trading signal — always validate correlation strength before trusting a cross-stock prediction.

---

## How to Run

1. Open `Stock prediction.ipynb` in Jupyter
2. Run cells in order (data download → feature engineering → model training → prediction)
3. Use the interactive prediction cell at the end — select Mode 1 (self) or Mode 2 (cross-stock), enter stock/sector names, and get a live prediction using the latest market data

---

## Future Improvements

- Real-time financial news API for live sentiment scoring
- Earnings-day-specific models (separate regime for earnings vs. normal trading days)
- Expand beyond Random Forest to gradient boosting (XGBoost/LightGBM) and compare
- Web-based UI for non-technical users
