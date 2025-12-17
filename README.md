# Stock Market Analysis

## Project Overview
This repository contains a comprehensive data science project that applies three distinct modeling paradigms — Time-Series Forecasting, Survival Analysis, and Learning-to-Rank—to the historical daily performance of five major technology stocks (AAPL, MSFT, AMZN, GOOGL, META). The project involves detailed exploratory data analysis (EDA) to understand the data's statistical properties, followed by the development, evaluation, and comparison of multiple models for each predictive task.

## Table of Contents

1.  [Introduction](#introduction)
2.  [Project Goals & Stakeholders](#project-goals--stakeholders)
3.  [Chosen Metrics](#chosen-metrics)
4.  [Dataset](#dataset)
5.  [Project Structure](#project-structure)
6.  [Setup](#setup)
7.  [Usage](#usage)
8.  [Analysis Workflow](#analysis-workflow)
9.  [Key Findings & Model Performance](#key-findings--model-performance)
10. [Limitations & Future Work](#limitations--future-work)
11. [Contributors](#contributors)

## Introduction
Financial markets are a rich source of time-series data, but predicting their behavior is a difficult task. This project moves beyond a single modeling approach to explore the problem from multiple angles. By attempting to forecast exact values, predict the timing of significant events, and rank relative performance, we aim to uncover which, if any, of these tasks are feasible using standard historical price and volume data. The insights gained provide a clear, data-driven perspective on the predictability of financial markets.

## Project Goals & Stakeholders

### The Goals:
- To build and rigorously evaluate a **time-series forecasting model** to predict next-day stock returns.
- To develop and compare **survival analysis models** to predict the time until a significant positive return (a daily gain of ≥5%).
- To construct and validate a **learning-to-rank model** to order stocks based on their predicted relative performance over a short-term future window.

### Stakeholders:
-   **Quantitative Analysts**: To validate which modeling techniques are effective for different financial prediction tasks.
-   **Portfolio Managers**: To receive data-driven insights that could inform asset selection and timing. The ranking model, in particular, aims to provide a tool for prioritizing short-term investment choices.
-   **Risk Managers**: To understand the predictors of extreme price movements. The survival analysis provides a framework for analyzing the timing of high-volatility events.

## Chosen Metrics

A specific primary metric was chosen for each modeling task to align with its unique objective:

-   **For Time-Series Forecasting: Root Mean Squared Error (RMSE)**
    -   **Rationale**: RMSE heavily penalizes large errors, which is critical in finance where failing to predict a major market swing is more costly than being slightly off on a calm day.

-   **For Survival Analysis: Concordance Index (C-Index)**
    -   **Rationale**: The C-Index directly measures a model's ability to correctly rank subjects by their predicted risk. A score of 1.0 is perfect, while 0.5 is equivalent to a random guess.

-   **For Ranking: Normalized Discounted Cumulative Gain (NDCG@3)**
    -   **Rationale**: NDCG is the industry standard for evaluating ranked lists. It rewards models for placing the most relevant items (highest-performing stocks) at the top. We use NDCG@3 to focus on the quality of the top-3 ranked stocks.

## Dataset

- **Source:** Yahoo Finance, accessed via the `yfinance` Python library.
- **Tickers:** AAPL (Apple), MSFT (Microsoft), AMZN (Amazon), GOOGL (Google), META (Meta Platforms).
- **Date Range:** January 1, 2010, to October 31, 2025.
- **Key Columns:** The dataset includes standard OHLCV (Open, High, Low, Close, Volume) data. All price columns have been automatically adjusted for stock splits and dividends using `auto_adjust=True`.

## Project Structure

```text
├── .venv/
├── stock_market_analysis.ipynb
├── utilities.py
├── .gitignore
├── poetry.lock
├── pyproject.toml
└── README.md
```

## Setup

### Prerequisites
- Python 3.11+
- Poetry (for dependency management)

### Installation
1.  **Clone the repository:**
    ```bash
    git clone https://github.com/eleonen/tech-stock-market-analysis
    cd tech-stock-market-analysis
    ```
2.  **Install project dependencies using Poetry:**
    ```bash
    poetry install
    ```
3.  **(Optional, Recommended) Install the Poetry shell plugin:**
    This restores the simple `poetry shell` command for environment activation.
    ```bash
    poetry self add poetry-plugin-shell
    ```
4.  **Activate the virtual environment:**
    ```bash
    poetry shell
    ```

## Usage

The entire project, from data acquisition to final analysis, is contained within the `stock_market_analysis.ipynb` Jupyter Notebook.

1.  Ensure you have Jupyter Notebook or JupyterLab installed in your Poetry environment:
    ```bash
    poetry add jupyterlab
    ```
2.  Start JupyterLab:
    ```bash
    jupyter lab
    ```
3.  Open and run the `stock_market_analysis.ipynb` notebook from the JupyterLab interface.

## Analysis Workflow

The project is structured into three main modeling tasks, each preceded by thorough data preparation and analysis:

- **Data Preparation & EDA**:
  - Downloading and reshaping data from a wide to a long format.
  - Data validation (checking for duplicates, missing values, and correct data types).
  - Deep dive into daily returns, including distribution and outlier analysis (histograms, boxplots, outlier timeline).
  - Cross-stock analysis, including normalized performance plots and a correlation matrix.
  - Analysis of time-series properties, including visual and statistical tests for stationarity (rolling statistics, ADF test).
- **Time-Series Forecasting**:
  - Engineering a rich feature set (lagged returns, moving averages, rolling volatility, time-based features).
  - Establishing performance baselines (Naive and Historical Mean forecasts).
  - Training and evaluating a classical statistical model (ARIMA).
  - Training and evaluating a machine learning model (LightGBM Regressor).
  - Comparing all models to determine the most effective approach.
- **Survival Analysis**:
  - Preparing data by defining an "event" (daily return ≥ 5%) and calculating "duration" (time since last event).
  - Exploratory analysis using Kaplan-Meier survival curves.
  - Training and rigorously evaluating a classical statistical model (Cox Proportional Hazards).
  - Training and rigorously evaluating a machine learning model (Random Survival Forest).
  - Comparing the models to identify the superior approach.
- **Learning to Rank**:
  - Preparing data by defining a forward-looking target (5-day average future return) and query groups.
  - Discretizing the continuous target into integer relevance grades.
  - Training and evaluating a LightGBM Ranker model using the `lambdarank` objective and NDCG metric.

## Key Findings & Model Performance

### Time-Series Forecasting
- **Result**: A complex LightGBM model trained on historical features **failed to outperform** a simple "Historical Mean" baseline (Overall RMSE ≈ 0.0204). The best model was a stock-specific **ARIMA(0,0,0)**, which is statistically equivalent to a mean forecast.
- **Conclusion**: This demonstrates the "Efficient Market Hypothesis." Historical price and volume data alone do not contain a sufficient signal to accurately predict the exact value of the next day's return.

### Survival Analysis
- **Result**: A classical CoxPH model failed completely when evaluated on unseen test data (C-Index < 0.5). However, a machine learning **Random Survival Forest (RSF) was highly successful**, achieving a strong overall **C-Index of 0.85** on the test set, with consistent per-stock performance.
- **Conclusion**: The timing of large positive returns *is* predictable, but the relationship is non-linear and complex. The RSF model's success, driven by volatility features, proves that a machine learning approach is superior for capturing the dynamics of market risk regimes.

### Ranking Model
- **Result**: The **LightGBM Ranker** achieved an **NDCG@3 score of 0.70** on the test set.
- **Conclusion**: While predicting the exact return is difficult, predicting the *relative order* of stock performance is a viable strategy. The model demonstrated a meaningful ability to rank stocks better than a random guess, confirming that the engineered features contain a valid signal for relative performance.

## Limitations & Future Work

### Limitations:
-   **Data Scope**: The analysis was limited to price and volume data. It did not include fundamental data (e.g., P/E ratios), macroeconomic data (e.g., interest rates), or alternative data (e.g., news sentiment).

### Future Work:
-   **Incorporate Alternative Data**: The most promising path to improving performance is to engineer features from new data sources like financial news sentiment (NLP) or key macroeconomic indicators.
-   **Advanced Hyperparameter Tuning**: Implement a structured hyperparameter search (e.g., using Optuna) with time-series cross-validation to optimize the successful RSF and LGBM Ranker models.
-   **Expand Event Definitions**: For the survival analysis, a parallel model could be built to predict the time until a significant negative event (e.g., a -5% crash) to provide a complete view of risk.

## Contributors
- [Erikas Leonenka](https://github.com/eleonen)