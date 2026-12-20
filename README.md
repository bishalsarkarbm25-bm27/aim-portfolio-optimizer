# Portfolio Optimization & Investment Risk Analysis

**Course:** Generative AI for Managers (AIM) — PGDM Batch 2025–27, Term V  
**Institution:** Praxis Business School  
**Group:** Group 4 (Finance)

## Overview
An interactive Streamlit dashboard that helps investors allocate capital across 5–10 stocks using Modern Portfolio Theory (MPT) and Generative AI. The app uses simulated synthetic stock price series (Option B) with customizable return, volatility, and correlation profiles, and also supports uploading/downloading CSV datasets.

## Key Features
- **Synthetic Data Generator & CSV Support:** Generates 5–10 realistic sector-diversified stock price series with all required fields (`Date`, `Stock Symbol`, `Adj Close Price`, `Daily Return`, `Annualized Return`, `Annualized Volatility`, `Correlation`), plus CSV upload and download.
- **Strategy Comparison:** Optimizes and compares **Equal-Weight**, **Minimum-Volatility**, and **Maximum-Sharpe** portfolios.
- **Interactive Controls:** Dynamic sliders for investment amount, risk-free rate, number of stocks, simulation horizon, and market volatility.
- **Visualizations:** Portfolio allocation charts, pairwise correlation heatmap, risk-return scatter plot, Monte Carlo & mathematical efficient frontier, and historical portfolio value performance.
- **GenAI Managerial Advisor:** Integrates Google Gemini to interpret live portfolio metrics, diversification benefits, and investor-specific allocation recommendations.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py