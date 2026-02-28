# 🔗 Supplychain Forecasting and Optimization — Wiki

> **Hybrid LSTM + XGBoost demand forecasting system** that solves the Supply Chain Paradox using machine learning, ensemble blending, and inventory optimization.

---

## 📌 Project Status

| Notebook | Title | Status |
|---|---|---|
| 01 | Data Loading & Validation | ✅ Complete |
| 02 | Exploratory Data Analysis | ✅ Complete |
| 03 | Feature Engineering | ✅ Complete |
| 04 | LSTM Model | ✅ Complete |
| 05 | XGBoost Model | ✅ Complete |
| 06 | Hybrid Model | ✅ Complete |
| 07 | Inventory Optimization | 🔄 In Progress |
| 08 | Results Dashboard | 🔄 In Progress |

---

## 📚 Wiki Pages

| Page | Description |
|---|---|
| [Project Overview](Project_Overview) | Problem statement, architecture, goals |
| [Dataset](Dataset) | All 15 columns explained with types and roles |
| [Notebook Pipeline](Notebook_Pipeline) | Step-by-step breakdown of all 8 notebooks |
| [Feature Engineering](Feature_Engineering) | All ~66 features — lag, rolling, cyclic, interaction |
| [Models](Models) | LSTM architecture, XGBoost tuning, hybrid strategies |
| [Inventory Optimization](Inventory_Optimization) | Safety Stock, ROP, EOQ formulas and simulation |
| [API Usage](API_Usage) | FastAPI endpoints, request/response examples |
| [File Reference](File_Reference) | All 35 output files explained |
| [Setup & Installation](Setup_and_Installation) | How to run the project locally |
| [FAQ](FAQ) | Common errors and fixes |

---

## ⚡ Quick Start

```bash
# Clone
git clone https://github.com/Krish-kunjadiya/Supplychain_Forecasting_and_Optimization.git
cd Supplychain_Forecasting_and_Optimization

# Install
pip install -r requirements.txt

# Run notebooks in order
jupyter notebook
# → Start from 01_data_validation.ipynb
```

---

## 🏗️ System Architecture

```
Raw Dataset (~90k rows)
        │
        ▼
┌─────────────────┐
│  NB01 Validate  │  Schema checks, nulls, duplicates
└────────┬────────┘
         ▼
┌─────────────────┐
│   NB02 EDA      │  Trends, seasonality, promotion lift
└────────┬────────┘
         ▼
┌─────────────────┐
│ NB03 Features   │  ~66 XGB features · 21 LSTM features
└────┬────────┬───┘
     │        │
     ▼        ▼
┌─────────┐ ┌──────────┐
│  LSTM   │ │ XGBoost  │   Phase 1: The Brain
│  NB04   │ │  NB05    │
└────┬────┘ └────┬─────┘
     │            │
     └─────┬──────┘
           ▼
    ┌─────────────┐
    │ Hybrid NB06 │   4 blend strategies
    └──────┬──────┘
           ▼
    ┌─────────────┐
    │ Inventory   │   Phase 2: The Action
    │   NB07      │   ROP + EOQ + Safety Stock
    └──────┬──────┘
           ▼
    ┌─────────────┐
    │  Dashboard  │
    │   NB08      │   HTML Report + 7 PNG charts
    └─────────────┘
```

---

## 💰 Key Results

| Metric | Value |
|---|---|
| Hybrid Forecast MAPE | Better than naive Demand_Forecast baseline |
| Cost Saving vs Original Policy | Computed in NB07 |
| Stockout Day Reduction | Computed in NB07 |
| Service Level Target | 95% (Z = 1.645) |
| Models Compared | 7 total (Baseline + LSTM + XGBoost + 4 Hybrid strategies) |

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-teal)
![Pandas](https://img.shields.io/badge/Pandas-2.2-purple)

---

*Last updated: Notebook 06 complete · Notebooks 07–08 in progress*
