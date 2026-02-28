# Project Overview

## 🎯 The Problem — Supply Chain Paradox

Every supply chain manager faces the same impossible tension:

| Problem | Cause | Business Impact |
|---|---|---|
| **Overstock** | Ordered too much | Holding costs, tied-up capital, waste, obsolescence |
| **Stockout** | Ordered too little | Lost revenue, customer dissatisfaction, emergency orders |

The naive solution — *just order more* — solves stockouts but creates overstock. The **real solution** is to predict demand accurately, then compute policy parameters dynamically from that forecast.

---

## 💡 Our Solution

A **two-phase ML system** that:

**Phase 1 — The Brain (Demand Forecasting)**
Predicts `Units_Sold` per SKU per Warehouse per day using a Hybrid LSTM + XGBoost ensemble.

- **LSTM** learns temporal patterns: seasonality, trends, momentum in the 30-day history window
- **XGBoost** learns feature-driven patterns: promotions, pricing, lead times, calendar effects
- **4 blend strategies** combine both into a single superior forecast

**Phase 2 — The Action (Inventory Optimization)**
Uses the forecast to compute three dynamic policy parameters:
- **Safety Stock** — how much buffer to hold against variability
- **Reorder Point (ROP)** — when to place a new order
- **Economic Order Quantity (EOQ)** — how much to order each time

---

## 📊 Dataset Summary

| Property | Value |
|---|---|
| Rows | ~90,000 |
| Columns | 15 original + ~70 engineered |
| Granularity | Daily per SKU × Warehouse |
| Time span | 1 full year |
| Split | 70% Train / 15% Val / 15% Test (chronological) |

---

## 🗂️ Repository Structure

```
Supplychain_Forecasting_and_Optimization/
│
├── 01_data_validation.ipynb
├── 02_eda.ipynb
├── 03_feature_engineering.ipynb
├── 04_lstm_model.ipynb
├── 05_xgboost_model.ipynb
├── 06_hybrid_model.ipynb
├── 07_inventory_optimization.ipynb   ← in progress
├── 08_results_dashboard.ipynb        ← in progress
│
├── supply_chain_api/                 ← FastAPI production API
│   ├── app/
│   │   ├── main.py
│   │   ├── routers/
│   │   ├── services/
│   │   └── models/
│   ├── tests/
│   ├── run.py
│   └── example_client.py
│
├── supply_chain_dataset1.csv         ← raw input
├── requirements.txt
└── README.md
```

---

## 🎓 Academic Context

This project also covers Software Engineering estimation:
- **Function Point (FP) Analysis** — UFP=127, AFP=128, VAF=1.01
- **COCOMO Model** — 17.14 person-months, 7.5 months duration, 2-person team
- **Project Management** — 8 sprints, MS Project Gantt chart, JIRA backlog

---

## 🔮 Future Scope

- **Reinforcement Learning** agent to replace rule-based ROP/EOQ
- **Transformer-based** forecasting (Temporal Fusion Transformer)
- **Probabilistic forecasting** — predict demand distribution, not just point estimate
- **Live API deployment** with real ERP/WMS integration
- **Streamlit dashboard** fed by the FastAPI

---


*[<-Back to Home](Home)*