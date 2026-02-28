# File Reference

Every file generated across all 8 notebooks. Total: **35 output files**.

---

## 📓 Notebook 01 — Data Validation

| File | Description |
|---|---|
| `supply_chain_validated.csv` | Cleaned dataset after schema checks, null handling, duplicate removal |

---

## 📓 Notebook 02 — EDA

| File | Description |
|---|---|
| `supply_chain_eda_ready.csv` | Validated dataset with added time helper columns |

---

## 📓 Notebook 03 — Feature Engineering

| File | Description |
|---|---|
| `features_xgboost.csv` | Full ~66-feature flat matrix — input to XGBoost |
| `features_lstm.csv` | 21-feature sequential dataset — input to LSTM |
| `feature_registry.json` | Saved feature lists + target + group keys for reproducibility |

---

## 📓 Notebook 04 — LSTM Model ✅

| File | Description |
|---|---|
| `lstm_scaler.pkl` | MinMaxScaler fitted on training data only |
| `lstm_best_model.keras` | Best epoch model saved by ModelCheckpoint callback |
| `lstm_final_model.keras` | Final trained LSTM model (use this for inference) |
| `lstm_test_predictions.csv` | Columns: Date, SKU_ID, Warehouse_ID, Units_Sold, LSTM_Pred |
| `lstm_metrics.json` | MAE, RMSE, MAPE, R² on test set |
| `lstm_sku_performance.csv` | Per-SKU×Warehouse MAPE, MAE, RMSE |

---

## 📓 Notebook 05 — XGBoost Model ✅

| File | Description |
|---|---|
| `xgb_final_model.pkl` | Tuned XGBoost model |
| `xgb_test_predictions.csv` | Columns: Date, SKU_ID, Warehouse_ID, Units_Sold, XGB_Pred |
| `xgb_metrics.json` | MAE, RMSE, MAPE, R² on test set |
| `xgb_feature_importance.csv` | Gain-based feature importance for all ~66 features |
| `xgb_permutation_importance.csv` | Permutation importance (most reliable method) |
| `xgb_best_params.json` | Best hyperparameters from RandomizedSearchCV |
| `xgb_sku_performance.csv` | Per-SKU×Warehouse MAPE, MAE, RMSE |

---

## 📓 Notebook 06 — Hybrid Model ✅

| File | Description |
|---|---|
| `hybrid_predictions.csv` | All strategy predictions per Date×SKU×WH: LSTM_Pred, XGB_Pred, Hybrid_Simple, Hybrid_Weighted, Hybrid_Dynamic, Hybrid_Meta, Hybrid_Pred, Demand_Forecast |
| `hybrid_metrics.json` | Best strategy name + MAE/RMSE/MAPE/R² + best blend weights |
| `all_model_comparison.csv` | 7 models × 4 metrics full comparison table |
| `sku_dynamic_weights.csv` | Per-SKU w_LSTM and w_XGB inverse-MAE weights |
| `hybrid_meta_model.pkl` | Trained Ridge meta-learner model |
| `hybrid_meta_scaler.pkl` | StandardScaler for meta-learner inputs |

---

## 📓 Notebook 07 — Inventory Optimization 🔄

| File | Description |
|---|---|
| `inventory_policy.csv` | ROP, EOQ, Safety Stock per SKU×Warehouse (Original, Baseline, Hybrid versions) |
| `simulation_results.csv` | Per-SKU cost breakdown (Holding, Ordering, Stockout) for all 3 policies |
| `policy_comparison.csv` | Aggregate 3-policy summary: total cost, stockout days, avg inventory |
| `business_value.json` | Headline KPIs: cost saving $, % saving, stockout day reduction |

---

## 📓 Notebook 08 — Results Dashboard 🔄

| File | Description |
|---|---|
| `supply_chain_dashboard.html` | Self-contained shareable HTML report with all charts embedded |
| `dashboard_kpi.png` | Dark-theme executive KPI card (6 metrics) |
| `dashboard_model_comparison.png` | All 7 models × 4 metrics bar chart |
| `dashboard_hybrid_deepdive.png` | Hybrid forecast timeline, scatter, error over time, residual KDE |
| `dashboard_inventory_impact.png` | Cost breakdown, stockout days, avg inventory by policy |
| `dashboard_waterfall.png` | Business value waterfall chart |
| `dashboard_sku_winners.png` | LSTM vs XGBoost per-SKU winner analysis |
| `dashboard_architecture.png` | System architecture flow diagram |

---

## 🌐 API Files (`supply_chain_api/`)

| File | Description |
|---|---|
| `app/main.py` | FastAPI app entry point |
| `app/services/model_service.py` | Loads all model files at startup |
| `app/models/schemas.py` | Pydantic request/response schemas |
| `app/routers/predict.py` | `POST /predict/single` |
| `app/routers/batch.py` | `POST /batch/forecast` |
| `app/routers/inventory.py` | `POST /inventory/policy` |
| `app/routers/health.py` | `GET /health`, `GET /models/info` |
| `tests/test_api.py` | 25+ pytest tests |
| `run.py` | One-click startup script |
| `example_client.py` | Full usage demo |
| `requirements.txt` | All dependencies |

---

## 🗂️ File Loading Reference

```python
import joblib
import json
from tensorflow.keras.models import load_model

# LSTM
lstm_model  = load_model('lstm_final_model.keras')
lstm_scaler = joblib.load('lstm_scaler.pkl')

# XGBoost
xgb_model   = joblib.load('xgb_final_model.pkl')

# Hybrid Meta-Learner
meta_model  = joblib.load('hybrid_meta_model.pkl')
meta_scaler = joblib.load('hybrid_meta_scaler.pkl')

# Feature lists (always load from registry — never hardcode)
with open('feature_registry.json') as f:
    registry = json.load(f)
LSTM_FEATURES = registry['lstm_features']
XGB_FEATURES  = registry['xgboost_features']
```

---

*[← API Usage](API_Usage)*
|
*[→ Setup & Installation](Setup_and_Installation)*