# Notebook Pipeline

All 8 notebooks run **sequentially**. Each reads from the output of the previous one. Never skip a notebook — downstream files won't exist.

---

## 📓 NB01 — Data Loading & Validation
**Input:** `supply_chain_dataset1.csv`
**Output:** `supply_chain_validated.csv`

**What it does:**
- Schema check: all 15 columns present with correct types
- Null value audit: counts and percentage per column
- Duplicate detection: SKU × Warehouse × Date combinations
- Business logic checks: Price > Cost, Lead Time > 0, Inventory ≥ 0
- Date continuity: detects gaps in the time series per group
- Stockout cross-validation: `Stockout_Flag` vs `Inventory_Level`

**Key output:**
```
✅ X rows validated
✅ No critical issues found
✅ Saved: supply_chain_validated.csv
```

---

## 📓 NB02 — Exploratory Data Analysis
**Input:** `supply_chain_validated.csv`
**Output:** `supply_chain_eda_ready.csv`

**What it does:**
- Demand distribution by SKU, Warehouse, Region
- Weekly and monthly seasonality plots
- Promotion lift analysis: Units_Sold with Promotion_Flag=1 vs 0
- Stockout rate by Region and Warehouse
- Lead time variability by Supplier
- Demand_Forecast vs Actual correlation (baseline benchmark)
- Correlation heatmap of all numeric columns
- Top/bottom performing SKUs by demand volume

**Key charts generated:**
- Daily demand time series (all SKUs aggregated)
- Promotion lift bar chart
- Stockout rate by region
- Demand distribution histogram
- Correlation heatmap

---

## 📓 NB03 — Feature Engineering
**Input:** `supply_chain_eda_ready.csv`
**Output:** `features_xgboost.csv`, `features_lstm.csv`, `feature_registry.json`

**What it does:**
- Time features (19): cyclic sin/cos encodings for Month, DOW, DayOfYear, WeekOfYear + flags
- Lag features (13): Units_Sold lags at 1,2,3,7,14,21,28,30 days per SKU×WH group
- Rolling window features (15): 7d/14d/30d mean/std/max/min + EWMA + Demand Momentum
- Interaction features (11): Profit margin, Promo×RollingMean, Stock Gap, Order Urgency
- Supplier/inventory features (4): Lead Time Std, Inventory Delta, Consecutive Below ROP
- Label encoding (4): SKU_ID, Warehouse_ID, Supplier_ID, Region

> ⚠️ **All rolling/lag features use `.shift(1)` to prevent data leakage**

> ⚠️ **All features computed per `GROUP_KEYS = ['SKU_ID', 'Warehouse_ID']`**

**Feature counts:**
| Set | Count | Used by |
|---|---|---|
| XGBoost features | ~66 | NB05 |
| LSTM features | 21 | NB04 |

---

## 📓 NB04 — LSTM Model ✅
**Input:** `features_lstm.csv`
**Outputs:** `lstm_final_model.keras`, `lstm_scaler.pkl`, `lstm_test_predictions.csv`, `lstm_metrics.json`, `lstm_sku_performance.csv`

**Architecture:**
```
Bidirectional(LSTM(128, return_sequences=True))
→ Dropout(0.2) → BatchNormalization
→ LSTM(64)
→ Dropout(0.2) → BatchNormalization
→ Dense(32, relu) → Dropout(0.1)
→ Dense(1, linear)
```

**Training config:**
| Parameter | Value |
|---|---|
| Lookback window | 30 days |
| Batch size | 64 |
| Max epochs | 100 |
| Early stopping patience | 10 |
| Loss function | Huber |
| Optimizer | Adam (lr=0.001) |
| Scaler | MinMaxScaler (fit on train only) |

**Known issue + fix:**
If you get `MemoryError` during sequence building, apply the float32 + tf.data generator fix from the repo.

---

## 📓 NB05 — XGBoost Model ✅
**Input:** `features_xgboost.csv`
**Outputs:** `xgb_final_model.pkl`, `xgb_test_predictions.csv`, `xgb_metrics.json`, `xgb_feature_importance.csv`, `xgb_permutation_importance.csv`, `xgb_best_params.json`, `xgb_sku_performance.csv`

**Training config:**
| Parameter | Value |
|---|---|
| Tuning method | RandomizedSearchCV |
| Iterations | 40 |
| CV strategy | TimeSeriesSplit (3 folds) |
| Early stopping | 20 rounds |
| Feature importance | Gain + Weight + Permutation (3 methods) |

**Hyperparameters searched:**
`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `gamma`, `reg_alpha`, `reg_lambda`

---

## 📓 NB06 — Hybrid Model ✅
**Inputs:** `lstm_test_predictions.csv` + `xgb_test_predictions.csv`
**Outputs:** `hybrid_predictions.csv`, `hybrid_metrics.json`, `all_model_comparison.csv`, `sku_dynamic_weights.csv`, `hybrid_meta_model.pkl`, `hybrid_meta_scaler.pkl`

**4 blend strategies:**

| Strategy | Method | Description |
|---|---|---|
| Simple Average | `(LSTM + XGB) / 2` | Baseline ensemble |
| Weighted Average | Grid search 21 combos | Best `w_lstm` + `w_xgb` by MAE |
| Meta-Learner | Ridge regression | Learns weights from LSTM+XGB predictions |
| Dynamic Per-SKU | Inverse-MAE weighting | Different weights per SKU×Warehouse |

**Best strategy auto-selected** by average rank across MAE, RMSE, MAPE, R².

---

## 📓 NB07 — Inventory Optimization 🔄
**Inputs:** `hybrid_predictions.csv` + `supply_chain_validated.csv`
**Outputs:** `inventory_policy.csv`, `simulation_results.csv`, `policy_comparison.csv`, `business_value.json`

*Coming soon — see [Inventory Optimization](Inventory Optimization) page*

---

## 📓 NB08 — Results Dashboard 🔄
**Inputs:** All outputs from NB01–07
**Outputs:** `supply_chain_dashboard.html` + 7 PNG charts

*Coming soon*

---

## ⚠️ Common Errors & Fixes

| Error | Notebook | Fix |
|---|---|---|
| `IntCastingNaNError` on `Recent_Promo_Window` | NB03 | Add `.fillna(0)` before `.astype(int)` |
| `MemoryError` building sequences | NB04 | Use float32 + tf.data generator fallback |
| `AttributeError: Timestamp has no .astype` | NB07 | Replace `.astype("datetime64[D]")` with `.date()` |

---

*[← Back to Home](Home)* | *[→ Feature Engineering](Feature_Engineering)*
