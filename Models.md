# Models

Three model types work together: LSTM, XGBoost, and a Hybrid ensemble that blends both.

---

## 🧠 LSTM Model (Notebook 04)

### Why LSTM?
LSTM (Long Short-Term Memory) is a type of Recurrent Neural Network designed specifically for sequential data. It learns **what patterns repeat over time** — weekly seasonality, monthly cycles, demand trends — by processing 30 days of history as a sequence before making each prediction.

### Architecture

```
Input: (batch, 30 days, 21 features)
        │
        ▼
Bidirectional(LSTM(128, return_sequences=True))
        │
        ▼
   Dropout(0.2)
        │
        ▼
 BatchNormalization
        │
        ▼
    LSTM(64)
        │
        ▼
   Dropout(0.2)
        │
        ▼
 BatchNormalization
        │
        ▼
  Dense(32, relu)
        │
        ▼
   Dropout(0.1)
        │
        ▼
  Dense(1, linear)   ← predicted Units_Sold
```

### Why Bidirectional?
A standard LSTM reads the sequence forward (day 1 → day 30). A Bidirectional LSTM reads both forward AND backward. For demand forecasting this means it can detect patterns like "demand always rises 3 days before a promotion" by seeing both the pre-promotion and promotion-day signals.

### Training Configuration

| Parameter | Value | Reason |
|---|---|---|
| Lookback window | 30 days | Captures monthly cycles |
| Batch size | 64 | Memory / speed balance |
| Max epochs | 100 | Early stopping prevents overfitting |
| Early stopping patience | 10 | Stop when val loss stalls for 10 epochs |
| Loss function | Huber | Robust to outlier demand spikes vs plain MSE |
| Optimizer | Adam | Adaptive learning rate |
| Learning rate | 0.001 | Standard Adam default |
| LR reduction patience | 5 | Halve LR when val loss stalls |
| LR reduction factor | 0.5 | Halve the learning rate |
| Scaler | MinMaxScaler | Fit on train only — no leakage |

### Key Files Produced

| File | Description |
|---|---|
| `lstm_final_model.keras` | Complete saved model (architecture + weights) |
| `lstm_best_model.keras` | Best checkpoint saved by ModelCheckpoint |
| `lstm_scaler.pkl` | MinMaxScaler — must use same scaler for inference |
| `lstm_test_predictions.csv` | Date / SKU / WH / Actual / LSTM_Pred |
| `lstm_metrics.json` | MAE, RMSE, MAPE, R² on test set |
| `lstm_sku_performance.csv` | Per-SKU MAPE breakdown |

### ⚠️ Memory Fix
If sequence building throws `MemoryError`, use:
```python
# Force float32 to halve memory usage
X_train = X_train.astype(np.float32)
y_train = y_train.astype(np.float32)

# Use tf.data generator instead of loading all sequences at once
dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
dataset = dataset.batch(64).prefetch(tf.data.AUTOTUNE)
model.fit(dataset, ...)
```

---

## 🌲 XGBoost Model (Notebook 05)

### Why XGBoost?
XGBoost (Extreme Gradient Boosting) is a tree-based model that excels at **feature-driven tabular prediction**. Unlike LSTM, it doesn't learn temporal patterns automatically — instead it learns explicit rules from the ~66 engineered features. It's particularly powerful at capturing promotion effects, pricing signals, and inventory state.

### Hyperparameter Tuning

```python
search_space = {
    'n_estimators'     : [100, 300, 500, 700, 1000],
    'max_depth'        : [3, 4, 5, 6, 7, 8],
    'learning_rate'    : [0.01, 0.05, 0.1, 0.15, 0.2],
    'subsample'        : [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree' : [0.6, 0.7, 0.8, 0.9, 1.0],
    'min_child_weight' : [1, 3, 5, 7],
    'gamma'            : [0, 0.1, 0.2, 0.3],
    'reg_alpha'        : [0, 0.01, 0.1, 1.0],
    'reg_lambda'       : [0.5, 1.0, 2.0, 5.0],
}

# TimeSeriesSplit — never shuffles, respects temporal order
cv = TimeSeriesSplit(n_splits=3)

search = RandomizedSearchCV(
    estimator   = XGBRegressor(objective='reg:squarederror'),
    param_distributions = search_space,
    n_iter      = 40,
    cv          = cv,
    scoring     = 'neg_mean_absolute_error',
    random_state= 42
)
```

### Why TimeSeriesSplit?
Standard K-Fold cross-validation shuffles data randomly — for time series this would let future data train the model and validate on the past. TimeSeriesSplit always trains on earlier data and validates on later data, matching real-world usage.

### Feature Importance — 3 Methods

| Method | Description | Best for |
|---|---|---|
| **Gain** | Average information gain per split | Understanding which features reduce prediction error most |
| **Weight** | Number of times feature used in splits | Understanding which features the model uses most often |
| **Permutation** | Shuffle feature → measure MAE increase | Most reliable, model-agnostic importance |

### Key Files Produced

| File | Description |
|---|---|
| `xgb_final_model.pkl` | Tuned XGBoost model |
| `xgb_test_predictions.csv` | Date / SKU / WH / Actual / XGB_Pred |
| `xgb_metrics.json` | MAE, RMSE, MAPE, R² |
| `xgb_feature_importance.csv` | Gain-based importance for all ~66 features |
| `xgb_permutation_importance.csv` | Permutation importance |
| `xgb_best_params.json` | Best hyperparameters from RandomizedSearchCV |
| `xgb_sku_performance.csv` | Per-SKU MAPE breakdown |

---

## 🔗 Hybrid Model (Notebook 06)

### Why Hybrid?
LSTM and XGBoost capture fundamentally different signals:
- **LSTM** is better at: high-volatility SKUs, strong seasonality, trend following
- **XGBoost** is better at: feature-driven spikes (promotions), pricing effects, stable SKUs

Blending them produces a forecast that's better than either model alone.

### Strategy 1 — Simple Average
```python
Hybrid = (LSTM_Pred + XGB_Pred) / 2
```
Baseline ensemble. No tuning. Used as the starting point to beat.

### Strategy 2 — Weighted Average
```python
# Grid search: try all w_lstm from 0.0 to 1.0 in steps of 0.05
# (21 combinations total)
best_w_lstm = None
best_mae    = float('inf')

for w in np.arange(0.0, 1.05, 0.05):
    pred = w * lstm_pred + (1-w) * xgb_pred
    mae  = mean_absolute_error(y_true, pred)
    if mae < best_mae:
        best_mae    = mae
        best_w_lstm = w
```
Finds the single optimal global weight split across all SKUs.

### Strategy 3 — Meta-Learner (Ridge Stacking)
```
Train period → fit LSTM + XGB
Test set split 50/50:
  → First half: train Ridge on [LSTM_pred, XGB_pred] → y_true
  → Second half: evaluate Ridge predictions

Ridge learns: "when should I trust LSTM more vs XGBoost?"
```
**Why Ridge not OLS?** L2 regularization prevents overfitting on just 2 input features.

### Strategy 4 — Dynamic Per-SKU Weights
```python
# For each SKU×Warehouse:
#   compute MAE for LSTM and XGB separately on meta-train
#   assign weight = 1/MAE (lower error → higher weight)
#   normalize so weights sum to 1

w_lstm = (1/mae_lstm) / (1/mae_lstm + 1/mae_xgb)
w_xgb  = (1/mae_xgb)  / (1/mae_lstm + 1/mae_xgb)
```
Result: volatile SKUs where LSTM excels get higher LSTM weight. Stable feature-driven SKUs get higher XGBoost weight.

### Best Strategy Selection

All 7 models ranked by each metric. Best overall = lowest average rank across MAE, RMSE, MAPE, R².

| Model | MAE rank | RMSE rank | MAPE rank | R² rank | Avg rank |
|---|---|---|---|---|---|
| Naive Baseline | 7 | 7 | 7 | 7 | 7.0 |
| LSTM | — | — | — | — | — |
| XGBoost | — | — | — | — | — |
| Simple Average | — | — | — | — | — |
| Weighted | — | — | — | — | — |
| Meta-Learner | — | — | — | — | — |
| Dynamic | — | — | — | — | — |

*Actual values computed at runtime — best strategy printed at end of NB06.*

### Key Files Produced

| File | Description |
|---|---|
| `hybrid_predictions.csv` | All 4 strategies + actual per Date×SKU×WH |
| `hybrid_metrics.json` | Best strategy metrics + blend weights |
| `all_model_comparison.csv` | 7 models × 4 metrics full table |
| `sku_dynamic_weights.csv` | Per-SKU w_LSTM / w_XGB |
| `hybrid_meta_model.pkl` | Trained Ridge meta-learner |
| `hybrid_meta_scaler.pkl` | StandardScaler for meta inputs |

---

## 📊 Evaluation Metrics

| Metric | Formula | Interpretation |
|---|---|---|
| **MAE** | `mean(|actual - pred|)` | Average absolute error in units |
| **RMSE** | `sqrt(mean((actual - pred)²))` | Penalizes large errors more than MAE |
| **MAPE** | `mean(|actual - pred| / actual) × 100` | Error as percentage — scale-independent |
| **R²** | `1 - SS_res/SS_tot` | 1.0 = perfect, 0.0 = same as mean, negative = worse than mean |

---

*[← Feature Engineering](Feature_Engineering)* | *[→ Inventory Optimization](Inventory_Optimization)*
