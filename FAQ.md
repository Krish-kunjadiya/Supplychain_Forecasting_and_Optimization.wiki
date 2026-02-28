# FAQ

Common questions, errors, and fixes encountered while running the project.

---

## ❓ General Questions

**Q: Do I need a GPU?**
No. All notebooks run on CPU. A GPU speeds up LSTM training (NB04) by 5–10x but is not required. Expect 20–40 minutes for LSTM training on CPU depending on your machine.

**Q: Can I use a different dataset?**
Yes, partially. The forecasting pipeline (NB01–06) is adaptable if you rename columns to match the expected schema. The inventory optimization (NB07) requires `Unit_Cost`, `Unit_Price`, `Supplier_Lead_Time_Days`, and `Reorder_Point` specifically. See the plug-and-play config section below.

**Q: Why is LSTM not better than XGBoost on my data?**
This is common. XGBoost often wins on feature-rich tabular data. LSTM wins on SKUs with strong temporal patterns and lower feature signal. The hybrid model beats both individually — that's the whole point.

**Q: Why chronological split and not random shuffle?**
Random shuffling causes data leakage. If tomorrow's data is in the training set, the model learns future information and produces unrealistically good metrics. Chronological split is the only correct approach for time-series evaluation.

---

## 🐛 Notebook Errors & Fixes

### NB03 — IntCastingNaNError on Recent_Promo_Window

**Error:**
```
IntCastingNaNError: Cannot convert non-finite values (NA or inf) to integer
```

**Fix:** Add `.fillna(0)` before `.astype(int)`:
```python
# ❌ Before fix
df['Recent_Promo_Window'] = df.groupby(GROUP_KEYS)['Promotion_Flag']\
    .transform(lambda x: x.rolling(3).max()).astype(int)

# ✅ After fix
df['Recent_Promo_Window'] = df.groupby(GROUP_KEYS)['Promotion_Flag']\
    .transform(lambda x: x.rolling(3).max()).fillna(0).astype(int)
```

---

### NB04 — MemoryError building LSTM sequences

**Error:**
```
MemoryError: Unable to allocate X GiB for array
```

**Fix:** Use float32 and tf.data generator:
```python
# Force float32 (halves memory vs float64)
X_train = X_train.astype(np.float32)
y_train = y_train.astype(np.float32)

# Use generator instead of loading all at once
train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train))
train_ds = train_ds.shuffle(10000).batch(64).prefetch(tf.data.AUTOTUNE)

model.fit(train_ds, validation_data=val_ds, ...)
```

---

### NB07 — AttributeError: Timestamp has no attribute astype

**Error:**
```
AttributeError: 'Timestamp' object has no attribute 'astype'
```

**Fix:** Replace `.astype("datetime64[D]")` with `.date()`:
```python
# ❌ Before fix
print(f'Training period: {unique_dates[0].astype("datetime64[D]")}')

# ✅ After fix
print(f'Training period: {pd.Timestamp(unique_dates[0]).date()}')
```

---

### NB04/NB05 — MAPE is very high (> 100%)

**Cause:** Some SKUs have very low actual demand (near 0) on certain days. MAPE = `|actual - pred| / actual` blows up when actual ≈ 0.

**Fix:** Clip the denominator when computing MAPE:
```python
def safe_mape(y_true, y_pred):
    denom = np.where(y_true == 0, 1, y_true)  # replace 0 with 1
    return np.mean(np.abs((y_true - y_pred) / denom)) * 100
```

---

### NB06 — Alignment error between LSTM and XGB predictions

**Error:** Different row counts in `lstm_test_predictions.csv` vs `xgb_test_predictions.csv`.

**Cause:** LSTM drops the first `LOOKBACK` rows per SKU because they don't have 30 days of history.

**Fix:** NB06 uses inner join on `(Date, SKU_ID, Warehouse_ID)` which handles this automatically:
```python
aligned = pd.merge(lstm_preds, xgb_preds,
                   on=['Date','SKU_ID','Warehouse_ID'],
                   how='inner')
```

---

### API — ModuleNotFoundError when starting

**Error:**
```
ModuleNotFoundError: No module named 'app'
```

**Fix:** Run from the `supply_chain_api/` directory, not from inside `app/`:
```bash
cd supply_chain_api   # ← must be here
python run.py         # ← then run this
```

---

### API — Model files not found at startup

**Error:**
```
⚠️  LSTM not loaded: [Errno 2] No such file or directory: 'lstm_final_model.keras'
```

**Fix:** Copy all model files to the same directory as `run.py`:
```bash
cp ../lstm_final_model.keras supply_chain_api/
cp ../lstm_scaler.pkl        supply_chain_api/
cp ../xgb_final_model.pkl    supply_chain_api/
# etc.
```

---

## 🔧 Plug-and-Play Config (Different Dataset)

To use a different dataset, add this config block at the top of NB01:

```python
# ── CONFIG ── fill this in for your dataset
DATA_PATH = 'your_dataset.csv'

COLUMN_MAP = {
    'your_date_col'     : 'Date',
    'your_product_col'  : 'SKU_ID',
    'your_warehouse_col': 'Warehouse_ID',
    'your_supplier_col' : 'Supplier_ID',
    'your_region_col'   : 'Region',
    'your_sales_col'    : 'Units_Sold',
    'your_inventory_col': 'Inventory_Level',
    'your_leadtime_col' : 'Supplier_Lead_Time_Days',
    'your_rop_col'      : 'Reorder_Point',
    'your_oq_col'       : 'Order_Quantity',
    'your_cost_col'     : 'Unit_Cost',
    'your_price_col'    : 'Unit_Price',
    'your_promo_col'    : 'Promotion_Flag',
    'your_stockout_col' : 'Stockout_Flag',
    'your_forecast_col' : 'Demand_Forecast',
}

df = pd.read_csv(DATA_PATH, parse_dates=['your_date_col'])
df = df.rename(columns=COLUMN_MAP)
```

Fill in the mapping once and all 8 notebooks work without further changes.

---

## 💬 Still stuck?

Open an issue on GitHub with:
1. Which notebook and which cell number
2. Full error traceback
3. Your Python version (`python --version`)
4. Your OS (Windows / Mac / Linux)

---

*[← Setup & Installation](Setup_&_Installation)*
|
*[→ Home](Home)*