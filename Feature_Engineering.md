# Feature Engineering

All feature engineering happens in **Notebook 03**. Raw 15 columns → ~66 model-ready features.

---

## ⚠️ Two Critical Rules

**Rule 1 — No Leakage**
All rolling and lag features use `.shift(1)` so today's value is never visible in today's feature.
```python
# ✅ Correct — shift prevents same-day leakage
df.groupby(GROUP_KEYS)['Units_Sold']
  .transform(lambda x: x.shift(1).rolling(7).mean())

# ❌ Wrong — today's sales visible in today's rolling mean
df.groupby(GROUP_KEYS)['Units_Sold']
  .transform(lambda x: x.rolling(7).mean())
```

**Rule 2 — Per-Group Computation**
All lag/rolling features are computed per `GROUP_KEYS = ['SKU_ID', 'Warehouse_ID']`. This prevents SKU_1's sales history bleeding into SKU_2's features.

---

## 📐 Feature Groups

### ⏰ Time Features (19 features)

| Feature | Description |
|---|---|
| `Year` | Calendar year |
| `Month` | Month number (1–12) |
| `Day` | Day of month |
| `DayOfWeek` | 0=Monday … 6=Sunday |
| `Quarter` | Q1–Q4 |
| `WeekOfYear` | ISO week number |
| `IsWeekend` | 1 if Saturday or Sunday |
| `IsMonthEnd` | 1 if last day of month |
| `IsQuarterEnd` | 1 if last day of quarter |
| `Month_sin` / `Month_cos` | Cyclic encoding of Month |
| `DayOfWeek_sin` / `DayOfWeek_cos` | Cyclic encoding of DayOfWeek |
| `DayOfYear_sin` / `DayOfYear_cos` | Cyclic encoding of day 1–365 |
| `WeekOfYear_sin` / `WeekOfYear_cos` | Cyclic encoding of week 1–52 |

> **Why cyclic encoding?** Without it, the model treats December (12) and January (1) as far apart. With sin/cos encoding, they're close — correctly capturing year-wrap seasonality.

---

### 🔁 Lag Features (13 features)

| Feature | Description |
|---|---|
| `Units_Sold_Lag_1` | Units sold yesterday |
| `Units_Sold_Lag_2` | Units sold 2 days ago |
| `Units_Sold_Lag_3` | Units sold 3 days ago |
| `Units_Sold_Lag_7` | Units sold same day last week |
| `Units_Sold_Lag_14` | Units sold 2 weeks ago |
| `Units_Sold_Lag_21` | Units sold 3 weeks ago |
| `Units_Sold_Lag_28` | Units sold 4 weeks ago |
| `Units_Sold_Lag_30` | Units sold 30 days ago |
| `Inventory_Lag_1` | Inventory level yesterday |
| `Inventory_Lag_7` | Inventory level last week |
| `Promo_Lag_1` | Was there a promotion yesterday? |
| `Promo_Lag_3` | Was there a promotion 3 days ago? |
| `Promo_Lag_7` | Was there a promotion last week? |

> **Why promo lags?** Demand doesn't snap back to normal immediately after a promotion ends. These lags capture the post-promotion demand hangover effect.

---

### 📊 Rolling Window Features (15 features)

| Feature | Window | Description |
|---|---|---|
| `Rolling_Mean_7d` | 7 days | Short-term demand average |
| `Rolling_Std_7d` | 7 days | Short-term demand volatility |
| `Rolling_Max_7d` | 7 days | Recent demand peak |
| `Rolling_Min_7d` | 7 days | Recent demand trough |
| `Rolling_Mean_14d` | 14 days | Medium-term demand average |
| `Rolling_Std_14d` | 14 days | Medium-term volatility |
| `Rolling_Mean_30d` | 30 days | Long-term demand average |
| `Rolling_Std_30d` | 30 days | Long-term volatility |
| `Rolling_Max_30d` | 30 days | Long-term demand peak |
| `Rolling_Min_30d` | 30 days | Long-term demand trough |
| `EWMA_7d` | 7 days | Exponentially weighted mean (more weight on recent days) |
| `EWMA_14d` | 14 days | Exponentially weighted mean |
| `Demand_Momentum` | — | `Rolling_Mean_7d / Rolling_Mean_30d` — is demand accelerating? |

---

### 🔗 Interaction Features (11 features)

| Feature | Formula | Description |
|---|---|---|
| `Profit_Margin` | `Unit_Price - Unit_Cost` | Absolute margin per unit |
| `Profit_Margin_Pct` | `(Price-Cost)/Price` | Margin as percentage |
| `Promo_x_RollingMean7` | `Promotion_Flag × Rolling_Mean_7d` | Promotion amplified by baseline demand |
| `Promo_x_Price` | `Promotion_Flag × Unit_Price` | Price during promotions |
| `LeadTime_x_ROP` | `Lead_Time × Reorder_Point` | Combined supply risk signal |
| `Inventory_Coverage_Days` | `Inventory / Avg_Daily_Demand` | Days until stockout at current rate |
| `Stock_Gap` | `Inventory - Reorder_Point` | Distance from reorder trigger |
| `Below_ROP_Flag` | `1 if Inventory ≤ ROP` | Binary reorder signal |
| `Forecast_Error` | `Units_Sold - Demand_Forecast` | How wrong the old forecast was |
| `Forecast_Error_Abs` | `|Forecast_Error|` | Absolute forecast error |
| `Recent_Promo_Window` | Rolling max of Promo_Lag over 3 days | Was there a promo in the last 3 days? |

> ⚠️ **Known bug:** `Recent_Promo_Window` throws `IntCastingNaNError` if `.fillna(0)` is missing before `.astype(int)`. See [[Notebook Pipeline]] for the fix.

---

### 🏭 Supplier/Inventory Features (4 features)

| Feature | Description |
|---|---|
| `Supplier_LeadTime_Std` | Std deviation of lead time for this supplier — measures reliability |
| `Inventory_Delta` | Change in inventory level vs yesterday |
| `Consec_Below_ROP` | Number of consecutive days inventory has been below ROP |
| `Order_Urgency` | Combined score of Consec_Below_ROP + Stock_Gap |

---

### 🔤 Encoded Categorical Features (4 features)

| Feature | Original Column | Encoder |
|---|---|---|
| `SKU_ID_Enc` | `SKU_ID` | LabelEncoder |
| `Warehouse_ID_Enc` | `Warehouse_ID` | LabelEncoder |
| `Supplier_ID_Enc` | `Supplier_ID` | LabelEncoder |
| `Region_Enc` | `Region` | LabelEncoder |

---

## 📦 Two Output Feature Sets

| File | Features | Used by |
|---|---|---|
| `features_xgboost.csv` | All ~66 features (flat matrix) | NB05 XGBoost |
| `features_lstm.csv` | 21 lean sequential features | NB04 LSTM |

**LSTM uses only:**
`Units_Sold`, `Inventory_Level`, `Lead_Time`, `Promotion_Flag`, `Stockout_Flag`, `Unit_Price`, `Unit_Cost`, `Demand_Forecast`, `Rolling_Mean_7d`, `Rolling_Mean_30d`, `EWMA_7d`, cyclic time features, `Demand_Momentum`, `Stock_Gap`, `Below_ROP_Flag`, `SKU_ID_Enc`, `Warehouse_ID_Enc`

The reasoning: LSTM learns temporal dependencies from raw sequences — it doesn't need every engineered feature. XGBoost needs explicit features because trees can't learn sequences.

---

## 📝 feature_registry.json

This file saves all feature lists at the end of NB03 so every downstream notebook uses identical inputs:

```json
{
  "xgboost_features": ["Year", "Month", ...],
  "lstm_features":    ["Units_Sold", "Inventory_Level", ...],
  "target":           "Units_Sold",
  "group_keys":       ["SKU_ID", "Warehouse_ID"]
}
```

Always load features from this file — never hardcode them.

---

*[← Back to Home](Home)*
|
*[→ Models](Models)*