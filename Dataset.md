# Dataset

## 📦 Source

Simulated supply chain dataset designed for ML research. Contains daily transactional records for multiple SKUs across multiple warehouses.

---

## 📐 Dimensions

| Property | Value |
|---|---|
| Total rows | ~90,000 |
| Total columns | 15 |
| Time span | 1 full year |
| Granularity | 1 row = 1 SKU × 1 Warehouse × 1 Day |

---

## 🔑 What is a SKU?

**SKU = Stock Keeping Unit** — a unique identifier for a specific product variant.

Every distinct product gets its own SKU code. Even tiny differences (size, color, packaging) create a new SKU. In this dataset, `SKU_1`, `SKU_2` etc. represent different products sold across warehouses.

---

## 📋 Complete Column Reference

### 🔑 Identifier Columns

| Column | Type | Description |
|---|---|---|
| `Date` | datetime | Daily timestamp — the time axis of the problem |
| `SKU_ID` | string | Unique product identifier |
| `Warehouse_ID` | string | Physical warehouse location |
| `Supplier_ID` | string | Links SKU to its supplier |
| `Region` | string | Geographic region served (North/South/East/West) |

### 🎯 Target Variable

| Column | Type | Description |
|---|---|---|
| `Units_Sold` | integer | **Daily units sold ← this is what we predict** |

### 📦 Inventory Columns

| Column | Type | Description |
|---|---|---|
| `Inventory_Level` | integer | Units on hand at end of day |
| `Supplier_Lead_Time_Days` | integer | Days from order to delivery |
| `Reorder_Point` | integer | Inventory level that triggers a new order (static — we replace this dynamically) |
| `Order_Quantity` | integer | Units ordered from supplier that day (we replace with EOQ) |

### 💰 Financial Columns

| Column | Type | Description |
|---|---|---|
| `Unit_Cost` | float | Purchase cost per unit from supplier |
| `Unit_Price` | float | Selling price per unit to customer |

### 🚦 Flag Columns

| Column | Type | Values | Description |
|---|---|---|---|
| `Promotion_Flag` | binary | 0 or 1 | 1 = promotion active that day |
| `Stockout_Flag` | binary | 0 or 1 | 1 = ran out of stock |

### 📈 Forecast Column

| Column | Type | Description |
|---|---|---|
| `Demand_Forecast` | float | Pre-existing naive forecast — **our benchmark to beat** |

---

## 🔗 How Columns Connect

```
Supplier_ID + Lead_Time_Days  →  how long before ordered stock arrives
Units_Sold + Inventory_Level  →  are we running low?
Promotion_Flag + Unit_Price   →  why did demand spike?
Reorder_Point + Order_Quantity →  when and how much to reorder (old policy)
Demand_Forecast               →  old forecast — our baseline to compare against
Units_Sold                    →  our prediction target
```

---

## ✂️ Train / Val / Test Split

The dataset is split **chronologically** — no random shuffling ever occurs. This is critical to prevent future data leaking into training.

```
All dates sorted
       │
       ├── First 70%  → Training set
       ├── Next  15%  → Validation set
       └── Last  15%  → Test set
```

The exact cutoff dates depend on the date range in your specific dataset file.

---

## ⚠️ Key Data Quality Notes

From **Notebook 01 Validation**:
- Duplicates removed (same SKU × WH × Date)
- Negative `Units_Sold` clamped to 0
- Missing dates filled per group (forward-fill within SKU × WH)
- `Stockout_Flag` cross-validated against `Inventory_Level`
- `Unit_Price` confirmed always > `Unit_Cost` for all rows

---

## 📊 Key EDA Findings

From **Notebook 02 EDA**:
- Demand shows clear weekly seasonality (weekday vs weekend patterns)
- Promotions generate significant demand lift (Promotion_Flag = 1 → spike)
- Stockout rate varies significantly by Region
- Supplier lead time variance is a major driver of safety stock requirements
- `Demand_Forecast` column is the naive baseline — our models significantly improve on it

---

*[← Back to Home](Home)*
|
*[→ Feature_Engineering](Feature_Engineering)*