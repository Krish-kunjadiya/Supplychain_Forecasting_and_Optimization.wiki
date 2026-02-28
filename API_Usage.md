# API Usage

The trained models are served via a **FastAPI** REST API in the `supply_chain_api/` folder. Start it once and call it from any language.

---

## 🚀 Starting the API

```bash
cd supply_chain_api

# Place model files here first:
# lstm_final_model.keras, lstm_scaler.pkl
# xgb_final_model.pkl
# hybrid_meta_model.pkl, hybrid_meta_scaler.pkl
# feature_registry.json

# Install dependencies
pip install -r requirements.txt

# Start (development)
python run.py --reload

# Start (production)
python run.py --workers 4
```

API runs at `http://localhost:8000`
Docs at `http://localhost:8000/docs` (interactive Swagger UI)

---

## 📡 Endpoints Overview

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API info |
| GET | `/health` | Health check + model status |
| GET | `/models/info` | Loaded model metadata |
| GET | `/predict/features` | Get required feature lists |
| POST | `/predict/single` | Forecast one SKU |
| POST | `/batch/forecast` | Forecast up to 500 SKUs |
| POST | `/inventory/policy` | Calculate ROP + EOQ + Safety Stock |

---

## 🔮 POST /predict/single

Forecast next-day `Units_Sold` for one SKU × Warehouse.

**Request:**
```json
{
  "sku_id"         : "SKU_42",
  "warehouse_id"   : "WH_3",
  "xgb_features"   : [1.2, 0.5, 3.0, ...],
  "lstm_sequence"  : [[...30 rows × 21 features...]],
  "blend_strategy" : "meta"
}
```

**blend_strategy options:**

| Value | Method | When to use |
|---|---|---|
| `meta` | Ridge meta-learner | Default — most accurate |
| `dynamic` | Per-SKU inverse-MAE weights | When SKU has history in training data |
| `simple` | 50/50 average | Quick baseline |
| `weighted` | Fixed grid-searched weights | When meta-learner unavailable |

> **Note:** `lstm_sequence` is optional. If omitted, only XGBoost runs and `hybrid_pred = xgb_pred`.

**Response:**
```json
{
  "sku_id"          : "SKU_42",
  "warehouse_id"    : "WH_3",
  "xgb_pred"        : 44.2100,
  "lstm_pred"       : 47.8300,
  "hybrid_pred"     : 45.6420,
  "blend_strategy"  : "meta",
  "confidence_note" : "Hybrid blend via Ridge meta-learner."
}
```

---

## 📦 POST /batch/forecast

Send up to **500 SKUs** in one call. Each processed independently — one failure doesn't break the rest.

**Request:**
```json
{
  "requests": [
    {
      "sku_id": "SKU_1", "warehouse_id": "WH_1",
      "xgb_features": [...], "blend_strategy": "meta"
    },
    {
      "sku_id": "SKU_2", "warehouse_id": "WH_2",
      "xgb_features": [...], "lstm_sequence": [...]
    }
  ]
}
```

**Response:**
```json
{
  "total_requested": 2,
  "total_succeeded": 2,
  "total_failed"   : 0,
  "results": [
    { "sku_id": "SKU_1", "hybrid_pred": 45.2, "error": null },
    { "sku_id": "SKU_2", "hybrid_pred": 31.7, "error": null }
  ]
}
```

---

## 🏭 POST /inventory/policy

Feed `hybrid_pred` from `/predict/single` directly into this endpoint.

**Request:**
```json
{
  "sku_id"            : "SKU_42",
  "warehouse_id"      : "WH_3",
  "hybrid_pred"       : 45.64,
  "avg_daily_demand"  : 42.0,
  "std_daily_demand"  : 8.5,
  "avg_lead_time"     : 7.0,
  "std_lead_time"     : 1.5,
  "unit_cost"         : 25.0,
  "unit_price"        : 60.0,
  "ordering_cost"     : 50.0,
  "holding_rate"      : 0.25,
  "service_level"     : 0.95
}
```

**Response:**
```json
{
  "safety_stock"   : 37.42,
  "reorder_point"  : 332.84,
  "eoq"            : 356.0,
  "z_score"        : 1.645,
  "interpretation" : {
    "safety_stock"         : "Keep 37 extra units as buffer.",
    "reorder_point"        : "Place order when inventory hits 333 units.",
    "eoq"                  : "Order 356 units per replenishment.",
    "annual_cost_estimate" : "Estimated annual cost: $2,231.00",
    "service_level"        : "At 95% service level, ~18 stockout days/year expected."
  }
}
```

---

## 🔑 Critical Rule — Feature Order

The feature vector order must **exactly match** `feature_registry.json`.

Always call `GET /predict/features` first to get the correct order:
```bash
curl http://localhost:8000/predict/features
```

Then build your `xgb_features` list in that exact column order from your engineered data.

---

## 🔄 Daily Production Workflow

```python
import requests

BASE = "http://localhost:8000"

# Step 1 — Get feature lists
features = requests.get(f"{BASE}/predict/features").json()
n_xgb    = features["xgb_features_count"]   # ~66
n_lstm   = features["lstm_features_count"]  # 21

# Step 2 — Load today's engineered data
# (from features_xgboost.csv and features_lstm.csv)
# Build your feature vectors here...

# Step 3 — Batch forecast all SKUs
batch_payload = {
    "requests": [
        {
            "sku_id"       : sku,
            "warehouse_id" : wh,
            "xgb_features" : xgb_row,       # today's XGB features
            "lstm_sequence": last_30_days,   # last 30 days of LSTM features
            "blend_strategy": "meta"
        }
        for sku, wh, xgb_row, last_30_days in your_data
    ]
}
forecasts = requests.post(f"{BASE}/batch/forecast", json=batch_payload).json()

# Step 4 — For each SKU near reorder, get inventory policy
for result in forecasts["results"]:
    inv = requests.post(f"{BASE}/inventory/policy", json={
        "sku_id"           : result["sku_id"],
        "warehouse_id"     : result["warehouse_id"],
        "hybrid_pred"      : result["hybrid_pred"],
        "avg_daily_demand" : historical_stats[result["sku_id"]]["mean"],
        "std_daily_demand" : historical_stats[result["sku_id"]]["std"],
        "avg_lead_time"    : lead_times[result["sku_id"]],
        "unit_cost"        : costs[result["sku_id"]],
        "unit_price"       : prices[result["sku_id"]],
    }).json()

    # If current inventory ≤ reorder_point → place purchase order
    if current_inventory[result["sku_id"]] <= inv["reorder_point"]:
        place_order(result["sku_id"], inv["eoq"])
```

---

## 🧪 Running Tests

```bash
cd supply_chain_api
pytest tests/ -v

# With coverage
pytest tests/ --cov=app --cov-report=term-missing
```

25+ tests cover all endpoints, edge cases, and the full end-to-end workflow.

---

*[← Inventory Optimization](Inventory_Optimization)*
|
*[→ File Reference](File_Reference)*