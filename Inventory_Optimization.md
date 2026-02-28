# Inventory Optimization

Covered in **Notebook 07**. Takes the hybrid forecast and converts it into three actionable inventory policy parameters, then simulates all three policies to prove the business value.

---

## 🎯 The Goal

Replace the static, history-based `Reorder_Point` and `Order_Quantity` columns in the dataset with **dynamic, forecast-driven** values that minimize total inventory cost.

---

## 📐 Three Parameters Computed

### 1. Safety Stock (SS)

Buffer inventory held to absorb demand variability and lead time variability.

**Formula:**
```
SS = Z × √(L × σ_d² + d² × σ_L²)
```

| Variable | Meaning |
|---|---|
| `Z` | Z-score for target service level (95% → 1.645) |
| `L` | Average supplier lead time (days) |
| `σ_d` | Standard deviation of daily demand |
| `d` | Average daily demand |
| `σ_L` | Standard deviation of lead time |

> **Why this formula and not the simpler one?**
> The simpler formula `Z × σ_d × √L` only accounts for demand variability.
> The full formula also accounts for lead time variability — a supplier that
> sometimes delivers in 5 days and sometimes in 12 days requires more buffer
> than one that always delivers in exactly 7 days.

**Service Level → Z-Score table:**

| Service Level | Z-Score |
|---|---|
| 90% | 1.282 |
| 95% | 1.645 |
| 99% | 2.326 |
| 99.9% | 3.090 |

---

### 2. Reorder Point (ROP)

The inventory level at which a new order should be placed. When `Inventory_Level ≤ ROP`, place an order immediately.

**Formula:**
```
ROP = (Avg Daily Demand × Avg Lead Time) + Safety Stock
```

**Three versions computed:**

| Version | Demand used | Safety Stock used |
|---|---|---|
| `ROP_Original` | Dataset's own Reorder_Point | — |
| `ROP_Baseline` | Naive Demand_Forecast mean | Simple SS formula |
| `ROP_Hybrid` | Hybrid model forecast mean | Full SS formula |

The hybrid version is smarter because it uses our more accurate forecast of future demand instead of historical averages.

---

### 3. Economic Order Quantity (EOQ)

The optimal order size that minimizes the sum of holding cost + ordering cost.

**Formula (Wilson formula):**
```
EOQ = √(2 × D × S / H)
```

| Variable | Meaning | Value used |
|---|---|---|
| `D` | Annual demand (units/year) | Scaled from training period |
| `S` | Ordering cost per order | $50 (fixed) |
| `H` | Holding cost per unit per year | `Unit_Cost × 25%` |

**Why 25% holding rate?** Industry standard for physical goods. Includes: warehouse space, insurance, obsolescence risk, opportunity cost of capital.

**The trade-off EOQ solves:**
- Order too frequently → high ordering cost (paying $50 many times)
- Order too rarely → high holding cost (storing many units for a long time)
- EOQ finds the quantity where these two costs are equal and minimized

---

## 🔄 Inventory Simulation

The simulation runs a day-by-day **(s, Q) policy** — also called a continuous review policy:
- **s** = reorder point (when to order)
- **Q** = order quantity (how much to order = EOQ)

### Simulation Logic

```
For each day in test period:
  1. Receive any pending orders arriving today
     (ordered Lead_Time days ago)
  2. Subtract actual Units_Sold from inventory
  3. If demand > available inventory:
     → record STOCKOUT, set inventory = 0
  4. If inventory ≤ ROP:
     → place order of EOQ units
     → schedule arrival for day + Lead_Time
  5. Record: inventory level, stockout flag, order placed
```

### Three Policies Simulated

| Policy | ROP used | EOQ used | Description |
|---|---|---|---|
| **Original** | Dataset's Reorder_Point | Dataset's Order_Quantity | Current state — our baseline |
| **Baseline** | ROP_Baseline | EOQ_Original | Naive forecast-driven policy |
| **Hybrid** | ROP_Hybrid | EOQ_Hybrid | Our ML forecast-driven policy |

All three run on the **same actual demand data** so results are directly comparable.

---

## 💰 Cost Model

Total inventory cost = sum of three cost components:

```
Total Cost = Holding Cost + Ordering Cost + Stockout Cost
```

| Cost Type | Formula | What it represents |
|---|---|---|
| **Holding Cost** | `Avg_Inventory × (Unit_Cost × 25%) / 365 × Days` | Cost of storing unsold inventory |
| **Ordering Cost** | `Number_of_Orders × $50` | Administrative cost per purchase order |
| **Stockout Cost** | `Stockout_Days × Avg_Daily_Demand × (Unit_Price - Unit_Cost)` | Lost profit margin during stockout events |

---

## 📊 Output Files

| File | Description |
|---|---|
| `inventory_policy.csv` | ROP, EOQ, Safety Stock per SKU×Warehouse (all 3 versions) |
| `simulation_results.csv` | Per-SKU cost breakdown for all 3 policies |
| `policy_comparison.csv` | Aggregate summary: total cost, stockout days, avg inventory |
| `business_value.json` | Headline KPIs: cost saving $, stockout reduction % |

---

## 📈 Business Value Report

Printed at end of NB07:

```
💰 BUSINESS VALUE REPORT
─────────────────────────────────────────
Original Policy Total Cost  : $X,XXX.XX
Baseline Policy Total Cost  : $X,XXX.XX
Hybrid Policy Total Cost    : $X,XXX.XX
─────────────────────────────────────────
Saving vs Original          : $X,XXX.XX  (+X.X%)

⚠️ STOCKOUT REDUCTION
Original Stockout Days  : X,XXX
Hybrid   Stockout Days  : X,XXX
Reduction               : XXX days  (XX.X%)

📈 INVENTORY EFFICIENCY
Avg Inventory (Original) : XX.X units
Avg Inventory (Hybrid)   : XX.X units
```

---

## 🔮 Future: Reinforcement Learning Agent

The current system uses rule-based formulas. The planned next step is a **Reinforcement Learning (RL) agent** that learns the optimal policy by interacting with a simulated supply chain environment:

- **State:** inventory level, forecast, lead time, days since last order
- **Action:** order quantity (continuous)
- **Reward:** negative total cost (holding + ordering + stockout)
- **Algorithm:** PPO or SAC

---

*[← Models](Models)*
|
*[→ API Usage](API_Usage)*