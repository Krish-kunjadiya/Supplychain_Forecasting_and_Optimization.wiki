# Setup & Installation

---

## 💻 System Requirements

| Requirement | Minimum | Recommended |
|---|---|---|
| Python | 3.9 | 3.10 |
| RAM | 8 GB | 16 GB |
| Storage | 2 GB | 5 GB |
| GPU | Not required | NVIDIA CUDA (speeds up LSTM training 5–10×) |

---

## ⚡ Quick Setup

```bash
# 1. Clone the repository
git clone https://github.com/Krish-kunjadiya/Supplychain_Forecasting_and_Optimization.git
cd Supplychain_Forecasting_and_Optimization

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place dataset
# Copy supply_chain_dataset1.csv into the project root

# 5. Launch Jupyter
jupyter notebook

# 6. Run notebooks in order: 01 → 02 → 03 → 04 → 05 → 06 → 07 → 08
```

---

## 📦 Dependencies

**Core ML:**
```
tensorflow==2.15.0
xgboost==2.0.3
scikit-learn==1.4.2
```

**Data:**
```
pandas==2.2.2
numpy==1.26.4
scipy==1.13.0
joblib==1.4.0
```

**Visualization:**
```
matplotlib==3.8.4
seaborn==0.13.2
```

**API:**
```
fastapi==0.111.0
uvicorn[standard]==0.29.0
pydantic==2.7.1
httpx==0.27.0
pytest==8.2.0
```

**Notebooks:**
```
jupyter==1.0.0
ipykernel==6.29.4
```

---

## 🔢 Running Order

Never run notebooks out of order — each reads from the previous notebook's output files.

```
01_data_validation.ipynb        → produces supply_chain_validated.csv
        ↓
02_eda.ipynb                    → produces supply_chain_eda_ready.csv
        ↓
03_feature_engineering.ipynb    → produces features_xgboost.csv
                                           features_lstm.csv
                                           feature_registry.json
        ↓
04_lstm_model.ipynb             → produces lstm_final_model.keras
                                           lstm_scaler.pkl
                                           lstm_test_predictions.csv
        ↓
05_xgboost_model.ipynb          → produces xgb_final_model.pkl
                                           xgb_test_predictions.csv
        ↓
06_hybrid_model.ipynb           → produces hybrid_predictions.csv
                                           hybrid_meta_model.pkl
        ↓
07_inventory_optimization.ipynb → produces inventory_policy.csv
                                           business_value.json
        ↓
08_results_dashboard.ipynb      → produces supply_chain_dashboard.html
```

---

## 🌐 Running the API

After completing at least Notebooks 03–06:

```bash
cd supply_chain_api

# Copy model files
cp ../lstm_final_model.keras    .
cp ../lstm_scaler.pkl           .
cp ../xgb_final_model.pkl       .
cp ../hybrid_meta_model.pkl     .
cp ../hybrid_meta_scaler.pkl    .
cp ../feature_registry.json     .
cp ../sku_dynamic_weights.csv   .

# Start API
python run.py

# Test it
python example_client.py
```

---

## 🐛 Common Installation Issues

**TensorFlow installation fails on Windows:**
```bash
# Use the CPU-only version if GPU setup is complex
pip install tensorflow-cpu==2.15.0
```

**`pip install` takes too long:**
```bash
# Use faster index
pip install -r requirements.txt -i https://pypi.org/simple/
```

**Jupyter kernel not found:**
```bash
python -m ipykernel install --user --name=venv
# Then in Jupyter: Kernel → Change Kernel → venv
```

**Out of memory during LSTM training:**
```python
# Add at top of NB04
import tensorflow as tf
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)
```

---

*[← File Reference](File_Reference)* | *[→ FAQ](FAQ)*
