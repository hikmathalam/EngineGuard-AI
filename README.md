# EngineGuard AI

**Predictive Maintenance System Using Machine Learning for Aircraft Engine Degradation and Remaining Useful Life (RUL) Estimation.**

EngineGuard AI estimates the Remaining Useful Life (RUL) of simulated turbofan engines using multivariate operational and sensor telemetry from the NASA C-MAPSS (FD001) dataset. It combines a reproducible Scikit-learn training pipeline (`HistGradientBoostingRegressor`) with an interactive dark-themed Streamlit & Plotly analytics dashboard.

---

## 1. Project Structure

```text
EngineGuard-AI/                  # Git repository & Streamlit Cloud root
├── .streamlit/
│   └── config.toml              # Dark aerospace theme & deployment settings
├── data/
│   └── raw/
│       ├── train_FD001.txt      # 100 training engine trajectories (20,631 rows)
│       ├── test_FD001.txt       # 100 test engine trajectories (13,096 rows)
│       └── RUL_FD001.txt        # Official test ground-truth RUL labels (100 rows)
├── models/
│   ├── engineguard_model.joblib # Serialized scikit-learn Pipeline (~0.41 MB)
│   └── metadata.json            # Feature order, RUL cap, and verified metrics
├── outputs/
│   ├── plots/                   # EDA visualizations
│   └── reports/                 # Validation comparison & official test predictions
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Cross-platform data loader & RUL labeling
│   ├── train.py                 # Model comparison, selection & serialization
│   └── predict.py               # Inference, CSV schema validation & health banding
├── app.py                       # Streamlit dashboard entry point
├── requirements.txt             # Pinned Python dependencies matching training env
├── .gitignore                   # Excludes venv, caches, credentials & secrets
└── README.md
```

---

## 2. Dataset

Source: **NASA Turbofan Jet Engine Data Set (C-MAPSS)** on Kaggle:  
https://www.kaggle.com/datasets/behrad3d/nasa-cmaps

The FD001 subset is stored under `data/raw/`:
- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

Each row contains 26 space-delimited columns: `unit_id`, `cycle`, 3 operational settings (`setting_1`–`setting_3`), and 21 sensor measurements (`sensor_1`–`sensor_21`).

---

## 3. Local Installation

Python **3.11 – 3.13** is supported (tested on Python 3.13.1).

### Windows PowerShell

```powershell
cd EngineGuard-AI
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks script activation, use Command Prompt:

```cmd
venv\Scripts\activate.bat
```

### Linux / macOS

```bash
cd EngineGuard-AI
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Model Training & Evaluation

To reproduce training from the `EngineGuard-AI` directory:

```bash
python -m src.train
```

The training pipeline (`src/train.py`):
1. Loads the FD001 data using cross-platform relative paths (`pathlib.Path`).
2. Computes training RUL and caps the target at `125` cycles.
3. Splits engines using `GroupShuffleSplit` (`unit_id` grouping) to prevent data leakage; validation scores evaluate the final observed cycle of each held-out engine.
4. Compares `LinearRegression`, `RandomForestRegressor`, and `HistGradientBoostingRegressor`.
5. Selects the best model by validation RMSE (`Hist Gradient Boosting`), refits on all 100 training engines, and evaluates the official test set against `RUL_FD001.txt`.
6. Saves artifacts to `models/` and evaluation reports/plots to `outputs/`.

---

## 5. Run the Streamlit Application Locally

From the `EngineGuard-AI` directory:

```bash
streamlit run app.py
```

### Application Pages
- **Overview Dashboard:** Project summary, dataset specs, workflow, and verified test KPIs loaded from `models/metadata.json`.
- **RUL Prediction:**
  - *Mode 1 (Benchmark Prediction):* Select any FD001 test engine (1–100), inspect its latest cycle snapshot, view predicted RUL vs. benchmark RUL, absolute error, Plotly gauge, and illustrative health band (`Normal`, `Warning`, `Critical`).
  - *Mode 2 (Custom CSV Prediction):* Upload 26-column C-MAPSS or named-column CSV telemetry files, validate schema, isolate the latest cycle per engine, run batch inference, and download results as CSV.
- **Sensor Explorer:** Interactive single-sensor time-series and normalized multi-sensor correlation views.
- **Model Performance:** Cross-model validation comparison table/bar chart, actual-vs-predicted parity scatter plot, residual histogram, and 100-engine predictions table.
- **About:** Objectives, dataset specifications, algorithms, tech stack, and academic limitations.

---

## 6. Deploying to GitHub & Free Streamlit Community Cloud

### Step 1: Push Repository to GitHub
Ensure `models/engineguard_model.joblib`, `models/metadata.json`, `data/raw/*.txt`, `outputs/`, `src/`, `app.py`, and `requirements.txt` are committed in the `EngineGuard-AI` repository (`.gitignore` is configured to keep these deployment assets tracked while excluding virtual environments, caches, and secrets).

### Step 2: Deploy on Streamlit Community Cloud
1. Go to [https://share.streamlit.io/](https://share.streamlit.io/) and sign in with your GitHub account.
2. Click **Create app** (or **New app**).
3. Configure deployment settings:
   - **Repository:** `<your-github-username>/EngineGuard-AI`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Open **Advanced settings** and select **Python 3.13** (matching the training environment in `requirements.txt`).
5. Click **Deploy**. Streamlit Community Cloud will install packages from `requirements.txt` and launch `app.py`.

> **Memory & Performance:** Model loading uses `@st.cache_resource` and datasets/reports use `@st.cache_data` with bounded entries (`max_entries`) to stay well within Streamlit Community Cloud's free-tier memory limits.

---

## 7. Methodology Notes & Academic Disclaimer

- Training RUL: `RUL = min(max_cycle_for_engine - current_cycle, 125)`.
- Test evaluation scores only the final observed cycle per test engine (`unit_id` is never used as a model input feature).
- **Academic Integrity & Limitations:** NASA C-MAPSS is simulated turbofan engine data. Predicted RUL values and health status bands are research estimates for academic evaluation only and are **not** aviation-certified safety or maintenance directives.
