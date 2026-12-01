# EngineGuard AI

Predictive Maintenance System Using Machine Learning for Aircraft Engine Degradation and Remaining Useful Life (RUL) Estimation.

## 1. Dataset

Download the NASA Turbofan Jet Engine Data Set from Kaggle:
https://www.kaggle.com/datasets/behrad3d/nasa-cmaps

Extract the archive and place these three FD001 files in `data/raw/`:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

The original C-MAPSS rows contain 26 columns: engine ID, cycle, 3 operating settings and 21 sensor measurements.

## 2. Environment

Python 3.11 or 3.12 is recommended.

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```cmd
venv\Scripts\activate.bat
```

## 3. Train and evaluate

Run from the project root:

```bash
python -m src.train
```

The script:
1. Loads FD001 data.
2. Calculates training RUL and caps the target at 125 cycles.
3. Splits by engine ID using GroupShuffleSplit to reduce engine-level leakage; validation scores use the final observed row of each held-out engine.
4. Compares Linear Regression, Random Forest and HistGradientBoosting.
5. Selects the model using validation RMSE.
6. Refits the selected model on all training engines.
7. Evaluates the official test set using one final observed row per test engine and `RUL_FD001.txt`.
8. Saves the model, metrics, predictions and EDA plots.

Outputs:
- `models/engineguard_model.joblib`
- `models/metadata.json`
- `outputs/reports/validation_model_comparison.csv`
- `outputs/reports/official_test_predictions.csv`
- `outputs/plots/*.png`

## 4. Run the application

From the `EngineGuard-AI` directory:

```bash
streamlit run app.py
```

Or from the workspace root:

```bash
streamlit run EngineGuard-AI/app.py
```

### Application Features:
- **Executive Overview:** Real-time KPI cards displaying genuine NASA C-MAPSS test metrics (MAE: 13.02, RMSE: 17.52, R²: 0.809) from `metadata.json`.
- **RUL Prediction (Dual Mode):**
  - *Mode A (FD001 Benchmark):* Interactive engine selector (1–100) evaluating final cycle sensor snapshots, comparing against official benchmark ground-truth labels with interactive gauge meters and health status classifications.
  - *Mode B (Batch CSV Inference):* Direct upload of custom 26-column or named-feature telemetry files. Automatically extracts the latest cycle per engine, predicts RUL, assigns health status (Critical/Warning/Nominal), and provides downloadable CSV reports.
- **Sensor Telemetry Explorer:** Interactive time-series trends across operating cycles for all 21 sensors and multi-sensor normalized correlation views.
- **Model Performance & Verification:** Cross-algorithm hold-out validation comparison, actual vs. predicted scatter plots, and residual error distributions.
- **Technical Reference:** Comprehensive thermodynamic sensor descriptions and academic references.

## 5. Important methodology notes

- `RUL = max_cycle_for_engine - current_cycle` for training trajectories.
- Test trajectories stop before failure. The official RUL file gives the number of cycles remaining after each test engine's final observed cycle.
- For each test row: `RUL = last_observed_test_cycle - current_cycle + official_final_RUL`.
- This starter uses a capped RUL target of 125 cycles.
- Validation split is grouped by engine ID; do not randomly split individual rows.
- Official test evaluation uses only the final observed row for each test engine.
- The health bands in the UI are illustrative application categories, not aviation safety thresholds.

## 6. Academic integrity and limitations

C-MAPSS is simulated turbofan engine data. It is appropriate for an academic predictive-maintenance experiment, but it does not establish real-world aircraft safety or maintenance readiness. Cite the original NASA C-MAPSS dataset and the Kaggle download page in your report.
