# Antigravity prompts – EngineGuard AI

IMPORTANT: Build the UI around the existing Python ML backend. Do not invent model metrics, predictions, datasets or model files. Do not replace the trained estimator with mock predictions.

## Prompt 1 – Inspect project and plan
I am building an academic Machine Learning project named EngineGuard AI: Predictive Maintenance System Using Machine Learning for Aircraft Engine Degradation and Remaining Useful Life (RUL) Estimation.

Inspect the existing VS Code project before changing anything. The ML backend is Python + scikit-learn, the model is saved at models/engineguard_model.joblib, and metadata is at models/metadata.json. The dataset is NASA C-MAPSS FD001. The existing Streamlit entry point should be app.py.

First, explain the existing folder structure and identify missing files or dependencies. Then propose a short implementation plan. Do not delete or overwrite the ML training pipeline. Do not create fake metrics or hardcoded predictions. Wait for my approval before major changes.

## Prompt 2 – Build premium Streamlit UI
Build a polished, responsive, professional Streamlit web application for EngineGuard AI using the existing Python backend.

Design direction:
- premium aerospace/industrial analytics dashboard
- dark navy background, restrained cyan/blue accents, readable typography
- clean cards, clear spacing, consistent sidebar navigation
- desktop-first but usable on laptop screens
- use Plotly for interactive charts

Pages:
1. Overview: project purpose, dataset summary, trained model name, actual test MAE/RMSE/R² read from models/metadata.json.
2. RUL Prediction: allow the user to select an engine from test_FD001.txt, use its final observed row, call the real saved model, display predicted RUL, benchmark RUL for this labelled test demonstration, absolute error, and a clearly labelled illustrative status band.
3. Sensor Explorer: choose engine ID and sensor number; plot sensor value over cycle.
4. Model Performance: show validation comparison CSV, official test metrics, actual-versus-predicted plot and prediction table.
5. About: dataset, algorithms, limitations and references.

Technical rules:
- Load models/engineguard_model.joblib with joblib.
- Read metadata from models/metadata.json.
- Reuse src/data_loader.py and its FEATURES list.
- Never hardcode metric values.
- If model or dataset files are missing, show clear setup instructions.
- Keep all prediction logic in Python and call the actual estimator.
- Add error handling and avoid unnecessary repeated file reads with Streamlit caching.
- Keep the app runnable with `streamlit run app.py`.

Before editing, inspect the current code. Preserve working ML logic. After implementation, run the app or perform available static checks and report the exact commands and any issues.

## Prompt 3 – Improve prediction experience
Improve the RUL Prediction page. Add two modes:
A. Benchmark mode: select one of the FD001 test engines and predict from its final observed sensor row. Show benchmark RUL only as a comparison label, never as an input feature.
B. CSV inference mode: allow upload of a CSV containing the 26 original C-MAPSS columns in the documented order, or a CSV with matching named columns. Validate the schema, select the latest cycle per engine, call the saved model and let the user download predictions as CSV.

Do not accept unit_id as a model feature. The feature order must exactly match metadata.json. Validate missing values, numeric types and column count. Explain that CSV predictions are research estimates, not aviation safety advice.

## Prompt 4 – QA and final polish
Audit the whole EngineGuard AI project against these requirements:
- app runs using `streamlit run app.py`
- training runs using `python -m src.train`
- model loads from models/engineguard_model.joblib
- app uses the same feature order as training
- no mock predictions or fabricated metrics
- test benchmark labels are not used as model input
- missing data/model files show actionable errors
- all navigation pages work
- plots have titles and axis labels
- layout works on common laptop widths
- README has installation and run instructions

Fix bugs without changing the scientific evaluation protocol. Run checks and provide a concise completion report with files changed and commands tested.
