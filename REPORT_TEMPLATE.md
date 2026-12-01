# EngineGuard AI – Project Report Template

> Replace every bracketed placeholder with results from your actual experiment. Do not invent model scores.

## 1. Cover Page
- Project title: EngineGuard AI
- Subtitle: Predictive Maintenance Using Machine Learning for Aircraft Engine Degradation and RUL Estimation
- Student name: [Your name]
- Register number: [Your register number]
- Department / college: [Your department and college]
- Academic year: 2026
- Submission date: 25 November 2026

## 2. Abstract
This project develops EngineGuard AI, a machine-learning prototype for estimating the Remaining Useful Life (RUL) of simulated turbofan engines. The study uses the NASA C-MAPSS FD001 dataset, which contains engine operating cycles, operating settings and sensor measurements. The workflow includes data inspection, preprocessing, exploratory data analysis, RUL target construction, model training, model comparison and evaluation. Linear Regression, Random Forest Regression and HistGradientBoosting Regression are compared. The selected model is integrated into a Streamlit application that displays RUL estimates and sensor trends. The system is intended for academic predictive-maintenance research and is not an aviation-certified safety system.

## 3. Introduction
Explain predictive maintenance, unexpected downtime, sensor monitoring and RUL estimation.

## 4. Problem Statement
Unexpected equipment degradation can cause downtime and costly maintenance. The project investigates whether engine operating settings and sensor measurements can be used to estimate remaining useful life in the simulated C-MAPSS FD001 dataset.

## 5. Objectives
1. Inspect and understand the C-MAPSS FD001 dataset.
2. Clean and preprocess sensor records.
3. Construct an RUL regression target.
4. Perform EDA and visualize sensor behaviour.
5. Train and compare multiple regression algorithms.
6. Evaluate on held-out engines and the official test set.
7. Integrate the selected model into a functional Streamlit application.

## 6. Existing System
Describe conventional scheduled or reactive maintenance at a high level. Avoid unsupported claims about a specific airline or manufacturer.

## 7. Proposed System
Describe the data pipeline, ML model, evaluation and Streamlit interface.

## 8. Tools and Technologies
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Plotly, Joblib and Streamlit.

## 9. Dataset Description
Source: NASA C-MAPSS Turbofan Engine Degradation Simulation dataset, downloaded from Kaggle.
Subset: FD001.
Describe the 26 columns: engine ID, cycle, 3 operating settings and 21 sensors. FD001 has 100 training trajectories and 100 test trajectories.

## 10. Data Preprocessing
Document:
- whitespace-delimited text parsing
- column naming
- missing-value and duplicate checks
- RUL calculation
- RUL cap of 125 cycles
- feature list and excluded engine ID
- engine-level validation split
- any additional preprocessing actually performed

## 11. Exploratory Data Analysis
Insert generated plots:
- engine lifetime distribution
- correlation heatmap
- selected sensor trend plot
Explain observations from your actual plots.

## 12. Algorithm Explanation
Explain Linear Regression, Random Forest Regressor and HistGradientBoosting Regressor. Explain why regression is appropriate for a continuous RUL target.

## 13. Model Training and Testing
Describe the GroupShuffleSplit validation strategy and the final refit on all training engines. Explain the official test protocol: one final observed row per test engine with labels from RUL_FD001.txt.

## 14. Model Evaluation and Results
Insert actual validation and official test MAE, RMSE and R² from `models/metadata.json`. Include the model-comparison CSV and actual-vs-predicted plot. Explain that target and predictions are capped at 125 cycles.

## 15. Application Development
Explain the Streamlit pages: Overview, RUL Prediction, Sensor Explorer, Model Performance and About. Insert screenshots.

## 16. Conclusion
Summarize what the model achieved using actual metrics. Mention limitations.

## 17. Future Scope
- evaluate FD002, FD003 and FD004
- time-window and sequence models such as LSTM
- uncertainty intervals
- model monitoring and drift checks
- validation on real, appropriately governed industrial data

## 18. References
1. A. Saxena, K. Goebel, D. Simon and N. Eklund, “Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,” Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), 2008.
2. NASA C-MAPSS Turbofan Engine Degradation Simulation dataset, NASA Prognostics Center of Excellence.
3. behrad3d, “NASA Turbofan Jet Engine Data Set,” Kaggle, https://www.kaggle.com/datasets/behrad3d/nasa-cmaps.
4. Scikit-learn documentation, https://scikit-learn.org/
5. Streamlit documentation, https://docs.streamlit.io/
