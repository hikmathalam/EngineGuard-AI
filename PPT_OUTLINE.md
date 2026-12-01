# EngineGuard AI – 14-slide PPT outline

Use short bullets and screenshots. Replace placeholders with actual results.

1. **Title** – EngineGuard AI; student details; department; academic year.
2. **Introduction** – predictive maintenance; engine sensors; Remaining Useful Life.
3. **Problem Statement** – estimate RUL from engine operating and sensor data.
4. **Objectives** – dataset analysis, preprocessing, EDA, model comparison, app.
5. **Dataset** – NASA C-MAPSS FD001 from Kaggle; 100 train and 100 test engines; 3 settings and 21 sensors.
6. **Tools & Technologies** – Python, Pandas, NumPy, Scikit-learn, Plotly, Streamlit.
7. **Preprocessing** – parse 26 columns; inspect missing/duplicate records; calculate RUL; cap at 125; grouped validation.
8. **EDA** – engine lifetime distribution, sensor trends, correlation heatmap; explain actual observations.
9. **Algorithms** – Linear Regression, Random Forest Regressor, HistGradientBoosting Regressor.
10. **Training & Testing** – group split by engine ID; select by validation RMSE; refit on all training engines; official test final-cycle evaluation.
11. **Evaluation** – actual MAE, RMSE and R²; model comparison; actual-vs-predicted chart.
12. **Application Screenshots** – overview, RUL prediction, sensor explorer, performance.
13. **Live Demonstration** – select engine ID, show predicted RUL, compare benchmark label, inspect sensor trend.
14. **Conclusion & Future Scope** – results, limitations of simulated data, future FD002–FD004 and sequence models.

## Suggested 60–90 second demo
1. Open Overview and explain the dataset.
2. Open RUL Prediction and select a test engine.
3. Explain predicted RUL versus benchmark RUL.
4. Open Sensor Explorer and show a sensor trend.
5. Open Model Performance and explain MAE, RMSE and R².
