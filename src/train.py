from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import (
    ROOT, FEATURES, RUL_CAP, load_train, load_test, load_test_rul,
    add_train_rul, get_test_last_cycles
)

MODEL_DIR = ROOT / "models"
PLOT_DIR = ROOT / "outputs" / "plots"
REPORT_DIR = ROOT / "outputs" / "reports"
for folder in (MODEL_DIR, PLOT_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


def regression_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def make_models():
    return {
        "Linear Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=350,
                max_features=0.8,
                min_samples_leaf=2,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "Hist Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                learning_rate=0.07,
                max_iter=250,
                max_leaf_nodes=20,
                l2_regularization=1.0,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def save_eda(train_df):
    sns.set_theme()
    fig, ax = plt.subplots(figsize=(9, 5))
    train_df.groupby("unit_id")["cycle"].max().hist(bins=20, ax=ax)
    ax.set(title="Distribution of engine lifetimes", xlabel="Cycles until failure", ylabel="Number of engines")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "engine_lifetime_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 8))
    corr = train_df[FEATURES + ["RUL"]].corr(numeric_only=True)
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature and RUL correlation")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "correlation_heatmap.png", dpi=160)
    plt.close(fig)

    sample_unit = int(train_df["unit_id"].iloc[0])
    sample = train_df[train_df["unit_id"] == sample_unit]
    sensors = ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11"]
    fig, ax = plt.subplots(figsize=(11, 6))
    for sensor in sensors:
        ax.plot(sample["cycle"], sample[sensor], label=sensor)
    ax.set(title=f"Sensor trends for training engine {sample_unit}", xlabel="Cycle", ylabel="Sensor value")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "sample_sensor_trends.png", dpi=160)
    plt.close(fig)


def main():
    print("Loading FD001 files...")
    train_df = add_train_rul(load_train())
    test_df = load_test()
    final_rul = load_test_rul()

    print(f"Training rows: {len(train_df):,}; engines: {train_df.unit_id.nunique()}")
    print(f"Test rows: {len(test_df):,}; engines: {test_df.unit_id.nunique()}")
    print(f"Missing values in training data: {int(train_df.isna().sum().sum())}")
    print(f"Duplicate rows in training data: {int(train_df.duplicated().sum())}")

    # Group split prevents rows from the same engine appearing in both train and validation.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    fit_idx, val_idx = next(splitter.split(train_df[FEATURES], train_df["RUL"], groups=train_df["unit_id"]))
    X_fit, y_fit = train_df.iloc[fit_idx][FEATURES], train_df.iloc[fit_idx]["RUL"]
    # Match the official benchmark protocol: evaluate the final observed cycle
    # of each held-out validation engine, not every intermediate cycle.
    val_engines = (train_df.iloc[val_idx]
                   .sort_values(["unit_id", "cycle"])
                   .groupby("unit_id", as_index=False)
                   .tail(1))
    X_val, y_val = val_engines[FEATURES], val_engines["RUL"]

    validation_results = []
    fitted_models = {}
    for name, model in make_models().items():
        print(f"Training {name}...")
        model.fit(X_fit, y_fit)
        predictions = model.predict(X_val)
        metrics = regression_metrics(y_val, predictions)
        validation_results.append({"Model": name, **metrics})
        fitted_models[name] = model
        print(name, metrics)

    results_df = pd.DataFrame(validation_results).sort_values("RMSE")
    results_df.to_csv(REPORT_DIR / "validation_model_comparison.csv", index=False)
    best_name = results_df.iloc[0]["Model"]
    print(f"\nSelected using validation RMSE: {best_name}")

    # Refit selected model on all available training engines.
    final_model = make_models()[best_name]
    final_model.fit(train_df[FEATURES], train_df["RUL"])

    # Official test protocol: score one final observed row per held-out test engine.
    test_last = get_test_last_cycles(test_df, final_rul)
    y_test = test_last["RUL"].to_numpy()
    test_predictions = np.clip(final_model.predict(test_last[FEATURES]), 0, RUL_CAP)
    test_metrics = regression_metrics(y_test, test_predictions)

    joblib.dump(final_model, MODEL_DIR / "engineguard_model.joblib")
    metadata = {
        "model_name": best_name,
        "features": FEATURES,
        "rul_cap": RUL_CAP,
        "random_state": RANDOM_STATE,
        "validation_metrics": results_df.to_dict(orient="records"),
        "official_test_metrics": test_metrics,
        "test_protocol": "One final observed cycle per test engine; RUL labels from RUL_FD001.txt; target clipped at 125 cycles.",
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    pd.DataFrame({
        "unit_id": test_last["unit_id"].astype(int),
        "actual_RUL": y_test,
        "predicted_RUL": test_predictions,
        "absolute_error": np.abs(y_test - test_predictions),
    }).to_csv(REPORT_DIR / "official_test_predictions.csv", index=False)

    save_eda(train_df)

    print("\nOFFICIAL TEST METRICS (clipped RUL target)")
    print(json.dumps(test_metrics, indent=2))
    print(f"\nSaved model: {MODEL_DIR / 'engineguard_model.joblib'}")
    print(f"Saved metadata: {MODEL_DIR / 'metadata.json'}")
    print(f"Saved plots and reports under: {ROOT / 'outputs'}")


if __name__ == "__main__":
    main()
