from pathlib import Path
from typing import Dict, Any, Tuple, Optional, Union
import json
import joblib
import numpy as np
import pandas as pd

from src.data_loader import ROOT, FEATURES, COLUMNS, RUL_CAP

MODEL_PATH = ROOT / "models" / "engineguard_model.joblib"
METADATA_PATH = ROOT / "models" / "metadata.json"


def load_model(path: Optional[Path] = None):
    """Load the trained scikit-learn pipeline from disk."""
    target_path = path or MODEL_PATH
    if not target_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {target_path}. "
            "Please train the model first by running: python -m src.train"
        )
    return joblib.load(target_path)


def load_metadata(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load model and experiment metadata from disk."""
    target_path = path or METADATA_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Metadata file not found at {target_path}")
    return json.loads(target_path.read_text(encoding="utf-8"))


def classify_health(rul: float) -> Dict[str, str]:
    """
    Categorize an engine into an illustrative health band based on estimated RUL.
    
    Bands:
      - Critical: RUL <= 30 cycles (high degradation, prioritize inspection)
      - Warning:  30 < RUL <= 70 cycles (moderate degradation, increase monitoring)
      - Normal:   RUL > 70 cycles (stable operating envelope)
    """
    if rul <= 30.0:
        return {
            "category": "Critical",
            "color": "#ef4444",
            "action": "Prioritize immediate inspection and maintenance in this research scenario.",
            "badge": "CRITICAL RISK",
        }
    elif rul <= 70.0:
        return {
            "category": "Warning",
            "color": "#f59e0b",
            "action": "Increase monitoring frequency and schedule preventive inspection.",
            "badge": "WARNING",
        }
    else:
        return {
            "category": "Normal",
            "color": "#10b981",
            "action": "Nominal sensor signatures. Continue standard operational monitoring.",
            "badge": "NOMINAL",
        }


def predict_single(model, input_data: Union[pd.Series, pd.DataFrame, Dict[str, Any]]) -> float:
    """
    Generate an RUL prediction for a single sensor snapshot.
    
    Guarantees feature ordering strictly matches metadata.json and clips
    the resulting prediction to [0, RUL_CAP].
    """
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.Series):
        df = input_data.to_frame().T
    elif isinstance(input_data, pd.DataFrame):
        df = input_data.copy()
    else:
        raise TypeError(f"Unsupported input type: {type(input_data)}")

    missing_cols = [col for col in FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Input data is missing required feature(s): {missing_cols}")

    X = df[FEATURES].astype(float)
    raw_pred = float(model.predict(X)[0])
    return float(np.clip(raw_pred, 0, RUL_CAP))


def predict_batch(model, df: pd.DataFrame) -> np.ndarray:
    """
    Generate clipped RUL predictions for a batch DataFrame of feature rows.
    """
    missing_cols = [col for col in FEATURES if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Batch data is missing required feature(s): {missing_cols}")

    X = df[FEATURES].astype(float)
    raw_preds = model.predict(X)
    return np.clip(raw_preds, 0, RUL_CAP)


def parse_and_validate_csv(csv_source: Any) -> pd.DataFrame:
    """
    Parse an uploaded CSV or filepath.
    Accepts:
      1. Filepath, string of CSV content, BytesIO/StringIO buffer, or Streamlit UploadedFile.
      2. Standard 26-column format (whitespace or comma-delimited without header or with header).
      3. Named columns containing at least the 25 required features (and optionally unit_id).
    """
    import io

    if isinstance(csv_source, pd.DataFrame):
        df = csv_source.copy()
    else:
        # If it's a raw string containing newlines and not an existing path
        if isinstance(csv_source, str):
            is_file = False
            try:
                is_file = Path(csv_source).is_file()
            except Exception:
                is_file = False
            if not is_file and "\n" in csv_source:
                csv_source = io.StringIO(csv_source)
        elif isinstance(csv_source, bytes):
            csv_source = io.BytesIO(csv_source)

        # Read content or buffer
        try:
            df = pd.read_csv(csv_source)
            if df.empty:
                raise ValueError("The uploaded file contains no data rows.")
            if df.shape[1] == 1:
                # Likely whitespace-separated
                if hasattr(csv_source, "seek"):
                    csv_source.seek(0)
                df = pd.read_csv(csv_source, sep=r"\s+", header=None)
        except pd.errors.EmptyDataError:
            raise ValueError("The uploaded file is empty. Please upload a valid telemetry file.")
        except Exception as e:
            if "no data rows" in str(e).lower() or "empty" in str(e).lower():
                raise
            if hasattr(csv_source, "seek"):
                csv_source.seek(0)
            try:
                df = pd.read_csv(csv_source, sep=r"\s+", header=None)
            except pd.errors.EmptyDataError:
                raise ValueError("The uploaded file is empty. Please upload a valid telemetry file.")
            except Exception:
                raise ValueError(f"Could not parse file: {str(e)}")

        if df.empty:
            raise ValueError("The uploaded file contains no data rows.")

    df = df.dropna(axis=1, how="all")

    # If headerless 26 numeric columns
    if df.shape[1] == 26 and set(df.columns) != set(COLUMNS):
        # Check if first row is string header or numeric
        try:
            float(df.iloc[0, 0])
            df.columns = COLUMNS
        except (ValueError, TypeError):
            # First row was header
            header_vals = df.iloc[0].tolist()
            df = df.iloc[1:].reset_index(drop=True)
            if len(header_vals) == 26:
                df.columns = COLUMNS
            else:
                df.columns = header_vals

    # Check if features are present
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        # If columns are integers (0..25)
        if df.shape[1] == 26 and all(isinstance(c, (int, np.integer)) for c in df.columns):
            df.columns = COLUMNS
            missing = []
        else:
            raise ValueError(
                f"Uploaded file does not match C-MAPSS format. Missing features: {missing}. "
                "Ensure file contains the 26 standard columns or named columns "
                f"('cycle', 'setting_1'..'setting_3', 'sensor_1'..'sensor_21')."
            )

    # Convert features to numeric
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Check for NaN values in features
    nan_count = df[FEATURES].isna().sum().sum()
    if nan_count > 0:
        raise ValueError(
            f"Input data contains {int(nan_count)} invalid or non-numeric values in feature columns."
        )

    return df


def process_csv_and_predict(model, csv_source: Any) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Process an uploaded CSV, extract the latest cycle per engine (if unit_id is present),
    generate predictions, assign health categories, and return a result summary.
    """
    df = parse_and_validate_csv(csv_source)
    total_input_rows = len(df)

    has_unit_id = "unit_id" in df.columns
    if has_unit_id:
        unit_numeric = pd.to_numeric(df["unit_id"], errors="coerce")
        if unit_numeric.isna().any():
            raise ValueError("Column 'unit_id' contains invalid or missing numeric engine IDs.")
        df["unit_id"] = unit_numeric.astype(int)
        # Select latest observed cycle per engine
        eval_rows = (
            df.sort_values(["unit_id", "cycle"])
            .groupby("unit_id", as_index=False)
            .tail(1)
            .sort_values("unit_id")
            .copy()
        )
    else:
        # Treat each row as a distinct engine or evaluation point
        eval_rows = df.copy()
        eval_rows["unit_id"] = np.arange(1, len(eval_rows) + 1)

    predictions = predict_batch(model, eval_rows)
    eval_rows["predicted_RUL"] = np.round(predictions, 2)

    health_info = [classify_health(r) for r in predictions]
    eval_rows["health_status"] = [h["category"] for h in health_info]
    eval_rows["action_recommendation"] = [h["action"] for h in health_info]

    summary = {
        "total_rows_parsed": total_input_rows,
        "unique_engines_evaluated": len(eval_rows),
        "critical_count": sum(1 for h in health_info if h["category"] == "Critical"),
        "warning_count": sum(1 for h in health_info if h["category"] == "Warning"),
        "normal_count": sum(1 for h in health_info if h["category"] == "Normal"),
        "mean_predicted_rul": float(np.mean(predictions)),
        "min_predicted_rul": float(np.min(predictions)),
        "max_predicted_rul": float(np.max(predictions)),
    }

    display_cols = ["unit_id", "cycle", "predicted_RUL", "health_status", "action_recommendation"]
    remaining_cols = [c for c in eval_rows.columns if c not in display_cols]
    result_df = eval_rows[display_cols + remaining_cols].reset_index(drop=True)

    return result_df, summary
