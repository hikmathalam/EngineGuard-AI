from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

COLUMNS = (
    ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)
FEATURES = ["cycle", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{i}" for i in range(1, 22)
]
RUL_CAP = 125


def _read_26_column_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing file: {path}\n"
            "Download the Kaggle NASA C-MAPSS dataset and place the FD001 files "
            "inside EngineGuard-AI/data/raw/."
        )
    df = pd.read_csv(path, sep=r"\s+", header=None)
    # Some copies have trailing blank columns. Remove only fully empty columns.
    df = df.dropna(axis=1, how="all")
    if df.shape[1] != 26:
        raise ValueError(
            f"{path.name} should contain 26 numeric columns; found {df.shape[1]}. "
            "Check that you extracted the original C-MAPSS text file."
        )
    df.columns = COLUMNS
    return df


def load_train() -> pd.DataFrame:
    return _read_26_column_file(RAW_DIR / "train_FD001.txt")


def load_test() -> pd.DataFrame:
    return _read_26_column_file(RAW_DIR / "test_FD001.txt")


def load_test_rul() -> np.ndarray:
    path = RAW_DIR / "RUL_FD001.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    values = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, 0].to_numpy()
    return values.astype(float)


def add_train_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    result = df.copy()
    max_cycles = result.groupby("unit_id")["cycle"].transform("max")
    result["RUL_raw"] = max_cycles - result["cycle"]
    result["RUL"] = result["RUL_raw"].clip(upper=cap)
    return result


def add_test_rul(df: pd.DataFrame, final_rul: np.ndarray, cap: int = RUL_CAP) -> pd.DataFrame:
    result = df.copy()
    units = sorted(result["unit_id"].unique())
    if len(units) != len(final_rul):
        raise ValueError(
            f"Test file has {len(units)} engines but RUL file has "
            f"{len(final_rul)} labels. Ensure all three files are from FD001."
        )
    final_rul_by_unit = dict(zip(units, final_rul))
    last_cycle = result.groupby("unit_id")["cycle"].max()
    result["RUL_raw"] = result.apply(
        lambda row: (last_cycle.loc[row["unit_id"]] - row["cycle"])
        + final_rul_by_unit[row["unit_id"]],
        axis=1,
    )
    result["RUL"] = result["RUL_raw"].clip(upper=cap)
    return result


def get_test_last_cycles(test_df: pd.DataFrame, final_rul: np.ndarray) -> pd.DataFrame:
    """One final observed row per test engine, paired with its official final RUL."""
    units = sorted(test_df["unit_id"].unique())
    if len(units) != len(final_rul):
        raise ValueError("Number of test engines does not match RUL label count.")
    last_rows = (
        test_df.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", as_index=False)
        .tail(1)
        .sort_values("unit_id")
        .copy()
    )
    last_rows["RUL_raw"] = np.asarray(final_rul, dtype=float)
    last_rows["RUL"] = last_rows["RUL_raw"].clip(upper=RUL_CAP)
    return last_rows.reset_index(drop=True)
