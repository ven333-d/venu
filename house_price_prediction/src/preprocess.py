"""
preprocess.py
-------------
Loads the raw house sales CSV and turns it into a clean, model-ready
feature matrix (X) and target vector (y).

Feature engineering decisions:
- 'date' -> split into sale_year / sale_month (captures market timing)
- 'yr_built' -> converted to 'house_age' (year of sale - year built)
- 'yr_renovated' -> converted to boolean 'was_renovated' + 'years_since_renovation'
- 'street' -> dropped (too high-cardinality / basically an ID, no generalizable signal)
- 'statezip' -> dropped (redundant with 'city' for this dataset; state is constant)
- 'country' -> dropped (constant column, zero variance)
- 'city' -> one-hot encoded (low-medium cardinality, meaningful location signal)
- All other numeric columns are kept as-is.
"""

import pandas as pd
import numpy as np


TARGET = "price"

# Columns we intentionally throw away and why (see module docstring)
DROP_COLS = ["street", "statezip", "country"]


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Date features ---
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sale_year"] = df["date"].dt.year
    df["sale_month"] = df["date"].dt.month

    # --- Age / renovation features ---
    df["house_age"] = df["sale_year"] - df["yr_built"]
    df["was_renovated"] = (df["yr_renovated"] > 0).astype(int)
    df["years_since_renovation"] = np.where(
        df["yr_renovated"] > 0,
        df["sale_year"] - df["yr_renovated"],
        df["house_age"],  # if never renovated, effective age = house age
    )

    # --- Drop columns that don't generalize / are constant / are raw dates ---
    cols_to_drop = [c for c in DROP_COLS + ["date", "yr_renovated"] if c in df.columns]
    df = df.drop(columns=cols_to_drop)

    return df


def build_feature_target(df: pd.DataFrame):
    df = engineer_features(df)

    # Basic sanity cleaning: drop rows with missing/invalid target
    df = df[df[TARGET] > 0].reset_index(drop=True)

    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    # One-hot encode remaining categorical columns (currently just 'city')
    categorical_cols = X.select_dtypes(include="object").columns.tolist()
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    return X, y


if __name__ == "__main__":
    raw = load_raw("data/house_data.csv")
    X, y = build_feature_target(raw)
    print("Feature matrix shape:", X.shape)
    print("Columns:", list(X.columns))