"""
train.py
--------
Trains several regression models on the house price data, evaluates them
with cross-validation (since the dataset is small), picks the best
performer, refits it on all training data, and saves it to disk.

Run from the project root:
    python src/train.py
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.append(os.path.dirname(__file__))
from preprocess import load_raw, build_feature_target

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "data.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def get_candidate_models():
    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=6, random_state=42
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            verbosity=0,
        )
    return models


def evaluate_with_cv(models, X, y, n_splits=5):
    """
    Cross-validated RMSE for each model. n_splits is capped to the dataset
    size so this still works on tiny sample datasets.
    """
    n_splits = min(n_splits, max(2, len(X) // 3))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    results = {}
    for name, model in models.items():
        scores = cross_val_score(
            model, X, y, cv=kf, scoring="neg_root_mean_squared_error"
        )
        rmse = -scores.mean()
        results[name] = rmse
        print(f"{name:20s}  CV RMSE: {rmse:,.0f}")
    return results


def main():
    raw = load_raw(DATA_PATH)
    X, y = build_feature_target(raw)

    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features\n")

    # Hold out a test set for a final, honest evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = get_candidate_models()

    print("Cross-validation results (on training set):")
    cv_results = evaluate_with_cv(models, X_train, y_train)

    best_name = min(cv_results, key=cv_results.get)
    best_model = models[best_name]
    print(f"\nBest model by CV RMSE: {best_name}")

    # Refit best model on the full training set and check test performance
    best_model.fit(X_train, y_train)
    preds = best_model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)

    print("\nHeld-out test performance:")
    print(f"  MAE : {mae:,.0f}")
    print(f"  RMSE: {rmse:,.0f}")
    print(f"  R^2 : {r2:.3f}")

    # Refit on ALL data before saving, so the deployed model uses every row
    best_model.fit(X, y)

    joblib.dump(best_model, os.path.join(MODEL_DIR, "best_model.pkl"))
    joblib.dump(list(X.columns), os.path.join(MODEL_DIR, "feature_columns.pkl"))

    print(f"\nSaved best model ('{best_name}') to models/best_model.pkl")
    print("Saved feature column order to models/feature_columns.pkl")


if __name__ == "__main__":
    main()