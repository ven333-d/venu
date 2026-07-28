"""
predict.py
----------
Loads the saved model and predicts the price of one or more new houses.

Usage example (as a library):
    from predict import predict_price
    result = predict_price({
        "bedrooms": 3, "bathrooms": 2.0, "sqft_living": 1800,
        "sqft_lot": 7000, "floors": 1.5, "waterfront": 0, "view": 0,
        "condition": 4, "sqft_above": 1800, "sqft_basement": 0,
        "yr_built": 1990, "yr_renovated": 0, "city": "Seattle",
        "sale_year": 2024, "sale_month": 6,
    })
"""

import os
import joblib
import pandas as pd
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def _load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
    feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
    return model, feature_columns


def predict_price(house: dict) -> float:
    """
    house: dict with raw-ish fields, e.g.
        bedrooms, bathrooms, sqft_living, sqft_lot, floors, waterfront,
        view, condition, sqft_above, sqft_basement, yr_built, yr_renovated,
        city, sale_year, sale_month
    Missing engineered fields (house_age, was_renovated, years_since_renovation)
    are computed automatically if the raw ingredients are present.
    """
    model, feature_columns = _load_artifacts()

    row = dict(house)  # copy

    sale_year = row.get("sale_year", 2024)
    yr_built = row.get("yr_built", sale_year)
    yr_renovated = row.get("yr_renovated", 0)

    row.setdefault("house_age", sale_year - yr_built)
    row.setdefault("was_renovated", int(yr_renovated > 0))
    row.setdefault(
        "years_since_renovation",
        (sale_year - yr_renovated) if yr_renovated > 0 else (sale_year - yr_built),
    )

    df = pd.DataFrame([row])

    # One-hot encode city the same way training did
    if "city" in df.columns:
        df = pd.get_dummies(df, columns=["city"], drop_first=True)

    # Align columns with training feature set (fills missing dummy cols with 0)
    df = df.reindex(columns=feature_columns, fill_value=0)

    prediction = model.predict(df)[0]
    return float(prediction)


if __name__ == "__main__":
    sample_house = {
        "bedrooms": 3,
        "bathrooms": 2.0,
        "sqft_living": 1800,
        "sqft_lot": 7000,
        "floors": 1.5,
        "waterfront": 0,
        "view": 0,
        "condition": 4,
        "sqft_above": 1800,
        "sqft_basement": 0,
        "yr_built": 1990,
        "yr_renovated": 0,
        "city": "Seattle",
        "sale_year": 2024,
        "sale_month": 6,
    }
    price = predict_price(sample_house)
    print(f"Predicted price: ${price:,.0f}")