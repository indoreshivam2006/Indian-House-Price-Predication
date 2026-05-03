"""
train_model.py — Train the house-price model and save all artifacts needed by the Streamlit app.
Run this ONCE before launching app.py:
    python train_model.py
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

ARTIFACT_DIR = "model_artifacts"
DATA_PATH = "India_house_prices.csv"


def main():
    # ── 1. Load ──────────────────────────────────────────────────────────
    print("Loading data …")
    df = pd.read_csv(DATA_PATH)
    print(f"  Shape: {df.shape}")

    # ── 2. Clean ─────────────────────────────────────────────────────────
    print("Cleaning …")
    df_clean = df.copy()

    before = len(df_clean)
    df_clean.drop_duplicates(inplace=True)
    print(f"  Duplicates removed: {before - len(df_clean)}")

    df_clean.dropna(subset=["Price_in_Lakhs"], inplace=True)

    num_cols = df_clean.select_dtypes(include=["float64", "int64"]).columns.tolist()
    num_cols = [c for c in num_cols if c not in ["Price_in_Lakhs", "ID"]]
    for col in num_cols:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)

    cat_cols = df_clean.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)

    Q1 = df_clean["Price_in_Lakhs"].quantile(0.25)
    Q3 = df_clean["Price_in_Lakhs"].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    before = len(df_clean)
    df_clean = df_clean[
        (df_clean["Price_in_Lakhs"] >= lower) & (df_clean["Price_in_Lakhs"] <= upper)
    ]
    print(f"  Outliers removed: {before - len(df_clean)}")

    # Drop leaky / id columns
    df_clean.drop(columns=["Price_per_SqFt", "ID"], inplace=True, errors="ignore")
    print(f"  Clean shape: {df_clean.shape}")

    # ── 3. Save category options (for Streamlit dropdowns) ───────────────
    category_options: dict[str, list[str]] = {}
    for col in cat_cols:
        category_options[col] = sorted(df_clean[col].unique().tolist())

    # ── 4. Label-encode categoricals ─────────────────────────────────────
    label_encoders: dict[str, LabelEncoder] = {}
    for col in cat_cols:
        le = LabelEncoder()
        df_clean[col] = le.fit_transform(df_clean[col].astype(str))
        label_encoders[col] = le

    # ── 5. Save numeric ranges (for Streamlit sliders) ───────────────────
    numeric_ranges: dict[str, dict] = {}
    for col in num_cols:
        if col in df_clean.columns:
            numeric_ranges[col] = {
                "min": int(df_clean[col].min()),
                "max": int(df_clean[col].max()),
                "median": int(df_clean[col].median()),
            }

    # ── 6. Feature / target split ────────────────────────────────────────
    feature_cols = [c for c in df_clean.columns if c != "Price_in_Lakhs"]
    X = df_clean[feature_cols]
    y = np.log1p(df_clean["Price_in_Lakhs"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  Features: {len(feature_cols)}")
    print(f"  Train size: {len(X_train)}, Test size: {len(X_test)}")

    # ── 7. Train directly (skip GridSearch for speed) ────────────────────
    print("Training Random Forest …")
    best_rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    best_rf.fit(X_train, y_train)

    # ── 8. Evaluate ──────────────────────────────────────────────────────
    y_pred = best_rf.predict(X_test)
    mae = mean_absolute_error(np.expm1(y_test), np.expm1(y_pred))
    rmse = np.sqrt(mean_squared_error(np.expm1(y_test), np.expm1(y_pred)))
    r2 = r2_score(np.expm1(y_test), np.expm1(y_pred))
    cv_scores = cross_val_score(best_rf, X_train, y_train, cv=5, scoring="r2")
    metrics = {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
        "CV_R2": round(cv_scores.mean(), 4),
    }
    print(f"  MAE  : {metrics['MAE']} Lakhs")
    print(f"  RMSE : {metrics['RMSE']} Lakhs")
    print(f"  R²   : {metrics['R2']}")
    print(f"  CV R²: {metrics['CV_R2']}")

    # ── 9. Feature importance ────────────────────────────────────────────
    feat_imp = (
        pd.Series(best_rf.feature_importances_, index=feature_cols)
        .sort_values(ascending=False)
        .head(15)
    )

    # ── 10. Save artifacts ───────────────────────────────────────────────
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    joblib.dump(best_rf, os.path.join(ARTIFACT_DIR, "best_model.pkl"))
    joblib.dump(label_encoders, os.path.join(ARTIFACT_DIR, "label_encoders.pkl"))
    joblib.dump(feature_cols, os.path.join(ARTIFACT_DIR, "feature_cols.pkl"))
    joblib.dump(category_options, os.path.join(ARTIFACT_DIR, "category_options.pkl"))
    joblib.dump(numeric_ranges, os.path.join(ARTIFACT_DIR, "numeric_ranges.pkl"))
    joblib.dump(metrics, os.path.join(ARTIFACT_DIR, "metrics.pkl"))
    joblib.dump(feat_imp, os.path.join(ARTIFACT_DIR, "feature_importances.pkl"))
    print(f"\n✅  All artifacts saved to {ARTIFACT_DIR}/")


if __name__ == "__main__":
    main()
