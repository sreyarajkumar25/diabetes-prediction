"""Preprocessing pipeline: handle zeros as missing values, scale features."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Columns where 0 indicates missing clinical measurement (common in Pima dataset)
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def replace_zero_with_nan(X):
    """Replace invalid zeros with NaN for imputation."""
    X = X.copy()
    for col in ZERO_AS_MISSING:
        if col in X.columns:
            X.loc[X[col] == 0, col] = np.nan
    return X


def build_preprocessor() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
