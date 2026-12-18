import numpy as np
import pandas as pd

def add_features(X):
    """Create domain features without using the target column."""
    X = X.copy()
    if "tenure" in X.columns and "MonthlyCharges" in X.columns:
        X["estimated_lifetime_value"] = X["tenure"] * X["MonthlyCharges"]
        X["tenure_group"] = pd.cut(
            pd.to_numeric(X["tenure"], errors="coerce"),
            bins=[-1, 12, 24, 48, 72],
            labels=["0-12", "13-24", "25-48", "49-72"]
        ).astype("object")
    if "TotalCharges" in X.columns:
        X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
    return X.replace([np.inf, -np.inf], np.nan)
