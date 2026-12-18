import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import RAW_DATA

TARGET = "Churn"
DROP_COLUMNS = ["customerID"]

def load_data(path=RAW_DATA):
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run `python src/download_dataset.py` "
            "or place Telco-Customer-Churn.csv in the dataset folder."
        )
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Expected target column {TARGET!r}; found {list(df.columns)}")
    df = df.drop_duplicates().copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().map({"Yes": 1, "No": 0})
    if df[TARGET].isna().any():
        raise ValueError("Target must contain only Yes/No values.")
    return df

def split_data(df, test_size=0.2, random_state=42):
    X = df.drop(columns=[TARGET] + [c for c in DROP_COLUMNS if c in df.columns])
    y = df[TARGET].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y,
                             random_state=random_state)
