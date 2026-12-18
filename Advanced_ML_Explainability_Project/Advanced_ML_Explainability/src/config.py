from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
RAW_DATA = DATA_DIR / "Telco-Customer-Churn.csv"
MODEL_PATH = MODEL_DIR / "churn_pipeline.joblib"
METRICS_PATH = REPORT_DIR / "metrics.json"
PARAMS_PATH = REPORT_DIR / "best_params.json"
