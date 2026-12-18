from pathlib import Path
from urllib.request import urlretrieve
from src.config import DATA_DIR, RAW_DATA

# Public mirror of the commonly used IBM Telco Customer Churn CSV.
URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
]

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    last_error = None
    for url in URLS:
        try:
            print(f"Downloading dataset from {url}")
            urlretrieve(url, RAW_DATA)
            print(f"Saved: {RAW_DATA}")
            return
        except Exception as exc:
            last_error = exc
            print(f"Download failed: {exc}")
    raise RuntimeError(
        "Automatic download failed. Download the IBM Telco Customer Churn CSV "
        "manually and save it as dataset/Telco-Customer-Churn.csv."
    ) from last_error

if __name__ == "__main__":
    main()
