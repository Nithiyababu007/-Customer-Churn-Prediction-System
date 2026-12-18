# Advanced Machine Learning Model Development & Explainability Using SHAP
## Customer Churn Prediction System

A modular educational end-to-end classification project using the IBM Telco Customer Churn dataset.

## 1. Requirements
- Windows 10/11, Python 3.11+
- Internet for the first dataset download and package installation
- Recommended: 8 GB RAM or more. SHAP permutation explanations can take several minutes.

## 2. Setup (Windows)
Open Command Prompt in this folder:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download dataset:
```bat
python -m src.download_dataset
```
If automatic download fails, obtain the IBM Telco Customer Churn CSV from a reputable public mirror and save it exactly as `dataset/Telco-Customer-Churn.csv`.

## 3. Run in order
```bat
python -m src.train
python -m src.explain
python inference_test.py
streamlit run app.py
```
Or run `run_project.bat` on Windows.

## 4. Project structure
- `src/data.py`: dataset loading, target conversion, leakage-safe split.
- `src/features.py`: deterministic domain feature engineering.
- `src/pipeline.py`: imputation, encoding, scaling, feature selection and estimator.
- `src/train.py`: model comparison, stratified 5-fold CV, Optuna search, held-out test metrics, PCA/correlation diagnostics and model export.
- `src/explain.py`: global and local SHAP plots.
- `inference_test.py`: independent loading and prediction.
- `app.py`: Streamlit input and prediction interface.
- `reports/`: generated metrics, tuning parameters and plots.
- `models/`: serialized fitted pipeline.

## 5. Methodology and leakage controls
The test set is split before fitting. Imputation, one-hot encoding, scaling and mutual-information feature selection are inside the sklearn pipeline, so each cross-validation fold learns these transformations only from its training fold. The final test set is not used in model selection. Feature engineering is deterministic and does not use the target. PCA is reported as a dimensionality diagnostic on training numerical fields; it is not used to silently replace the deployed feature space.

## 6. Metrics
Accuracy, precision, recall, F1 and ROC-AUC are reported. Churn is the positive class. The 0.50 threshold is a demonstration default, not a business-optimal threshold. Consider class imbalance and business costs before deployment.

## 7. SHAP
The explainer uses a model-agnostic permutation approach around the complete pipeline's churn probability. It produces a beeswarm/summary, global bar, and one-customer waterfall plot. SHAP runtime depends on sample size and feature count.

## 8. Important limitations
- This is an educational model, not a guaranteed business decision system.
- Dataset quality, age, population and service context affect generalization.
- Do not use model output as the sole basis for consequential decisions.
- Optuna is optional at runtime; if unavailable, baseline comparison still runs.
- XGBoost is optional and skipped if it is not installed.
- No model metrics or SHAP images are included as fabricated examples. They are created by executing the pipeline on the actual dataset.
