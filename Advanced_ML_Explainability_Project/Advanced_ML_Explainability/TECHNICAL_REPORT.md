# Advanced Machine Learning Model Development & Explainability Using SHAP
## Customer Churn Prediction System — Technical Report

> **Reporting rule:** Populate the result tables from `reports/metrics.json` and `reports/best_params.json` after a successful run. Do not enter estimated or fabricated values.

## 1. Abstract
This project implements an end-to-end customer churn classification workflow. It combines structured preprocessing, domain-driven feature engineering, feature selection, model comparison, stratified cross-validation, hyperparameter optimization and SHAP-based explainability. A serialized pipeline supports independent inference, while Streamlit provides an interactive demonstration interface.

## 2. Introduction
Customer churn is the discontinuation of a service relationship. Predictive models can help organizations identify patterns associated with churn and investigate possible retention strategies. The model estimates statistical association from historical records and does not establish causality.

## 3. Problem Statement
Build a reproducible classification system that estimates whether a customer belongs to the churn class, evaluates generalization on unseen data, and explains model behavior at global and individual levels.

## 4. Objectives
- Prepare a leakage-resistant data pipeline.
- Engineer and select useful predictors.
- Compare multiple classifiers.
- Tune model hyperparameters and estimate generalization using stratified folds.
- Explain predictions using SHAP.
- Deploy a reusable model artifact and dashboard.

## 5. Literature Overview
Logistic regression provides an interpretable linear baseline. Tree ensembles such as Random Forest and Gradient Boosting model nonlinear relationships and feature interactions. Stratified cross-validation preserves approximate class proportions across folds. SHAP applies Shapley-value ideas to attribute a model output across input features. See References.

## 6. Dataset Description
Dataset: IBM Telco Customer Churn CSV (commonly distributed as a public educational dataset). The target is `Churn` with Yes/No labels. `customerID` is an identifier and is excluded from predictors. Record the exact source URL, access date, row count and column count after downloading.

## 7. System Architecture
```text
Public CSV
   |
   v
Validation / EDA / target mapping
   |
   v
Train-test split (stratified)
   |
   v
Feature engineering -> imputation -> encoding -> scaling -> selection
   |
   v
Logistic / Random Forest / Gradient Boosting / optional XGBoost
   |
   +--> Stratified 5-fold CV + Optuna tuning (training partition only)
   |
   v
One-time held-out test evaluation
   |
   +--> Metrics + confusion matrix + PCA/correlation diagnostics
   +--> Serialized pipeline
             |
             +--> Independent inference
             +--> Streamlit dashboard
             +--> SHAP global/local explanations
```

## 8. Methodology
The target is mapped as Yes=1 and No=0. A stratified hold-out partition is created before fitting transformations. All learned preprocessing and feature selection remain inside the estimator pipeline.

## 9. Data Preprocessing
Numerical fields use median imputation and standardization. Categorical fields use most-frequent imputation and one-hot encoding with unknown-category handling. Duplicate records are removed. `TotalCharges` is converted to numeric with invalid/blank values treated as missing.

## 10. Feature Engineering
The pipeline creates `estimated_lifetime_value = tenure × MonthlyCharges` and a tenure group. These features are derived only from predictors, not the churn label.

## 11. Dimensionality Analysis
The training numerical features are inspected using a correlation matrix and PCA cumulative explained-variance curve. Mutual-information percentile selection is fitted within each cross-validation training fold. PCA is diagnostic rather than a mandatory deployed transformation.

## 12. Model Development
The implemented candidates are Logistic Regression, Random Forest and Gradient Boosting, with optional XGBoost. Each is evaluated using accuracy, precision, recall, F1 and ROC-AUC.

## 13. Hyperparameter Optimization
When Optuna is installed, a 20-trial Random Forest search optimizes mean stratified 5-fold ROC-AUC on the training partition. The best parameters and objective score are written to `reports/best_params.json`.

## 14. Cross-Validation
Five-fold stratified CV is used. Per-fold ROC-AUC, mean and standard deviation are saved for each baseline. Cross-validation estimates variation across training folds; it does not replace the independent final test evaluation.

## 15. SHAP Explainability
The model-agnostic permutation explainer explains churn probability from the complete pipeline. The bar/beeswarm/summary plots provide global attribution patterns. The waterfall plot explains one selected test customer relative to the explainer's baseline. Positive SHAP contributions move the explained output toward higher churn probability; negative contributions move it lower.

## 16. Results and Discussion
Insert actual output from `reports/metrics.json`:
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | Run required | Run required | Run required | Run required | Run required |
| Random Forest | Run required | Run required | Run required | Run required | Run required |
| Gradient Boosting | Run required | Run required | Run required | Run required | Run required |
| Optional XGBoost | Run required | Run required | Run required | Run required | Run required |

Discuss the precision/recall trade-off, class imbalance, fold variation and difference between CV and held-out test results. Insert generated confusion matrix and SHAP figures from `reports/`.

## 17. Deployment
The full fitted preprocessing-and-classifier pipeline is serialized to `models/churn_pipeline.joblib`. `inference_test.py` loads this artifact in a separate process and predicts a sample customer. `app.py` provides interactive inference through Streamlit.

## 18. Conclusion
The project establishes a reproducible churn prediction workflow with model comparison, tuning, cross-validation, independent inference and explainability. Conclusions about performance must be based on the generated test metrics and should be limited to the dataset's population.

## 19. Future Enhancements
- Calibrate probabilities and select thresholds using business costs.
- Add temporal validation and drift monitoring.
- Evaluate fairness and subgroup performance.
- Add model registry, API deployment and monitoring.
- Use larger, more representative and current customer datasets.

## 20. References
1. scikit-learn documentation, https://scikit-learn.org/stable/
2. SHAP documentation, https://shap.readthedocs.io/
3. Optuna documentation, https://optuna.org/
4. Streamlit documentation, https://docs.streamlit.io/
5. Lundberg, S. M. and Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
6. IBM Telco Customer Churn sample dataset, publicly mirrored for educational use; record the exact mirror used during acquisition.
