import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, RocCurveDisplay)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from src.config import MODEL_DIR, REPORT_DIR, MODEL_PATH, METRICS_PATH, PARAMS_PATH
from src.data import load_data, split_data
from src.pipeline import make_pipeline
from src.features import add_features

def metrics(y, pred, prob):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob))
    }

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42,
                                                 class_weight="balanced", n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42)
    }
    try:
        from xgboost import XGBClassifier
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
            random_state=42
        )
    except ImportError:
        print("XGBoost not installed; skipping optional model.")

    results, fitted = {}, {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, estimator in candidates.items():
        pipe = make_pipeline(X_train, estimator)
        scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
                                n_jobs=1, return_train_score=False)
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        results[name] = {
            **metrics(y_test, pred, prob),
            "cv_mean_roc_auc": float(np.mean(scores["test_roc_auc"])),
            "cv_std_roc_auc": float(np.std(scores["test_roc_auc"])),
            "cv_fold_roc_auc": [float(v) for v in scores["test_roc_auc"]]
        }
        fitted[name] = pipe
        print(f"{name}: {results[name]}")

    best_name = max(results, key=lambda k: results[k]["cv_mean_roc_auc"])
    best_pipe = fitted[best_name]

    # Optuna tuning: tune a Random Forest pipeline if Optuna is installed.
    best_params = {"model": best_name, "tuning": "not run"}
    try:
        import optuna
        from sklearn.model_selection import cross_val_score
        def objective(trial):
            model = RandomForestClassifier(
                n_estimators=trial.suggest_int("n_estimators", 150, 450),
                max_depth=trial.suggest_int("max_depth", 3, 18),
                min_samples_split=trial.suggest_int("min_samples_split", 2, 12),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 6),
                max_features=trial.suggest_categorical("max_features", ["sqrt", "log2"]),
                class_weight="balanced", random_state=42, n_jobs=-1
            )
            p = make_pipeline(X_train, model)
            return cross_val_score(p, X_train, y_train, cv=cv,
                                   scoring="roc_auc", n_jobs=1).mean()
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=20, show_progress_bar=False)
        tuned = RandomForestClassifier(**study.best_params, class_weight="balanced",
                                       random_state=42, n_jobs=-1)
        tuned_pipe = make_pipeline(X_train, tuned)
        tuned_pipe.fit(X_train, y_train)
        tuned_prob = tuned_pipe.predict_proba(X_test)[:, 1]
        tuned_pred = (tuned_prob >= 0.5).astype(int)
        tuned_metrics = metrics(y_test, tuned_pred, tuned_prob)
        results["Optuna-tuned Random Forest"] = {
            **tuned_metrics,
            "cv_mean_roc_auc": float(study.best_value),
            "cv_std_roc_auc": None,
            "cv_fold_roc_auc": []
        }
        best_pipe = tuned_pipe
        best_name = "Optuna-tuned Random Forest"
        best_params = {"model": best_name, "best_params": study.best_params,
                       "best_cv_roc_auc": float(study.best_value)}
    except ImportError:
        warnings.warn("Optuna unavailable; baseline best model will be exported.")

    # Final test evaluation is performed once after model selection/tuning.
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)
    final = metrics(y_test, test_pred, test_prob)
    cm = confusion_matrix(y_test, test_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No churn", "Churn"], yticklabels=["No churn", "Churn"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Final Test Confusion Matrix")
    plt.tight_layout(); plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160); plt.close()

    with open(METRICS_PATH, "w") as f:
        json.dump({"models": results, "selected_model": best_name,
                   "final_test_metrics": final,
                   "classification_report": classification_report(
                       y_test, test_pred, output_dict=True)}, f, indent=2)
    with open(PARAMS_PATH, "w") as f:
        json.dump(best_params, f, indent=2)
    joblib.dump(best_pipe, MODEL_PATH)

    # Correlation matrix and PCA diagnostic on training data only.
    engineered = add_features(X_train)
    num = engineered.select_dtypes(include="number")
    if not num.empty:
        plt.figure(figsize=(10, 7))
        sns.heatmap(num.corr(), cmap="coolwarm", center=0)
        plt.title("Training Numerical Feature Correlation")
        plt.tight_layout(); plt.savefig(REPORT_DIR / "correlation_matrix.png", dpi=160); plt.close()
        scaled = SimpleImputer(strategy="median").fit_transform(num)
        scaled = StandardScaler().fit_transform(scaled)
        pca = PCA().fit(scaled)
        plt.figure(figsize=(7, 4))
        plt.plot(np.cumsum(pca.explained_variance_ratio_), marker="o")
        plt.xlabel("Number of components"); plt.ylabel("Cumulative explained variance")
        plt.title("PCA Dimensionality Diagnostic")
        plt.tight_layout(); plt.savefig(REPORT_DIR / "pca_variance.png", dpi=160); plt.close()

    print(f"Saved model: {MODEL_PATH}")
    print(f"Selected model: {best_name}; held-out test metrics: {final}")
    print("Next: python src/explain.py")

if __name__ == "__main__":
    main()
