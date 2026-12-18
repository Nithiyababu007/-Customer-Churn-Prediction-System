
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from src.config import MODEL_PATH, REPORT_DIR
from src.data import load_data, split_data


def main():
    REPORT_DIR.mkdir(exist_ok=True, parents=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Train the model first: python -m src.train"
        )

    print("Loading dataset and trained model...")

    df = load_data()
    X_train, X_test, _, _ = split_data(df)

    pipeline = joblib.load(MODEL_PATH)

    # Transform original data into numerical features.
    feature_engineering = pipeline.named_steps["feature_engineering"]
    preprocessor = pipeline.named_steps["preprocess"]
    selector = pipeline.named_steps["select"]
    rf_model = pipeline.named_steps["model"]

    engineered = feature_engineering.transform(X_train)
    transformed = preprocessor.transform(engineered)

    # Apply the feature selection fitted during training.
    selected = selector.transform(transformed)

    all_names = preprocessor.get_feature_names_out()
    selected_names = all_names[selector.get_support()]

    X_processed = pd.DataFrame(
        selected,
        columns=selected_names
    )

    # Use a small sample to keep SHAP computation manageable.
    X_sample = X_processed.sample(
        min(80, len(X_processed)),
        random_state=42
    )

    print("Running SHAP TreeExplainer...")

    # Random Forest supports TreeExplainer.
    explainer = shap.TreeExplainer(rf_model)
    raw_values = explainer.shap_values(X_sample)

    # Extract SHAP values for the positive class (Churn = Yes).
    if isinstance(raw_values, list):
        shap_values = raw_values[1]
    elif isinstance(raw_values, np.ndarray) and raw_values.ndim == 3:
        shap_values = raw_values[:, :, 1]
    else:
        shap_values = raw_values

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        base_value = float(np.asarray(expected).reshape(-1)[1])
    else:
        base_value = float(expected)

    explanation = shap.Explanation(
        values=shap_values,
        base_values=np.full(len(X_sample), base_value),
        data=X_sample.to_numpy(),
        feature_names=list(X_sample.columns)
    )

    print("Generating SHAP plots...")

    # 1. SHAP Beeswarm plot
    shap.plots.beeswarm(
        explanation,
        show=False,
        max_display=15
    )
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "shap_beeswarm.png",
        dpi=160,
        bbox_inches="tight"
    )
    plt.close()

    # 2. SHAP Feature Importance bar plot
    shap.plots.bar(
        explanation,
        show=False,
        max_display=15
    )
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "shap_bar.png",
        dpi=160,
        bbox_inches="tight"
    )
    plt.close()

    # 3. SHAP Summary plot
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False,
        max_display=15
    )
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "shap_summary.png",
        dpi=160,
        bbox_inches="tight"
    )
    plt.close()

    # 4. SHAP Waterfall plot for one customer
    shap.plots.waterfall(
        explanation[0],
        show=False,
        max_display=15
    )
    plt.tight_layout()
    plt.savefig(
        REPORT_DIR / "shap_waterfall_customer.png",
        dpi=160,
        bbox_inches="tight"
    )
    plt.close()

    print("\nSUCCESS! All SHAP plots generated.")
    print("Saved location:", REPORT_DIR)


if __name__ == "__main__":
    main()