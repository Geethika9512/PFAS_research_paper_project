
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap


MODEL_DIR = Path("models")
DATA_PATH = Path("data/WWTP-PFAS-CA.csv")


def explain_saved_model(model_filename, X_raw, max_samples=100):
    """
    Explain predictions from an already-trained saved model.

    X_raw must contain the original input columns expected by the model.
    SMOTE is deliberately skipped; only the fitted preprocessor and model
    are used for SHAP explanations.
    """

    model_path = MODEL_DIR / model_filename

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    saved = joblib.load(model_path)

    pipeline = saved["pipeline"]
    features = saved["features"]

    # Check required input columns
    missing = [column for column in features if column not in X_raw.columns]
    if missing:
        raise ValueError(
            f"Input data is missing {len(missing)} required columns: "
            f"{missing[:10]}"
        )

    # Keep only the original model input columns, in the correct order
    X = X_raw[features].copy()

    # Limit rows to keep SHAP computation reasonably fast
    if len(X) > max_samples:
        X = X.sample(n=max_samples, random_state=42)

    # Apply fitted preprocessing, but do not apply SMOTE
    preprocessor = pipeline.named_steps["preprocess"]
    X_transformed = preprocessor.transform(X)

    # Get the actual trained estimator
    estimator = pipeline.named_steps["model"]

    # Names after preprocessing
    feature_names = list(preprocessor.get_feature_names_out())

    # Calculate SHAP values
    explainer = shap.TreeExplainer(estimator)
    explanation = explainer(X_transformed)

    values = explanation.values

    # Some classifiers return separate SHAP arrays for each class.
    # For binary classification, explain the positive class (class 1).
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]

    values = np.asarray(values)

    if values.ndim == 3:
        # Select positive class for classification models
        values = values[:, :, 1]

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    if values.shape[1] != len(feature_names):
        raise ValueError(
            "SHAP feature count does not match transformed feature names. "
            f"SHAP: {values.shape[1]}, names: {len(feature_names)}"
        )

    # Mean absolute SHAP importance
    importance = np.abs(values).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": importance
    }).sort_values(
        "mean_abs_shap",
        ascending=False
    ).reset_index(drop=True)

    # Model predictions for the selected rows
    predictions = estimator.predict(X_transformed)

    return {
        "phase": saved.get("phase"),
        "algorithm": saved.get("algorithm", type(estimator).__name__),
        "compound": saved.get("compound"),
        "feature_names": feature_names,
        "shap_values": values,
        "importance": importance_df,
        "top_10": importance_df.head(10),
        "predictions": predictions,
        "X_transformed": X_transformed,
        "X_raw": X,
        "explainer": explainer,
    }


if __name__ == "__main__":
    # Small test using the three sample models
    df = pd.read_csv(DATA_PATH)

    test_models = [
        "task1_bio_operational.joblib",
        "task2_BIO_PFOA.joblib",
        "task3_BIO_PFOA.joblib",
    ]

    for filename in test_models:
        print("\n" + "=" * 65)
        print("MODEL:", filename)

        try:
            result = explain_saved_model(
                filename,
                df,
                max_samples=50
            )

            print("Phase:", result["phase"])
            print("Algorithm:", result["algorithm"])
            print("SHAP shape:", result["shap_values"].shape)
            print("\nTOP 10 IMPORTANT FEATURES:")
            print(result["top_10"].to_string(index=False))

        except Exception as error:
            print("ERROR:", repr(error))
