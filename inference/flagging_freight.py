from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "predict_flag_invoice.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"


# Features must remain in the same order used during training
FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars",
    "avg_receiving_delay",
]


# Load existing trained model and scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


def predict_invoice(input_data):
    """
    Predict whether an invoice is risky or safe.

    Parameters:
        input_data (dict): Invoice details.

    Returns:
        dict: Prediction, risk status, and confidence.
    """

    if not isinstance(input_data, dict):
        raise TypeError("input_data must be a dictionary.")

    # Check required features
    missing_features = [
        feature for feature in FEATURES
        if feature not in input_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {', '.join(missing_features)}"
        )

    # Convert values to numeric
    try:
        values = {
            feature: float(input_data[feature])
            for feature in FEATURES
        }
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "All invoice feature values must be numeric."
        ) from exc

    # Check for invalid numbers
    if not np.isfinite(list(values.values())).all():
        raise ValueError(
            "All invoice feature values must be finite numbers."
        )

    # Create DataFrame in training feature order
    input_df = pd.DataFrame(
        [[values[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    # Apply the existing scaler
    input_scaled = scaler.transform(input_df)

    # Predict invoice risk
    prediction = int(model.predict(input_scaled)[0])

    # Calculate confidence
    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_scaled)[0]
        classes = list(model.classes_)

        if 1 in classes:
            confidence = float(
                probabilities[classes.index(1)]
            ) * 100
        else:
            confidence = float(max(probabilities)) * 100

    return {
        "flag_invoice": prediction,
        "risk": "RISKY" if prediction == 1 else "SAFE",
        "confidence": (
            f"{confidence:.2f}%"
            if confidence is not None
            else None
        )
    }