from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "predict_flag_invoice.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"


# Feature order used during training
FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars",
    "avg_receiving_delay",
]


# Load existing trained files
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


def predict_invoice(input_data):

    if not isinstance(input_data, dict):
        raise TypeError("input_data must be a dictionary.")

    missing_features = [
        feature for feature in FEATURES
        if feature not in input_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {', '.join(missing_features)}"
        )

    try:
        values = [
            float(input_data[feature])
            for feature in FEATURES
        ]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "All invoice feature values must be numeric."
        ) from exc

    if not np.isfinite(values).all():
        raise ValueError(
            "All feature values must be finite numbers."
        )

    input_df = pd.DataFrame(
        [values],
        columns=FEATURES
    )

    input_scaled = scaler.transform(input_df)

    prediction = int(model.predict(input_scaled)[0])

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


if __name__ == "__main__":

    sample_invoice = {
        "invoice_quantity": 50,
        "invoice_dollars": 18500,
        "Freight": 120,
        "total_item_quantity": 48,
        "total_item_dollars": 18400,
        "avg_receiving_delay": 10
    }

    result = predict_invoice(sample_invoice)

    print(result)