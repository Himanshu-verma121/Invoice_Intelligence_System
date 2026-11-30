from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "predict_freight_model.pkl"


# Load existing trained model
model = joblib.load(MODEL_PATH)


def predict_freight_cost(input_data):
    """
    Predict freight cost for new vendor invoices.
    """

    if not isinstance(input_data, dict):
        raise TypeError("input_data must be a dictionary.")

    if "Dollars" not in input_data:
        raise ValueError("Missing required feature: Dollars.")

    if not input_data["Dollars"]:
        raise ValueError("Dollars cannot be empty.")

    # Convert input into numeric values
    try:
        amounts = [float(value) for value in input_data["Dollars"]]
    except (TypeError, ValueError) as exc:
        raise ValueError("All Dollar values must be numeric.") from exc

    # Validate numeric values
    if not np.isfinite(amounts).all():
        raise ValueError("Dollar values must be finite numbers.")

    # Create input DataFrame
    input_df = pd.DataFrame({
        "Dollars": amounts
    })

    # Predict freight cost
    predictions = model.predict(input_df)

    input_df["Predicted_Freight"] = np.round(predictions)

    return input_df


if __name__ == "__main__":

    # Example usage for testing
    sample_data = {
        "Dollars": [18500, 9000, 3000, 10000, 21000]
    }

    prediction = predict_freight_cost(sample_data)

    print(prediction)