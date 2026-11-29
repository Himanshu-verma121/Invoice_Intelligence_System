import joblib
import pandas as pd
import numpy as np

# Load saved model and scaler
model = joblib.load("models/predict_flag_invoice.pkl")
scaler = joblib.load("models/scaler.pkl")

def predict_invoice(input_data):
    """
    input_data: dict with invoice details
    """
    input_df = pd.DataFrame([input_data])

    # Scale using the same scaler used during training
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]  # probability of being risky

    return {
        "flag_invoice": int(prediction),
        "risk":"RISKY" if prediction == 1 else "SAFE",
        "confidence": f"{probability * 100:.2f}%"
    }


# ── Example Usage ─────────────────────────────────────────
sample_invoice = {
    "invoice_quantity":  50,
    "invoice_dollars":   18500,
    "Freight":           120,
    "total_item_quantity": 48,
    "total_item_dollars":  18400, 
    "avg_receiving_delay": 10
}

result = predict_invoice(sample_invoice)
print(result)