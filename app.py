
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

app = Flask(__name__)

# Load trained models
flag_model = joblib.load(MODEL_DIR / "predict_flag_invoice.pkl")
flag_scaler = joblib.load(MODEL_DIR / "scaler.pkl")
freight_model = joblib.load(MODEL_DIR / "predict_freight_model.pkl")

# Required features and their order
FLAG_FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars",
    "avg_receiving_delay"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict-flag", methods=["POST"])
def predict_flag():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({"error": "Please provide valid JSON data."}), 400

        missing = [feature for feature in FLAG_FEATURES if feature not in data]

        if missing:
            return jsonify({
                "error": "Missing required features.",
                "missing_features": missing
            }), 400

        values = [float(data[feature]) for feature in FLAG_FEATURES]

        if not np.isfinite(values).all():
            return jsonify({"error": "All feature values must be finite numbers."}), 400

        df = pd.DataFrame([values], columns=FLAG_FEATURES)
        scaled = flag_scaler.transform(df)

        prediction = int(flag_model.predict(scaled)[0])

        confidence = None
        if hasattr(flag_model, "predict_proba"):
            probabilities = flag_model.predict_proba(scaled)[0]
            classes = list(flag_model.classes_)

            if 1 in classes:
                confidence = round(
                    float(probabilities[classes.index(1)]) * 100, 2
                )

        return jsonify({
            "flag": prediction,
            "result": "HIGH RISK" if prediction == 1 else "LOW RISK",
            "confidence": confidence
        })

    except (TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception as error:
        app.logger.exception("Invoice prediction failed")
        return jsonify({"error": "Invoice prediction failed."}), 500


@app.route("/predict-freight", methods=["POST"])
def predict_freight():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict) or "Dollars" not in data:
            return jsonify({
                "error": "Provide JSON with a 'Dollars' field."
            }), 400

        amounts = data["Dollars"]

        if not isinstance(amounts, list) or not amounts:
            return jsonify({
                "error": "'Dollars' must be a non-empty list."
            }), 400

        amounts = [float(amount) for amount in amounts]

        if not np.isfinite(amounts).all():
            return jsonify({
                "error": "Dollar values must be finite numbers."
            }), 400

        df = pd.DataFrame({"Dollars": amounts})
        predictions = freight_model.predict(df).round().tolist()

        return jsonify({"predictions": predictions})

    except (TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        app.logger.exception("Freight prediction failed")
        return jsonify({"error": "Freight prediction failed."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
