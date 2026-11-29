from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load models
flag_model    = joblib.load("models/predict_flag_invoice.pkl")
flag_scaler   = joblib.load("models/scaler.pkl")
freight_model = joblib.load("models/predict_freight_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route('/predict-flag', methods=['POST'])
def predict_flag():
    data = request.json
    df = pd.DataFrame([data])
    scaled = flag_scaler.transform(df)
    pred = flag_model.predict(scaled)[0]
    prob = flag_model.predict_proba(scaled)[0][1]
    return jsonify({
        "flag": int(pred),
        "confidence": round(prob * 100, 2)
    })
   
@app.route('/predict-freight', methods=['POST'])
def predict_freight():
    data = request.json        # {"Dollars": [18500, 9000]}
    df = pd.DataFrame(data)
    preds = freight_model.predict(df).round().tolist()
    return jsonify({"predictions": preds})

if __name__ == '__main__':
    app.run(debug=True, port=5000)