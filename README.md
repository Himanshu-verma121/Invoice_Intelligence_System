# Invoice Intelligence System

An end-to-end **Machine Learning application** built with Python and Flask to analyze invoice information, identify potential financial risks, and estimate freight costs.

The system integrates two independent ML workflows — **Invoice Risk Detection (Classification)** and **Freight Cost Prediction (Regression)** — into one interactive dashboard.

## Live Demo

**Try the deployed application:** [Invoice Intelligence System](https://invoice-intelligence-system-1-k8j5.onrender.com)

## Screenshots

<img width="1324" height="933" alt="Screenshot 2026-11-30 170940" src="https://github.com/user-attachments/assets/f085e67a-94ae-4858-a95c-2ffd1e7e7580" />
<img width="1375" height="887" alt="Screenshot 2026-11-30 171053" src="https://github.com/user-attachments/assets/41334a80-f80c-40b9-bd8d-d77ace77ee86" />
<img width="1813" height="943" alt="Screenshot 2026-11-30 172053" src="https://github.com/user-attachments/assets/9cd9ddd6-fde3-40a6-b9f7-0123a3b17fd0" />

## Why I Built This Project

Manual invoice checking can be time-consuming, especially when reviewing invoice quantities, values, freight charges, and receiving delays.

I built this project to explore how Machine Learning can support invoice analysis by identifying potential discrepancies and estimating freight expenses through automated predictions.

## What the Application Does

The application combines two independent Machine Learning workflows and presents their results through a single dashboard.

### Invoice Intelligence System — Workflow

<table align="center" width="100%" border="1">
  <tr>
    <td colspan="2" align="center">
      <h3>Invoice Intelligence System</h3>
      <br>
      <strong>▦ Invoice Details</strong>
      <br>
      Quantity • Invoice Value • Freight • Receiving Delay
      <br><br>
      ↓
      <br><br>
      <strong>Flask Backend</strong>
      <br>
      Input validation and processing
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <br>
      <strong>🛡 Invoice Risk Detection</strong>
      <br><br>
      <strong>Classification</strong>
      <br>
      Trained risk classification model
      <br><br>
      ↓
      <br><br>
      <strong>Risk Result</strong>
      <br>
      Risk category and probability
      <br><br>
    </td>
    <td align="center" width="50%">
      <br>
      <strong>▧ Freight Cost Prediction</strong>
      <br><br>
      <strong>Regression</strong>
      <br>
      Trained freight prediction model
      <br><br>
      ↓
      <br><br>
      <strong>Cost Result</strong>
      <br>
      Predicted freight and cost ratio
      <br><br>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      ↓
      <br><br>
      <strong>▦ Interactive Results Dashboard</strong>
      <br>
      Invoice risk insights and freight cost estimates
      <br><br>
    </td>
  </tr>
</table>

## Main Features

### 1. Invoice Risk Detection

Uses a trained Machine Learning classification model to analyze invoice information and identify potential financial risks.

- Analyzes invoice quantity and invoice value.
- Checks freight charges and receiving delays.
- Evaluates differences between invoice and item details.
- Generates a risk category and prediction probability.

**Technology:** Python, Scikit-learn, StandardScaler, Classification.

### 2. Freight Cost Prediction

Uses a trained regression model to estimate freight expenses based on invoice value.

- Predicts freight costs using invoice dollar value.
- Calculates the freight cost ratio.
- Presents estimated costs through the dashboard.

**Technology:** Python, Scikit-learn, Regression, Predictive Modeling.

### 3. Interactive Results Dashboard

Provides a single interface for entering invoice details and viewing the results of both ML workflows.

## Technical Skills & Technologies

| Area | Technologies & Skills |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn, Classification, Regression, Predictive Modeling |
| Data Analysis | Pandas, NumPy |
| Data Preprocessing | Feature Engineering, Feature Scaling, StandardScaler |
| Model Integration | Joblib, Model Serialization, Model Inference |
| Backend Development | Flask, REST API Development |
| Frontend Development | HTML5, CSS3, JavaScript |
| Version Control | Git, GitHub |

## Machine Learning Implementation

### Invoice Risk Detection — Classification

The classification workflow uses six invoice-related features:

- `invoice_quantity`
- `invoice_dollars`
- `Freight`
- `total_item_quantity`
- `total_item_dollars`
- `avg_receiving_delay`

The input features are processed using a trained `StandardScaler` before being passed to the saved classification model.

### Freight Cost Prediction — Regression

The freight prediction workflow uses invoice dollar value (`Dollars`) as its input feature to estimate freight expenses.

The application also calculates the freight cost ratio to help users understand estimated freight expenses relative to invoice value.

## Application Architecture

The application follows a Flask-based architecture:

1. **User Input:** Users enter invoice details through the web interface.
2. **Backend Processing:** Flask receives and validates the submitted information.
3. **Model Inference:** The appropriate trained ML model processes the input.
4. **Prediction Results:** The application returns the prediction results.
5. **Dashboard:** Results are presented through the interactive interface.

## API Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Loads the main application dashboard |
| `/predict-flag` | POST | Predicts invoice risk |
| `/predict-freight` | POST | Predicts freight cost |

## Project Structure

```text
Invoice_Intelligence_System/
│
├── Invoice_flagging/
│   ├── data_preprocessing.py
│   ├── modeling_evaluation.py
│   └── train.py
│
├── freight_cost_prediction/
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   └── train.py
│
├── inference/
│   ├── flagging_freight.py
│   ├── predict_freight.py
│   └── predict_freight_clssi.py
│
├── models/
│   ├── predict_flag_invoice.pkl
│   ├── scaler.pkl
│   └── predict_freight_model.pkl
│
├── templates/
│   └── index.html
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Himanshu-verma121/Invoice_Intelligence_System.git
```

### 2. Navigate to the Project Directory

```bash
cd Invoice_Intelligence_System
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

## Trained Models

The application uses previously trained and serialized Machine Learning models:

| Model File | Purpose |
|---|---|
| `predict_flag_invoice.pkl` | Invoice risk classification |
| `scaler.pkl` | Feature scaling for invoice risk detection |
| `predict_freight_model.pkl` | Freight cost regression |

These saved model files are loaded by the application for prediction and inference.

## Author

**Himanshu Verma**

GitHub: [Himanshu-verma121](https://github.com/Himanshu-verma121)

Project Repository: [Invoice Intelligence System](https://github.com/Himanshu-verma121/Invoice_Intelligence_System)
