
from pathlib import Path

from data_preprocessing import (
    load_invoice_data,
    split_data,
    scale_feature,
    apply_labels
)

from modeling_evaluation import (
    train_random_forest,
    evaluate_classifier
)

import joblib


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"


FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars",
    "avg_receiving_delay"
]

TARGET = "flag_invoice"


def main():

    # Load data
    df = load_invoice_data()
    df = apply_labels(df)

    # Prepare data
    X_train, X_test, y_train, y_test = split_data(
        df, FEATURES, TARGET
    )

    X_train_scaled, X_test_scaled = scale_feature(
        X_train,
        X_test,
        MODEL_DIR / "scaler.pkl"
    )

    # Train and evaluate model
    grid_search = train_random_forest(
        X_train_scaled,
        y_train
    )

    evaluate_classifier(
        grid_search.best_estimator_,
        X_test_scaled,
        y_test,
        "Random Forest Classifier"
    )

    # Save best model
    joblib.dump(
        grid_search.best_estimator_,
        MODEL_DIR / "predict_flag_invoice.pkl"
    )


if __name__ == "__main__":
    main()
