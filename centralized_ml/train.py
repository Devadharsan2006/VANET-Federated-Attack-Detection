import argparse
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


def train_model(model_name, dataset_name):

    # Select dataset
    if dataset_name == "original":
        path = "data/processed/final_dataset.csv"
    else:
        path = "data/processed/selected_features.csv"

    df = pd.read_csv(path)

    X = df.drop(columns=["binary_label", "sender", "senderPseudo"], errors="ignore")
    y = df["binary_label"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Select model
    if model_name == "rf":

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=-1,
            class_weight={0: 1, 1: 2}
        )

    else:

        scale = (y_train == 0).sum() / (y_train == 1).sum()

        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )

    # Train
    print(f"\nTraining {model_name.upper()} using {dataset_name} features...")

    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Evaluate
    print("\nAccuracy:", accuracy_score(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Malicious"]
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # Save model
    os.makedirs("centralized_ml/models", exist_ok=True)

    filename = f"centralized_ml/models/{model_name}_{dataset_name}.joblib"

    joblib.dump(
        {
            "model": model,
            "features": list(X.columns)
        },
        filename
    )

    print(f"\nModel saved: {filename}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["rf", "xgb"],
        required=True
    )

    parser.add_argument(
        "--dataset",
        choices=["original", "selected"],
        required=True
    )

    args = parser.parse_args()

    train_model(args.model, args.dataset)