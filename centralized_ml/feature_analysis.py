import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split


INPUT_PATH = "data/processed/final_dataset.csv"
OUTPUT_PATH = "data/processed/selected_features.csv"

SELECTED_FEATURES = [
    "speed_magnitude",
    "heading_magnitude",
    "acceleration_magnitude",
    "posx",
    "posy",
    "hedx",
    "hedy",
    "spdy",
    "spdx",
    "aclx",
    "acly"
]


def analyze_importance():

    df = pd.read_csv(INPUT_PATH)

    X = df.drop(
        columns=["binary_label", "sender", "senderPseudo"],
        errors="ignore"
    )

    y = df["binary_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    print("Training XGBoost for feature importance...")
    model.fit(X_train, y_train)

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nFeature Importance:")
    print(importance.to_string(index=False))

    os.makedirs("data/processed", exist_ok=True)

    plt.figure(figsize=(10, 7))
    plt.barh(importance["Feature"], importance["Importance"])
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title("XGBoost Feature Importance")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    plt.savefig("data/processed/feature_importance.png")
    plt.close()

    print("\nGraph saved successfully!")


def select_features():

    df = pd.read_csv(INPUT_PATH)

    selected_columns = SELECTED_FEATURES + ["binary_label"]

    selected_df = df[selected_columns]

    selected_df.to_csv(OUTPUT_PATH, index=False)

    print("\nFeature selection completed!")
    print("Original columns:", len(df.columns))
    print("Selected columns:", len(selected_df.columns))
    print("\nSelected features:")
    print(selected_df.columns.tolist())


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task",
        choices=["importance", "selection", "both"],
        required=True
    )

    args = parser.parse_args()

    if args.task in ["importance", "both"]:
        analyze_importance()

    if args.task in ["selection", "both"]:
        select_features()