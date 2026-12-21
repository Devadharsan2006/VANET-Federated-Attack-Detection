import argparse
import pandas as pd

from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def evaluate_model(model_name, dataset_name, split_type):

    # Load original dataset for labels and group identities
    original = pd.read_csv("data/processed/final_dataset.csv")

    if dataset_name == "original":
        df = original.copy()
        X = df.drop(
            columns=["binary_label", "sender", "senderPseudo"],
            errors="ignore"
        )

    else:
        df = pd.read_csv("data/processed/selected_features.csv")
        X = df.drop(columns=["binary_label"])
        
        if len(df) != len(original):
            raise ValueError("Dataset row counts do not match.")

    y = original["binary_label"]

    # Split data
    if split_type == "random":

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

    else:

        groups = original["senderPseudo"]

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=42
        )

        train_idx, test_idx = next(
            splitter.split(X, y, groups=groups)
        )

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])

        print("SenderPseudo overlap:",
              len(train_groups & test_groups))

    # Initialize model
    if model_name == "rf":

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=-1,
            class_weight={0: 1, 1: 2}
        )

    else:

        scale = (
            (y_train == 0).sum() /
            (y_train == 1).sum()
        )

        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=scale,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )

    # Train and predict
    print(f"\nModel: {model_name.upper()}")
    print(f"Dataset: {dataset_name}")
    print(f"Split: {split_type}")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Evaluation
    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nAccuracy:", accuracy_score(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Malicious"]
    ))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix:")
    print(cm)

    print("\nFalse Positive Rate:", fp / (fp + tn))
    print("False Negative Rate:", fn / (fn + tp))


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

    parser.add_argument(
        "--split",
        choices=["random", "grouped"],
        required=True
    )

    args = parser.parse_args()

    evaluate_model(
        args.model,
        args.dataset,
        args.split
    )