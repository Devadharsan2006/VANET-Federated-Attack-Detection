import argparse
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def create_model(model_name, y_train, config=None, weight_multiplier=1.0):

    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=-1,
            class_weight={0: 1, 1: 2}
        )

    scale = (
        (y_train == 0).sum() /
        (y_train == 1).sum()
    )

    params = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "min_child_weight": 1,
        "subsample": 1.0,
        "colsample_bytree": 1.0
    }

    if config:
        params.update(config)

    return XGBClassifier(
        **params,
        scale_pos_weight=scale * weight_multiplier,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )


def split_data(X, y, groups, split_type):

    indices = np.arange(len(X))

    if split_type == "random":

        train_val_idx, test_idx = train_test_split(
            indices,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=0.25,
            random_state=42,
            stratify=y.iloc[train_val_idx]
        )

    else:

        first_split = GroupShuffleSplit(
            n_splits=1,
            test_size=0.2,
            random_state=42
        )

        train_val_idx, test_idx = next(
            first_split.split(X, y, groups)
        )

        second_split = GroupShuffleSplit(
            n_splits=1,
            test_size=0.25,
            random_state=42
        )

        train_rel, val_rel = next(
            second_split.split(
                X.iloc[train_val_idx],
                y.iloc[train_val_idx],
                groups.iloc[train_val_idx]
            )
        )

        train_idx = train_val_idx[train_rel]
        val_idx = train_val_idx[val_rel]

    return train_idx, val_idx, test_idx


def evaluate_metrics(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\nAccuracy:", round(accuracy_score(y_true, y_pred), 4))

    print("\nClassification Report:")

    print(classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Malicious"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(cm)

    fpr = fp / (fp + tn) if (fp + tn) else 0
    fnr = fn / (fn + tp) if (fn + tp) else 0

    print("\nFalse Positive Rate:", round(fpr, 4))
    print("False Negative Rate:", round(fnr, 4))


def compare_class_weights(X_train, y_train, X_val, y_val):

    experiments = [1.0, 1.25, 1.5]

    results = []

    best_model = None
    best_weight = None
    best_recall = -1
    best_f1 = -1

    for weight in experiments:

        print(f"\nTraining with weight multiplier: {weight}")

        model = create_model(
            "xgb",
            y_train,
            weight_multiplier=weight
        )

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)[:, 1]

        predictions = (probabilities >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val,
            predictions,
            labels=[0, 1]
        ).ravel()

        recall = recall_score(
            y_val, predictions, zero_division=0
        )

        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        accuracy = accuracy_score(y_val, predictions)

        fpr = fp / (fp + tn) if (fp + tn) else 0

        results.append({
            "weight_multiplier": weight,
            "accuracy": accuracy,
            "malicious_recall": recall,
            "f1": f1,
            "fpr": fpr
        })

        # Maximum allowed validation FPR: 6%
        if fpr <= 0.06:

            if (
                recall > best_recall or
                (recall == best_recall and f1 > best_f1)
            ):

                best_model = model
                best_weight = weight
                best_recall = recall
                best_f1 = f1

    print("\n========== CLASS WEIGHT COMPARISON ==========")

    print(
        pd.DataFrame(results)
        .round(4)
        .to_string(index=False)
    )

    if best_model is None:
        raise ValueError("No model satisfied the 6% FPR limit.")

    print("\nSelected weight multiplier:", best_weight)
    print("Validation recall:", round(best_recall, 4))
    print("Validation F1:", round(best_f1, 4))

    return best_model


def evaluate_model(model_name, split_type):

    # Load temporal dataset
    df = pd.read_csv(
        "data/processed/temporal_features.csv"
    )

    # Create binary labels
    # Normal = 0
    # Attack and Fault = 1
    df["binary_label"] = (
        df["Attack"] != "Normal"
    ).astype(int)

    y = df["binary_label"]

    # Exclude identifiers and target-related columns
    excluded_columns = [
        "binary_label",
        "Attack",
        "Attack_type",
        "class",
        "sender",
        "senderPseudo"
    ]

    X_all = df.drop(columns=excluded_columns)

    groups = df["sender"]

    # Define the three feature configurations
    new_features = [
        "implied_speed",
        "speed_position_mismatch"
    ]

    for feature in new_features:
        if feature not in X_all.columns:
            raise ValueError(
                f"Missing expected feature: {feature}"
            )

    feature_sets = {

        # Model A: Existing features
        "A": X_all.drop(
            columns=new_features
        ),

        # Model B: Existing features + implied speed
        "B": X_all.drop(
            columns=["speed_position_mismatch"]
        ),

        # Model C: Existing features + both new features
        "C": X_all.copy()
    }

    # Generate ONE common split for all three models
    train_idx, val_idx, test_idx = split_data(
        X_all,
        y,
        groups,
        split_type
    )

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]
    y_test = y.iloc[test_idx]

    print("\n========== COMMON DATA SPLIT ==========")
    print("Training samples:", len(train_idx))
    print("Validation samples:", len(val_idx))
    print("Testing samples:", len(test_idx))

    all_results = []

    # Evaluate A, B and C using identical partitions
    for model_name_feature, X in feature_sets.items():

        print("\n" + "=" * 60)
        print(f"MODEL {model_name_feature}")
        print("=" * 60)

        print("Number of features:", X.shape[1])

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]
        X_test = X.iloc[test_idx]

        # Train model
        if model_name == "xgb":

            model = compare_class_weights(
                X_train,
                y_train,
                X_val,
                y_val
            )

        else:

            model = create_model(
                model_name,
                y_train
            )

            model.fit(X_train, y_train)

        # Validation probabilities
        val_probabilities = model.predict_proba(
            X_val
        )[:, 1]

        # Select threshold using validation F1
        thresholds = np.arange(
            0.1, 0.91, 0.05
        )

        threshold_results = []

        for threshold in thresholds:

            predictions = (
                val_probabilities >= threshold
            ).astype(int)

            threshold_results.append({
                "threshold": threshold,
                "f1": f1_score(
                    y_val,
                    predictions,
                    zero_division=0
                )
            })

        threshold_df = pd.DataFrame(
            threshold_results
        )

        best_index = threshold_df["f1"].idxmax()

        best_threshold = threshold_df.loc[
            best_index,
            "threshold"
        ]

        print("\nBest validation threshold:", best_threshold)

        # Final test evaluation
        test_probabilities = model.predict_proba(
            X_test
        )[:, 1]

        test_predictions = (
            test_probabilities >= best_threshold
        ).astype(int)

        print("\n========== TEST RESULTS ==========")

        evaluate_metrics(
            y_test,
            test_predictions
        )

        # Calculate metrics for comparison table
        cm = confusion_matrix(
            y_test,
            test_predictions,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        accuracy = accuracy_score(
            y_test,
            test_predictions
        )

        precision = precision_score(
            y_test,
            test_predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            test_predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            test_predictions,
            zero_division=0
        )

        fpr = fp / (fp + tn) if (fp + tn) else 0

        fnr = fn / (fn + tp) if (fn + tp) else 0

        all_results.append({
            "Model": model_name_feature,
            "Features": X.shape[1],
            "Threshold": best_threshold,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "FPR": fpr,
            "FNR": fnr
        })

    # Final comparison
    results_df = pd.DataFrame(all_results)

    print("\n\n========== FINAL A/B/C COMPARISON ==========")

    print(
        results_df.round(4).to_string(index=False)
    )

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["rf", "xgb"],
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
        args.split
    )
