import numpy as np
from sklearn.metrics import classification_report as sklearn_classification_report


CLASS_NAMES = ("Normal", "Attack")


def binary_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | int | list[list[int]]]:
    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if actual.ndim != 1 or predicted.ndim != 1 or len(actual) != len(predicted):
        raise ValueError("Labels and predictions must be aligned one-dimensional arrays")
    if len(actual) == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    if not np.isin(actual, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("Binary labels and predictions must contain only 0 and 1")

    tn = int(np.sum((actual == 0) & (predicted == 0)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    tp = int(np.sum((actual == 1) & (predicted == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1_score = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    negatives = tn + fp
    positives = fn + tp

    return {
        "accuracy": (tn + tp) / len(actual),
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "fpr": fp / negatives if negatives else 0.0,
        "fnr": fn / positives if positives else 0.0,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def binary_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, float]]:
    actual = np.asarray(y_true)
    predicted = np.asarray(y_pred)
    if actual.ndim != 1 or predicted.ndim != 1 or len(actual) != len(predicted):
        raise ValueError("Labels and predictions must be aligned one-dimensional arrays")
    if len(actual) == 0:
        raise ValueError("Cannot create a report for an empty dataset")
    if not np.isin(actual, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("Binary labels and predictions must contain only 0 and 1")

    return sklearn_classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
