"""Metrics and model comparison."""

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from salary_prediction.commons.constants import LABELS, POSITIVE_LABEL

METRIC_NAMES = ("accuracy", "precision", "recall", "f1")


def compute_metrics(y_true: pd.Series, y_pred: pd.Series, pos_label: str = POSITIVE_LABEL) -> dict[str, float]:
    """Accuracy, precision, recall and F1 for the positive label.

    Args:
        y_true (pd.Series): True labels.
        y_pred (pd.Series): Predicted labels.
        pos_label (str): Positive class.

    Returns:
        dict[str, float]: One value per name of ``METRIC_NAMES``.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
    }


def compute_confusion(y_true: pd.Series, y_pred: pd.Series) -> list[list[int]]:
    """Confusion matrix with rows = truth and columns = prediction, in ``LABELS`` order.

    Args:
        y_true (pd.Series): True labels.
        y_pred (pd.Series): Predicted labels.

    Returns:
        list[list[int]]: 2x2 matrix.
    """
    return confusion_matrix(y_true, y_pred, labels=LABELS).tolist()


def comparison_table(results: dict[str, dict[str, float]], sort_by: str = "f1") -> pd.DataFrame:
    """Compare models on their metrics, best first.

    Args:
        results (dict[str, dict[str, float]]): Metrics per model name.
        sort_by (str): Metric used to rank the models.

    Returns:
        pd.DataFrame: One row per model.
    """
    return pd.DataFrame(results).T.sort_values(sort_by, ascending=False)
