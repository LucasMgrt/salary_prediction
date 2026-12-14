import pandas as pd

from salary_prediction.jobs.evaluation import METRIC_NAMES, comparison_table, compute_confusion, compute_metrics


def test_metric_output_structure():
    y_true = pd.Series(["<=50k", ">50k", ">50k", "<=50k"])
    y_pred = pd.Series(["<=50k", ">50k", "<=50k", "<=50k"])

    metrics = compute_metrics(y_true, y_pred)

    assert tuple(metrics) == METRIC_NAMES
    assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in metrics.values())
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5


def test_confusion_matrix_order():
    y_true = pd.Series(["<=50k", ">50k", ">50k"])
    y_pred = pd.Series(["<=50k", ">50k", "<=50k"])

    # rows = truth, columns = prediction, order [<=50k, >50k]
    assert compute_confusion(y_true, y_pred) == [[1, 0], [1, 1]]


def test_comparison_table_ranks_best_first():
    table = comparison_table({"a": {"f1": 0.6}, "b": {"f1": 0.7}})

    assert table.index.tolist() == ["b", "a"]
