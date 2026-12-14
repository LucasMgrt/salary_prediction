"""Build, cross-validate and fit the candidate pipelines."""

from dataclasses import dataclass

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from salary_prediction.commons.constants import POSITIVE_LABEL
from salary_prediction.jobs.evaluation import METRIC_NAMES, compute_confusion


@dataclass
class CvResult:
    """Cross-validation outcome of one candidate.

    Attributes:
        metrics (dict[str, float]): Mean and std of each metric over the folds.
        confusion (list[list[int]]): Out-of-fold confusion matrix on the train set.
    """

    metrics: dict[str, float]
    confusion: list[list[int]]


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Scale numeric columns, one-hot encode categorical ones and drop the rest.

    Args:
        numeric (list[str]): Numeric feature names.
        categorical (list[str]): Categorical feature names.

    Returns:
        ColumnTransformer: Unfitted preprocessor.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
    )


def build_pipeline(model: ClassifierMixin, numeric: list[str], categorical: list[str]) -> Pipeline:
    """Preprocessing and model in a single object, fitted and saved together.

    Args:
        model (ClassifierMixin): Unfitted classifier.
        numeric (list[str]): Numeric feature names.
        categorical (list[str]): Categorical feature names.

    Returns:
        Pipeline: Unfitted pipeline.
    """
    return Pipeline([("preprocessing", build_preprocessor(numeric, categorical)), ("model", model)])


def candidate_models(seed: int) -> dict[str, ClassifierMixin]:
    """The models compared in the lab.

    Args:
        seed (int): Random seed.

    Returns:
        dict[str, ClassifierMixin]: Unfitted models by name.
    """
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
    }


def cross_validate_pipeline(
    pipeline: Pipeline, x: pd.DataFrame, y: pd.Series, folds: int, seed: int, pos_label: str = POSITIVE_LABEL
) -> CvResult:
    """Stratified k-fold scores on the training set only.

    Args:
        pipeline (Pipeline): Unfitted pipeline (cloned for each fold).
        x (pd.DataFrame): Training features.
        y (pd.Series): Training target.
        folds (int): Number of folds.
        seed (int): Random seed of the fold shuffling.
        pos_label (str): Positive class.

    Returns:
        CvResult: Metrics and out-of-fold confusion matrix.
    """
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=pos_label, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=pos_label, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=pos_label, zero_division=0),
    }
    scores = cross_validate(pipeline, x, y, cv=cv, scoring=scoring, n_jobs=-1)
    oof_pred = cross_val_predict(pipeline, x, y, cv=cv, n_jobs=-1)

    metrics = {name: float(scores[f"test_{name}"].mean()) for name in METRIC_NAMES}
    metrics |= {f"{name}_std": float(scores[f"test_{name}"].std()) for name in METRIC_NAMES}
    return CvResult(metrics=metrics, confusion=compute_confusion(y, pd.Series(oof_pred, index=y.index)))


def select_best(results: dict[str, CvResult], metric: str = "f1") -> str:
    """Name of the candidate with the highest cross-validation score.

    Args:
        results (dict[str, CvResult]): Results by model name.
        metric (str): Selection metric.

    Returns:
        str: Winning model name.
    """
    return max(results, key=lambda name: results[name].metrics[metric])
