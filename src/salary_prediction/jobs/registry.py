"""Model Registry: register, check in staging, promote."""

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from salary_prediction.commons.constants import CHAMPION_ALIAS, STAGING_ALIAS
from salary_prediction.commons.exceptions import PromotionError
from salary_prediction.jobs.evaluation import compute_metrics

MODEL_LIMITATIONS = (
    "Binary classifier (<=50k / >50k) trained on the 1994 US Census Adult dataset. "
    "Limitations: data is 30 years old and US-centric, incomes are not adjusted for inflation; "
    "rows with unknown values were dropped, so people with missing workclass/occupation are under-represented; "
    "features include sensitive attributes (race, sex) and may reproduce historical biases; "
    "recall on >50k is about 0.66, so roughly one high income out of three is missed at the 0.5 threshold. "
    "Not suitable for decisions about individuals (credit, hiring) without a fairness review."
)


def register_model(model_uri: str, name: str, tags: dict[str, str]) -> str:
    """Register a logged model, document it and give it the staging alias.

    Args:
        model_uri (str): URI returned when the model was logged.
        name (str): Registered model name.
        tags (dict[str, str]): Traceability tags (dataset version, git commit...).

    Returns:
        str: New model version.
    """
    client = MlflowClient()
    version = mlflow.register_model(model_uri, name, tags=tags).version
    client.update_model_version(name, version, description=MODEL_LIMITATIONS)
    client.set_registered_model_alias(name, STAGING_ALIAS, version)
    return str(version)


def run_staging_checks(
    name: str, x_test: pd.DataFrame, y_test: pd.Series, expected_pred: np.ndarray, min_f1: float
) -> dict[str, float]:
    """Load the staging model from the registry and check it before promotion.

    Checks: the model loads, its predictions match the training run exactly
    (reproducibility), probabilities are valid and F1 reaches the threshold.

    Args:
        name (str): Registered model name.
        x_test (pd.DataFrame): Test features.
        y_test (pd.Series): Test target.
        expected_pred (np.ndarray): Predictions of the in-memory pipeline on ``x_test``.
        min_f1 (float): Minimum F1 required to promote.

    Returns:
        dict[str, float]: Test metrics of the staging model.

    Raises:
        PromotionError: If a check fails.
    """
    model = mlflow.sklearn.load_model(f"models:/{name}@{STAGING_ALIAS}")
    pred = model.predict(x_test)
    if not np.array_equal(pred, expected_pred):
        raise PromotionError("Registered model does not reproduce the training predictions")

    proba = model.predict_proba(x_test)
    if not np.allclose(proba.sum(axis=1), 1.0):
        raise PromotionError("Probabilities do not sum to 1")

    metrics = compute_metrics(y_test, pd.Series(pred, index=y_test.index))
    if metrics["f1"] < min_f1:
        raise PromotionError(f"F1 {metrics['f1']:.4f} below the promotion threshold {min_f1}")
    return metrics


def promote_to_champion(name: str, version: str) -> None:
    """Give the production alias to a version that passed staging.

    Args:
        name (str): Registered model name.
        version (str): Version to promote.
    """
    client = MlflowClient()
    client.set_registered_model_alias(name, CHAMPION_ALIAS, version)
    client.set_model_version_tag(name, version, "staging_checks", "passed")
