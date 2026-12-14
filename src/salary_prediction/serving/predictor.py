"""Prediction interface around the saved pipeline."""

import mlflow
import pandas as pd
from mlflow import MlflowClient
from pandera.errors import SchemaErrors
from sklearn.pipeline import Pipeline

from salary_prediction.commons.constants import POSITIVE_LABEL
from salary_prediction.commons.exceptions import InvalidInputError
from salary_prediction.jobs.preprocessing import build_inference_schema, normalize_text


class SalaryPredictor:
    """Validate inputs, apply the saved pipeline and return labels with probabilities.

    The pipeline is only used for inference: it is never refitted here.

    Attributes:
        model (Pipeline): Fitted preprocessing + model pipeline.
        features (list[str]): Columns required by the model.
        model_name (str): Registered model name.
        model_version (str): Registered model version.
        metadata (dict[str, str]): Traceability tags of the model version.
    """

    model: Pipeline
    features: list[str]
    model_name: str
    model_version: str
    metadata: dict[str, str]

    def __init__(
        self,
        model: Pipeline,
        features: list[str],
        model_name: str = "local",
        model_version: str = "unknown",
        metadata: dict[str, str] | None = None,
    ) -> None:
        """Wrap a fitted pipeline.

        Args:
            model (Pipeline): Fitted preprocessing + model pipeline.
            features (list[str]): Columns required by the model.
            model_name (str): Registered model name.
            model_version (str): Registered model version.
            metadata (dict[str, str] | None): Traceability tags of the model version.
        """
        self.model = model
        self.features = features
        self.model_name = model_name
        self.model_version = model_version
        self.metadata = metadata or {}
        self._schema = build_inference_schema(features)

    @classmethod
    def from_registry(cls, name: str, alias: str, features: list[str]) -> "SalaryPredictor":
        """Load the model version behind a registry alias.

        Args:
            name (str): Registered model name.
            alias (str): Alias to serve, e.g. ``champion``.
            features (list[str]): Columns required by the model.

        Returns:
            SalaryPredictor: Ready-to-use predictor.
        """
        version = MlflowClient().get_model_version_by_alias(name, alias)
        model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
        return cls(model, features, name, str(version.version), dict(version.tags))

    def _prepare(self, data: pd.DataFrame | dict | list[dict]) -> pd.DataFrame:
        frame = pd.DataFrame([data]) if isinstance(data, dict) else pd.DataFrame(data)
        missing = [col for col in self.features if col not in frame.columns]
        if missing:
            raise InvalidInputError(f"Missing features: {missing}")

        frame = normalize_text(frame[self.features])
        try:
            return self._schema.validate(frame, lazy=True)
        except SchemaErrors as err:
            cases = err.failure_cases[["column", "check", "failure_case"]].drop_duplicates()
            raise InvalidInputError(f"Invalid values: {cases.to_dict(orient='records')}") from err

    def predict(self, data: pd.DataFrame | dict | list[dict]) -> list[dict[str, object]]:
        """Predict the salary class of one or several people.

        Args:
            data (pd.DataFrame | dict | list[dict]): Records with the model features
                (dataset column names, e.g. ``education-num``).

        Returns:
            list[dict[str, object]]: One ``{"label", "probability_over_50k"}`` per record.

        Raises:
            InvalidInputError: If a feature is missing or has an invalid value.
        """
        frame = self._prepare(data)
        labels = self.model.predict(frame)
        positive_col = list(self.model.classes_).index(POSITIVE_LABEL)
        proba = self.model.predict_proba(frame)[:, positive_col]
        return [
            {"label": str(label), "probability_over_50k": round(float(p), 4)}
            for label, p in zip(labels, proba, strict=True)
        ]
