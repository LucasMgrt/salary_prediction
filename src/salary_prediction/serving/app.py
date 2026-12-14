"""FastAPI prediction service."""

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel, Field

from salary_prediction.commons.constants import CHAMPION_ALIAS
from salary_prediction.commons.exceptions import InvalidInputError, ModelNotLoadedError
from salary_prediction.commons.utils import get_tracking_uri
from salary_prediction.io.config_loader import load_dataset_catalog
from salary_prediction.serving.predictor import SalaryPredictor


class CensusRecord(BaseModel):
    """One person to score. Field names use underscores instead of dataset hyphens.

    Attributes:
        age (int): Age in years.
        workclass (str): Employer type, e.g. ``private``.
        education_num (int): Education level from 1 to 16.
        marital_status (str): Marital status.
        occupation (str): Occupation.
        relationship (str): Role in the household.
        race (str): Race as recorded by the census.
        sex (str): ``female`` or ``male``.
        capital_gain (int): Capital gains in USD.
        capital_loss (int): Capital losses in USD.
        hours_per_week (int): Weekly working hours.
        native_country (str): Country of origin.
    """

    age: int = Field(ge=17, le=90)
    workclass: str
    education_num: int = Field(ge=1, le=16)
    marital_status: str
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int = Field(ge=0, le=99999)
    capital_loss: int = Field(ge=0)
    hours_per_week: int = Field(ge=1, le=99)
    native_country: str = Field(min_length=2)

    def to_features(self) -> dict[str, object]:
        """Convert to the dataset column names expected by the pipeline.

        Returns:
            dict[str, object]: Features keyed by dataset column name.
        """
        return {key.replace("_", "-"): value for key, value in self.model_dump().items()}


class PredictionRequest(BaseModel):
    """Batch of records to score.

    Attributes:
        records (list[CensusRecord]): Between 1 and 1000 records.
    """

    records: list[CensusRecord] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    """Prediction for one record.

    Attributes:
        label (str): ``<=50k`` or ``>50k``.
        probability_over_50k (float): Probability of the ``>50k`` class.
    """

    label: str
    probability_over_50k: float


class PredictionResponse(BaseModel):
    """Predictions with the model that produced them.

    Attributes:
        model_name (str): Registered model name.
        model_version (str): Registered model version.
        predictions (list[Prediction]): One prediction per record, in input order.
    """

    model_name: str
    model_version: str
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    """Service status.

    Attributes:
        status (str): ``ok`` when a model is loaded, ``degraded`` otherwise.
        model_loaded (bool): Whether a model is available.
        model_version (str | None): Served version, if any.
    """

    status: str
    model_loaded: bool
    model_version: str | None


def _load_default_predictor() -> SalaryPredictor | None:
    catalog = load_dataset_catalog()
    features = list(catalog.training.numeric_features) + list(catalog.training.categorical_features)
    name = str(catalog.mlflow.registered_model_name)
    try:
        import mlflow

        mlflow.set_tracking_uri(get_tracking_uri())
        predictor = SalaryPredictor.from_registry(name, CHAMPION_ALIAS, features)
    except Exception as err:  # the service still starts and reports itself as degraded
        logger.error(f"Could not load {name}@{CHAMPION_ALIAS}: {err}")
        return None
    logger.info(f"Serving {name} v{predictor.model_version}")
    return predictor


def _get_predictor(request: Request) -> SalaryPredictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise ModelNotLoadedError("No model loaded. Train and promote a model, then restart the service.")
    return predictor


def health(request: Request) -> HealthResponse:
    """Health check.

    Args:
        request (Request): Incoming request.

    Returns:
        HealthResponse: Service status.
    """
    predictor = request.app.state.predictor
    return HealthResponse(
        status="ok" if predictor else "degraded",
        model_loaded=predictor is not None,
        model_version=predictor.model_version if predictor else None,
    )


def model_metadata(request: Request) -> dict[str, object]:
    """Metadata of the served model (version, dataset version, git commit...).

    Args:
        request (Request): Incoming request.

    Returns:
        dict[str, object]: Model name, version, features and registry tags.
    """
    predictor = _get_predictor(request)
    return {
        "model_name": predictor.model_name,
        "model_version": predictor.model_version,
        "features": predictor.features,
        "tags": predictor.metadata,
    }


def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    """Score a batch of records.

    Args:
        payload (PredictionRequest): Records to score.
        request (Request): Incoming request.

    Returns:
        PredictionResponse: Labels and probabilities with the model version.
    """
    predictor = _get_predictor(request)
    results = predictor.predict([record.to_features() for record in payload.records])
    logger.info(f"predict | model v{predictor.model_version} | {len(results)} record(s)")
    return PredictionResponse(
        model_name=predictor.model_name,
        model_version=predictor.model_version,
        predictions=[Prediction.model_validate(result) for result in results],
    )


async def _invalid_input_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


async def _no_model_handler(request: Request, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


async def _log_requests(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(f"{request.method} {request.url.path} -> {response.status_code} ({elapsed_ms:.1f} ms)")
    return response


def create_app(predictor: SalaryPredictor | None = None) -> FastAPI:
    """Build the API. Loads the ``champion`` model from MLflow when no predictor is given.

    Args:
        predictor (SalaryPredictor | None): Predictor to serve, mainly for tests.

    Returns:
        FastAPI: Application.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.predictor = predictor if predictor is not None else _load_default_predictor()
        yield

    app = FastAPI(title="Salary prediction", version="0.1.0", lifespan=lifespan)
    app.state.predictor = predictor
    app.middleware("http")(_log_requests)
    app.add_exception_handler(InvalidInputError, _invalid_input_handler)
    app.add_exception_handler(ModelNotLoadedError, _no_model_handler)
    app.get("/health", response_model=HealthResponse)(health)
    app.get("/model")(model_metadata)
    app.post("/predict", response_model=PredictionResponse)(predict)
    return app
