import pytest
from fastapi.testclient import TestClient

from salary_prediction.commons.exceptions import InvalidInputError
from salary_prediction.serving.app import create_app
from salary_prediction.serving.predictor import SalaryPredictor

from ..conftest import FEATURES


@pytest.fixture
def predictor(fitted_pipeline):
    return SalaryPredictor(fitted_pipeline, FEATURES, model_name="salary_prediction", model_version="3")


@pytest.fixture
def client(predictor):
    with TestClient(create_app(predictor)) as test_client:
        yield test_client


def test_predictor_accepts_dict_and_dataframe(predictor, clean_sample):
    one = predictor.predict(clean_sample[FEATURES].iloc[0].to_dict())
    many = predictor.predict(clean_sample.head(5))

    assert len(one) == 1 and len(many) == 5
    assert one[0]["label"] in {"<=50k", ">50k"}
    assert 0.0 <= one[0]["probability_over_50k"] <= 1.0


def test_predictor_rejects_missing_feature(predictor, clean_sample):
    with pytest.raises(InvalidInputError, match="age"):
        predictor.predict(clean_sample.drop(columns="age").head(1))


def test_predictor_rejects_invalid_value(predictor, clean_sample):
    with pytest.raises(InvalidInputError):
        predictor.predict(clean_sample.head(1).assign(sex="unknown"))


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True, "model_version": "3"}


def test_predict_returns_label_probability_and_version(client, api_record):
    response = client.post("/predict", json={"records": [api_record, api_record]})

    body = response.json()
    assert response.status_code == 200
    assert body["model_version"] == "3"
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["label"] in {"<=50k", ">50k"}


def test_predict_rejects_bad_input(client, api_record):
    assert client.post("/predict", json={"records": [{**api_record, "age": 10}]}).status_code == 422
    assert client.post("/predict", json={"records": [{**api_record, "sex": "robot"}]}).status_code == 422
    assert client.post("/predict", json={"records": []}).status_code == 422


def test_service_without_model_is_degraded():
    app = create_app()
    client = TestClient(app)  # no context manager: the registry is not contacted

    assert client.get("/health").json()["status"] == "degraded"
    assert client.post("/predict", json={"records": []}).status_code == 422
    assert client.get("/model").status_code == 503
