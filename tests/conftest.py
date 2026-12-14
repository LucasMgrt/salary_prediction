import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from salary_prediction.jobs.preprocessing import CATEGORIES
from salary_prediction.jobs.training import build_pipeline

NUMERIC = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = ["workclass", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]
FEATURES = NUMERIC + CATEGORICAL


@pytest.fixture
def raw_census() -> pd.DataFrame:
    """Small extract in the raw file format: leading spaces, '?' and a duplicate."""
    rows = [
        [39, " State-gov", 77516, " Bachelors", 13, " Never-married", " Adm-clerical", " Not-in-family",
         " White", " Male", 2174, 0, 40, " United-States", " <=50K"],
        [50, " Self-emp-not-inc", 83311, " Bachelors", 13, " Married-civ-spouse", " Exec-managerial",
         " Husband", " White", " Male", 0, 0, 13, " United-States", " >50K"],
        [38, " ?", 215646, " HS-grad", 9, " Divorced", " ?", " Not-in-family",
         " White", " Male", 0, 0, 40, " United-States", " <=50K"],
        [53, " Private", 234721, " 11th", 7, " Married-civ-spouse", " Handlers-cleaners", " Husband",
         " Black", " Male", 0, 0, 40, " ?", " <=50K"],
        [28, " Private", 338409, " Bachelors", 13, " Married-civ-spouse", " Prof-specialty", " Wife",
         " Black", " Female", 0, 0, 40, " Cuba", " >50K."],
        [28, " Private", 338409, " Bachelors", 13, " Married-civ-spouse", " Prof-specialty", " Wife",
         " Black", " Female", 0, 0, 40, " Cuba", " >50K"],
    ]  # fmt: skip
    columns = [
        "age", " workclass", " fnlgt", " education", " education-num", " marital-status", " occupation",
        " relationship", " race", " sex", " capital-gain", " capital-loss", " hours-per-week",
        " native-country", " salary",
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


@pytest.fixture
def clean_sample() -> pd.DataFrame:
    """Synthetic cleaned dataset: 400 valid rows, label driven by education and hours."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "age": rng.integers(17, 91, n),
            "workclass": rng.choice(CATEGORIES["workclass"], n),
            "fnlgt": rng.integers(10_000, 500_000, n),
            "education": rng.choice(CATEGORIES["education"], n),
            "education-num": rng.integers(1, 17, n),
            "marital-status": rng.choice(CATEGORIES["marital-status"], n),
            "occupation": rng.choice(CATEGORIES["occupation"], n),
            "relationship": rng.choice(CATEGORIES["relationship"], n),
            "race": rng.choice(CATEGORIES["race"], n),
            "sex": rng.choice(CATEGORIES["sex"], n),
            "capital-gain": rng.integers(0, 5000, n),
            "capital-loss": rng.integers(0, 2000, n),
            "hours-per-week": rng.integers(1, 100, n),
            "native-country": rng.choice(["united-states", "mexico", "france"], n),
        }
    )
    score = df["education-num"] + df["hours-per-week"] / 10
    df["salary"] = np.where(score > score.quantile(0.7), ">50k", "<=50k")
    return df


@pytest.fixture
def fitted_pipeline(clean_sample: pd.DataFrame):
    pipeline = build_pipeline(LogisticRegression(max_iter=500), NUMERIC, CATEGORICAL)
    return pipeline.fit(clean_sample[FEATURES], clean_sample["salary"])


@pytest.fixture
def api_record() -> dict:
    return {
        "age": 45,
        "workclass": "Private",
        "education_num": 14,
        "marital_status": "Married-civ-spouse",
        "occupation": "Exec-managerial",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "capital_gain": 0,
        "capital_loss": 0,
        "hours_per_week": 50,
        "native_country": "United-States",
    }
