"""Clean and validate the census data."""

import numpy as np
import pandas as pd
import pandera.pandas as pa

from salary_prediction.commons.constants import LABELS, UNKNOWN_VALUE

CATEGORIES = {
    "workclass": [
        "federal-gov",
        "local-gov",
        "private",
        "self-emp-inc",
        "self-emp-not-inc",
        "state-gov",
        "without-pay",
        "never-worked",
    ],
    "education": [
        "preschool",
        "1st-4th",
        "5th-6th",
        "7th-8th",
        "9th",
        "10th",
        "11th",
        "12th",
        "hs-grad",
        "some-college",
        "assoc-voc",
        "assoc-acdm",
        "bachelors",
        "masters",
        "prof-school",
        "doctorate",
    ],
    "marital-status": [
        "divorced",
        "married-af-spouse",
        "married-civ-spouse",
        "married-spouse-absent",
        "never-married",
        "separated",
        "widowed",
    ],
    "occupation": [
        "adm-clerical",
        "armed-forces",
        "craft-repair",
        "exec-managerial",
        "farming-fishing",
        "handlers-cleaners",
        "machine-op-inspct",
        "other-service",
        "priv-house-serv",
        "prof-specialty",
        "protective-serv",
        "sales",
        "tech-support",
        "transport-moving",
    ],
    "relationship": ["husband", "not-in-family", "other-relative", "own-child", "unmarried", "wife"],
    "race": ["amer-indian-eskimo", "asian-pac-islander", "black", "other", "white"],
    "sex": ["female", "male"],
}


def normalize_text(df: pd.DataFrame) -> pd.DataFrame:
    """Strip column names and text values, and lowercase the text.

    Args:
        df (pd.DataFrame): Input data.

    Returns:
        pd.DataFrame: Normalized copy.
    """
    out = df.copy()
    out.columns = out.columns.str.strip()
    text_cols = out.select_dtypes(exclude="number").columns
    out[text_cols] = out[text_cols].apply(lambda col: col.str.strip().str.lower())
    return out


def normalize_labels(labels: pd.Series) -> pd.Series:
    """Map raw salary labels (``' >50K.'``, ``'<=50K'``...) to ``>50k`` / ``<=50k``.

    Args:
        labels (pd.Series): Raw labels.

    Returns:
        pd.Series: Normalized labels.
    """
    return labels.str.strip().str.lower().str.rstrip(".")


def clean_census(df: pd.DataFrame, target: str = "salary") -> pd.DataFrame:
    """Baseline cleaning used before the split.

    '?' is an unknown value, rows with a missing value are dropped, then duplicates.

    Args:
        df (pd.DataFrame): Raw census data.
        target (str): Target column name.

    Returns:
        pd.DataFrame: Cleaned data with a fresh index.
    """
    out = normalize_text(df)
    out[target] = normalize_labels(out[target])
    out = out.replace(UNKNOWN_VALUE, np.nan)
    return out.dropna().drop_duplicates().reset_index(drop=True)


def _feature_columns() -> dict[str, pa.Column]:
    known = pa.Check(lambda s: ~s.isin([UNKNOWN_VALUE, ""]), error="unknown or empty value")
    return {
        "age": pa.Column(int, pa.Check.in_range(17, 90)),
        "workclass": pa.Column(str, pa.Check.isin(CATEGORIES["workclass"])),
        "fnlgt": pa.Column(int, pa.Check.gt(0)),
        "education": pa.Column(str, pa.Check.isin(CATEGORIES["education"])),
        "education-num": pa.Column(int, pa.Check.in_range(1, 16)),
        "marital-status": pa.Column(str, pa.Check.isin(CATEGORIES["marital-status"])),
        "occupation": pa.Column(str, pa.Check.isin(CATEGORIES["occupation"])),
        "relationship": pa.Column(str, pa.Check.isin(CATEGORIES["relationship"])),
        "race": pa.Column(str, pa.Check.isin(CATEGORIES["race"])),
        "sex": pa.Column(str, pa.Check.isin(CATEGORIES["sex"])),
        "capital-gain": pa.Column(int, pa.Check.in_range(0, 99999)),
        "capital-loss": pa.Column(int, pa.Check.ge(0)),
        "hours-per-week": pa.Column(int, pa.Check.in_range(1, 99)),
        "native-country": pa.Column(str, [known, pa.Check.str_length(min_value=2)]),
    }


def build_census_schema(target: str = "salary") -> pa.DataFrameSchema:
    """Schema of the cleaned training data (features + target, no duplicates).

    Args:
        target (str): Target column name.

    Returns:
        pa.DataFrameSchema: Strict schema.
    """
    columns = _feature_columns()
    columns[target] = pa.Column(str, pa.Check.isin(LABELS))
    return pa.DataFrameSchema(
        columns=columns,
        checks=pa.Check(lambda d: ~d.duplicated(), error="duplicate rows"),
        strict=True,
        name="census_cleaned",
    )


def build_inference_schema(features: list[str]) -> pa.DataFrameSchema:
    """Schema of a prediction request, restricted to the model features.

    Args:
        features (list[str]): Columns the model needs.

    Returns:
        pa.DataFrameSchema: Schema that ignores extra columns.
    """
    columns = _feature_columns()
    return pa.DataFrameSchema({name: columns[name] for name in features}, name="census_inference")


def validate_census(df: pd.DataFrame, target: str = "salary") -> pd.DataFrame:
    """Validate cleaned data and stop on any failure.

    Args:
        df (pd.DataFrame): Cleaned data.
        target (str): Target column name.

    Returns:
        pd.DataFrame: The same data when valid.

    Raises:
        pandera.errors.SchemaErrors: With every failing check, when the data is invalid.
    """
    return build_census_schema(target).validate(df, lazy=True)
