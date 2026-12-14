import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from salary_prediction.jobs.preprocessing import clean_census, normalize_labels, normalize_text, validate_census


def test_cleaning_removes_missing_and_duplicate_rows(raw_census):
    cleaned = clean_census(raw_census)

    # 6 rows: 2 contain '?', 2 are the same person once labels are normalized
    assert len(cleaned) == 3
    assert not cleaned.isna().any().any()
    assert not cleaned.duplicated().any()
    assert "?" not in cleaned.to_numpy()


def test_salary_labels_are_normalized():
    raw = pd.Series([" <=50K", " >50K", ">50K.", " <=50K. "])

    assert normalize_labels(raw).tolist() == ["<=50k", ">50k", ">50k", "<=50k"]


def test_text_is_trimmed_and_lowercased(raw_census):
    out = normalize_text(raw_census)

    assert "workclass" in out.columns
    assert out.loc[0, "workclass"] == "state-gov"
    assert out["age"].dtype.kind == "i"


def test_schema_accepts_clean_data(raw_census):
    cleaned = clean_census(raw_census)

    assert validate_census(cleaned).equals(cleaned)


def test_schema_rejects_invalid_data(raw_census):
    invalid = clean_census(raw_census)
    invalid.loc[0, "age"] = -5
    invalid.loc[1, "salary"] = "maybe"
    invalid.loc[2, "workclass"] = "?"

    with pytest.raises(SchemaErrors) as err:
        validate_census(invalid)

    failed = set(err.value.failure_cases["column"])
    assert {"age", "salary", "workclass"} <= failed


def test_schema_rejects_duplicates_and_unexpected_columns(raw_census):
    cleaned = clean_census(raw_census)

    with pytest.raises(SchemaErrors):
        validate_census(pd.concat([cleaned, cleaned.head(1)], ignore_index=True))
    with pytest.raises(SchemaErrors):
        validate_census(cleaned.assign(extra=1))
