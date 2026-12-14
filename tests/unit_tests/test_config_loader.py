import pytest

from salary_prediction.commons.exceptions import ConfigError
from salary_prediction.io.config_loader import get_dataset_config, load_dataset_catalog


def test_catalog_loads_adult_settings(tmp_path):
    catalog_file = tmp_path / "catalog.yaml"
    catalog_file.write_text(
        """
datasets:
  adult:
    raw_path: data/raw/adult.csv
    target_column: salary
""".strip()
    )

    catalog = load_dataset_catalog(catalog_file)

    assert catalog.datasets.adult.raw_path == "data/raw/adult.csv"
    assert catalog.datasets.adult.target_column == "salary"


def test_default_catalog_is_the_project_one():
    adult = load_dataset_catalog().datasets.adult

    assert adult.raw_path == "data/raw/census.csv"
    assert adult.random_seed == 42
    assert adult.test_size == 0.20


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_dataset_catalog(tmp_path / "nope.yaml")


def test_missing_required_key_raises_clear_error(tmp_path):
    catalog_file = tmp_path / "catalog.yaml"
    catalog_file.write_text("datasets:\n  adult:\n    raw_path: data/raw/adult.csv\n")

    with pytest.raises(ConfigError, match="datasets.adult.target_column"):
        load_dataset_catalog(catalog_file)


def test_missing_datasets_section(tmp_path):
    catalog_file = tmp_path / "catalog.yaml"
    catalog_file.write_text("training:\n  cv_folds: 5\n")

    with pytest.raises(ConfigError, match="datasets"):
        load_dataset_catalog(catalog_file)


def test_unknown_dataset_name():
    with pytest.raises(ConfigError, match="iris"):
        get_dataset_config(load_dataset_catalog(), "iris")
