"""Load the dataset catalog with OmegaConf."""

from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from salary_prediction.commons.constants import DEFAULT_CATALOG_PATH
from salary_prediction.commons.exceptions import ConfigError

REQUIRED_DATASET_KEYS = ("raw_path", "target_column")


def load_dataset_catalog(path: str | Path | None = None) -> DictConfig:
    """Read and check the dataset catalog.

    Args:
        path (str | Path | None): Catalog file. Defaults to ``confs/data_catalog.yaml``
            at the project root.

    Returns:
        DictConfig: Catalog, accessible with attributes (``catalog.datasets.adult.raw_path``).

    Raises:
        ConfigError: If the file is missing or a required key is absent.
    """
    catalog_path = Path(path) if path is not None else DEFAULT_CATALOG_PATH
    if not catalog_path.is_file():
        raise ConfigError(f"Dataset catalog not found: {catalog_path}")

    catalog = OmegaConf.load(catalog_path)
    if not isinstance(catalog, DictConfig) or not catalog.get("datasets"):
        raise ConfigError(f"Missing required key 'datasets' in {catalog_path}")

    for name, dataset in catalog.datasets.items():
        for key in REQUIRED_DATASET_KEYS:
            if OmegaConf.select(dataset, key) is None:
                raise ConfigError(f"Missing required key 'datasets.{name}.{key}' in {catalog_path}")
    return catalog


def get_dataset_config(catalog: DictConfig, name: str) -> DictConfig:
    """Return one dataset entry of the catalog.

    Args:
        catalog (DictConfig): Loaded catalog.
        name (str): Dataset name, e.g. ``adult``.

    Returns:
        DictConfig: Dataset settings.

    Raises:
        ConfigError: If the dataset is not declared.
    """
    if name not in catalog.datasets:
        raise ConfigError(f"Dataset '{name}' not declared in the catalog")
    return catalog.datasets[name]
