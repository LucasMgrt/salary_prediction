"""Constants shared across the package."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CATALOG_PATH = PROJECT_ROOT / "confs" / "data_catalog.yaml"

DEFAULT_DATASET = "adult"
UNKNOWN_VALUE = "?"
NEGATIVE_LABEL = "<=50k"
POSITIVE_LABEL = ">50k"
LABELS = [NEGATIVE_LABEL, POSITIVE_LABEL]

# MLflow server started by `make compose-up`
TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"
DEFAULT_TRACKING_URI = "http://localhost:5050"

STAGING_ALIAS = "staging"
CHAMPION_ALIAS = "champion"
