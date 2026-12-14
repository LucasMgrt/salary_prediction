"""Project specific exceptions."""


class ConfigError(Exception):
    """Raised when the dataset catalog is missing or incomplete."""


class InvalidInputError(Exception):
    """Raised when prediction input does not match the expected features."""


class ModelNotLoadedError(Exception):
    """Raised when the prediction service has no model to serve."""


class PromotionError(Exception):
    """Raised when a registered model fails the staging checks."""
