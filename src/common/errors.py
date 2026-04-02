class ServiceError(Exception):
    """Base application exception."""


class RegistryError(ServiceError):
    """Registry operation failure."""


class ModelNotFoundError(RegistryError):
    """Requested model version is unavailable."""


class ModelLoadError(ServiceError):
    """Model artifact could not be loaded."""


class PredictionError(ServiceError):
    """Prediction failed."""


class ValidationError(ServiceError):
    """Training validation failed."""
