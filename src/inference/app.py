import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.common.config import get_settings
from src.common.errors import ModelLoadError, ModelNotFoundError, PredictionError, RegistryError
from src.common.logging import configure_logging
from src.common.registry import LocalModelRegistry
from src.inference.schemas import (
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    ReloadModelRequest,
    ReloadModelResponse,
)
from src.inference.service import ModelManager

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)

registry = LocalModelRegistry(settings.model_registry_path)
model_manager = ModelManager(registry)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Inference service starting.")
    model_manager.load_active_model()
    yield
    logger.info("Inference service shutting down.")


app = FastAPI(title="ML Inference Service", lifespan=lifespan)


@app.exception_handler(ModelNotFoundError)
@app.exception_handler(RegistryError)
@app.exception_handler(ModelLoadError)
@app.exception_handler(PredictionError)
async def service_exception_handler(_: Request, exc: Exception) -> JSONResponse:
    logger.exception("Service error: %s", exc)
    status_code = 404 if isinstance(exc, ModelNotFoundError) else 503
    if isinstance(exc, PredictionError):
        status_code = 500
    return JSONResponse(status_code=status_code, content={"detail": str(exc)})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", active_version=model_manager.active_version)


@app.get("/models", response_model=ModelInfoResponse)
async def list_models() -> ModelInfoResponse:
    return ModelInfoResponse(
        active_version=registry.get_active_version(),
        versions=registry.list_versions(),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest) -> PredictResponse:
    prediction, probability, version = model_manager.predict(request.model_dump())
    return PredictResponse(
        prediction=prediction,
        probability=probability,
        model_version=version,
    )


@app.post("/models/reload", response_model=ReloadModelResponse)
async def reload_model(request: ReloadModelRequest) -> ReloadModelResponse:
    version = model_manager.load_version(request.version)
    registry.set_active_version(version)
    return ReloadModelResponse(status="reloaded", active_version=version)


@app.post("/models/switch", response_model=ReloadModelResponse)
async def switch_model(request: ReloadModelRequest) -> ReloadModelResponse:
    version = model_manager.load_version(request.version)
    registry.set_active_version(version)
    return ReloadModelResponse(status="switched", active_version=version)
