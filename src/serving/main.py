import logging
import os
import time
import json
from typing import Optional, List, Any
from contextlib import asynccontextmanager

import yaml
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import mlflow
from src.serving.model_loader import ModelLoader, ModelLoadError
from src.serving.metrics import (
    PrometheusMiddleware,
    metrics_response,
    prediction_distribution,
    ab_requests_total,
    ab_prediction_distribution,
    error_count,
)
from src.serving.prediction_logger import PredictionLogger
from src.serving.ab_router import ABRouter, Cohort

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Globals (initialised during lifespan)
# ---------------------------------------------------------------------------
model_loader: Optional[ModelLoader] = None
prediction_logger: Optional[PredictionLogger] = None
ab_router: Optional[ABRouter] = None
serving_config: dict = {}
_start_time: float = time.time()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    features: list = Field(..., description="List of feature values in order")
    request_id: Optional[str] = Field(None, description="Client-provided request ID for A/B routing")


class _BaseModel(BaseModel):
    model_config = {"protected_namespaces": ()}


class PredictResponse(_BaseModel):
    prediction: int
    probability: Optional[float] = None
    model_version: str
    model_version_id: Optional[int] = None
    request_id: str
    ab_cohort: Optional[str] = None
    latency_ms: float


class HealthResponse(_BaseModel):
    status: str
    version: str
    uptime_seconds: float
    model_loaded: bool
    model_version: Optional[str] = None
    model_version_id: Optional[int] = None


class ModelInfoResponse(_BaseModel):
    model_name: str
    version_tag: str
    model_version: Optional[int] = None
    run_id: Optional[str] = None
    loaded_at: Optional[float] = None
    uptime_seconds: Optional[float] = None
    is_stale: bool = False


class ErrorResponse(_BaseModel):
    error: str
    detail: Optional[str] = None


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------
def _resolve_env_vars(obj):
    import re
    if isinstance(obj, str):
        pattern = r"\$\{([^}:-]+)(?::-([^}]*))?\}"
        return re.sub(pattern, lambda m: os.environ.get(m.group(1), m.group(2) or ""), obj)
    elif isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_vars(v) for v in obj]
    return obj


def load_serving_config(config_path: str = "configs/serving.yaml") -> dict:
    with open(config_path) as f:
        config = yaml.safe_load(f)

    config = _resolve_env_vars(config)

    config.setdefault("model", {}).setdefault("version_tag", os.environ.get("MODEL_VERSION_TAG", "production"))
    config.setdefault("model", {}).setdefault("fallback_version_tag", "staging")
    config.setdefault("model", {}).setdefault("cache_ttl_seconds", int(os.environ.get("MODEL_CACHE_TTL_SECONDS", "300")))
    config.setdefault("model", {}).setdefault("registry_uri", os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    config.setdefault("model", {}).setdefault("model_name", "adult_income_classifier")
    config.setdefault("general", {}).setdefault("host", "0.0.0.0")
    config.setdefault("general", {}).setdefault("port", 8000)
    config.setdefault("general", {}).setdefault("log_level", os.environ.get("LOG_LEVEL", "INFO"))
    config.setdefault("prediction_logging", {}).setdefault("backend", "local")
    config.setdefault("prediction_logging", {}).setdefault("local_path", "logs/predictions/")
    config.setdefault("prediction_logging", {}).setdefault("flush_interval_seconds", 30)
    config.setdefault("prediction_logging", {}).setdefault("max_records_per_file", 10000)

    return config


def init_ab_router(config: dict) -> Optional[ABRouter]:
    ab_config = config.get("ab_testing", {})
    if not ab_config.get("enabled", True):
        logger.info("A/B testing disabled")
        return None

    cohorts_data = ab_config.get("cohorts", {})
    cohorts = []
    for name, cfg in cohorts_data.items():
        cohorts.append(Cohort(
            name=cfg.get("name", name),
            model_version=cfg.get("model_version", "v1"),
            traffic_share=float(cfg.get("traffic_share", 0.5)),
            label=cfg.get("label", name),
        ))

    if not cohorts:
        logger.info("No A/B cohorts configured")
        return None

    canary_steps = ab_config.get("rollout", {}).get("canary_steps", [])
    if not canary_steps:
        canary_steps = None

    router = ABRouter(
        cohorts=cohorts,
        strategy=ab_config.get("split_strategy", "deterministic_hash"),
        hash_key=ab_config.get("hash_key", "x-request-id"),
        seed=ab_config.get("seed", 42),
        canary_steps=canary_steps,
    )
    return router


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_loader, prediction_logger, ab_router, serving_config

    config_path = os.environ.get("SERVING_CONFIG", "configs/serving.yaml")
    serving_config = load_serving_config(config_path)

    logging.basicConfig(
        level=getattr(logging, serving_config["general"]["log_level"].upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("Starting model server...")

    # Initialise model loader (lazy — retries on first /predict if MLflow unavailable)
    model_cfg = serving_config["model"]
    try:
        model_loader = ModelLoader(
            model_name=model_cfg["model_name"],
            version_tag=model_cfg["version_tag"],
            fallback_tag=model_cfg.get("fallback_version_tag", "staging"),
            cache_ttl_seconds=model_cfg["cache_ttl_seconds"],
            tracking_uri=model_cfg["registry_uri"],
            request_timeout_seconds=5,
            lazy=True,
        )
        logger.info("Model loader initialised (lazy — will load on first request)")
    except Exception as e:
        logger.warning(f"Model loader init failed: {e}")
        model_loader = None

    # Initialise prediction logger
    log_cfg = serving_config["prediction_logging"]
    prediction_logger = PredictionLogger(
        backend=log_cfg.get("backend", "local"),
        local_path=log_cfg.get("local_path", "logs/predictions/"),
        gcs_bucket=log_cfg.get("gcs_bucket"),
        gcs_prefix=log_cfg.get("gcs_prefix", "prediction_logs/"),
        flush_interval_seconds=log_cfg.get("flush_interval_seconds", 30),
        max_records_per_file=log_cfg.get("max_records_per_file", 10000),
    )

    # Initialise A/B router
    ab_router = init_ab_router(serving_config)

    logger.info("Model server startup complete")
    yield
    logger.info("Shutting down model server...")
    if prediction_logger:
        prediction_logger.close()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="ML Model Serving Platform",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(PrometheusMiddleware)


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
@app.exception_handler(ModelLoadError)
async def model_load_error_handler(request: Request, exc: ModelLoadError):
    error_count.labels(endpoint=request.url.path, error_type="ModelLoadError").inc()
    return JSONResponse(
        status_code=503,
        content={"error": "Model unavailable", "detail": str(exc)},
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception):
    error_count.labels(endpoint=request.url.path, error_type="InternalError").inc()
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
async def health():
    if model_loader and model_loader.is_loaded:
        meta = model_loader.metadata
        return HealthResponse(
            status="ok",
            version="1.0.0",
            uptime_seconds=time.time() - _start_time,
            model_loaded=True,
            model_version=meta.get("version_tag"),
            model_version_id=meta.get("model_version"),
        )
    return HealthResponse(
        status="degraded",
        version="1.0.0",
        uptime_seconds=time.time() - _start_time,
        model_loaded=False,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    if model_loader is None or not model_loader.is_loaded:
        return ModelInfoResponse(model_name="", version_tag="", is_stale=False)

    meta = model_loader.metadata
    return ModelInfoResponse(
        model_name=meta.get("model_name", ""),
        version_tag=meta.get("version_tag", ""),
        model_version=meta.get("model_version"),
        run_id=meta.get("run_id"),
        loaded_at=meta.get("loaded_at"),
        uptime_seconds=meta.get("uptime_seconds"),
        is_stale=meta.get("is_stale", False),
    )


@app.get("/metrics")
async def metrics():
    return metrics_response()


def _ensure_model_loaded():
    global model_loader
    if model_loader is not None and model_loader.is_loaded:
        return True
    if model_loader is None:
        model_cfg = serving_config.get("model", {})
        try:
            model_loader = ModelLoader(
                model_name=model_cfg["model_name"],
                version_tag=model_cfg["version_tag"],
                fallback_tag=model_cfg.get("fallback_version_tag", "staging"),
                cache_ttl_seconds=model_cfg["cache_ttl_seconds"],
                tracking_uri=model_cfg["registry_uri"],
                request_timeout_seconds=10,
            )
            return True
        except ModelLoadError as e:
            model_loader = None
            logger.warning(f"Model load failed: {e}")
            return False
    if not model_loader.is_loaded and model_loader._load_error:
        try:
            model_loader.load()
            return model_loader.is_loaded
        except ModelLoadError as e:
            logger.warning(f"Model load retry failed: {e}")
            return False
    return False


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    start_time = time.time()

    if not _ensure_model_loaded():
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Refresh model if cache is stale
    model_loader.refresh_if_stale()

    # Resolve A/B cohort
    request_id = request.request_id or f"req-{int(time.time() * 1e6)}"
    cohort_name = None
    model_version_tag = model_loader.metadata.get("version_tag", "production")
    model_version_id = model_loader.metadata.get("model_version")

    if ab_router is not None:
        cohort_name, model_version_tag = ab_router.get_version_for_request(request_id)
        ab_requests_total.labels(version=model_version_tag, cohort=cohort_name).inc()

    # Convert features to numpy array
    try:
        features_array = np.array([request.features], dtype=np.float64)
    except (ValueError, TypeError) as e:
        error_count.labels(endpoint="/predict", error_type="InvalidFeatures").inc()
        raise HTTPException(status_code=400, detail=f"Invalid features: {e}")

    # Predict
    try:
        predictions, probabilities = model_loader.predict(features_array)
    except Exception as e:
        error_count.labels(endpoint="/predict", error_type="PredictionFailed").inc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    prediction = int(predictions[0])
    probability = float(probabilities[0][1]) if probabilities is not None else None

    # Track prediction distribution
    prediction_distribution.labels(
        model_version=model_version_tag,
        prediction_class=str(prediction),
    ).inc()
    if ab_router is not None:
        ab_prediction_distribution.labels(
            version=model_version_tag,
            prediction_class=str(prediction),
        ).inc()

    # Log prediction
    latency_ms = (time.time() - start_time) * 1000
    if prediction_logger:
        prediction_logger.log(
            features=request.features,
            prediction=prediction,
            probability=probability,
            model_version=model_version_tag,
            request_id=request_id,
            ab_cohort=cohort_name,
            latency_ms=latency_ms,
        )

    return PredictResponse(
        prediction=prediction,
        probability=probability,
        model_version=model_version_tag,
        model_version_id=model_version_id,
        request_id=request_id,
        ab_cohort=cohort_name,
        latency_ms=round(latency_ms, 2),
    )


@app.post("/reload")
async def reload_model():
    if model_loader is None:
        raise HTTPException(status_code=503, detail="Model loader not initialised")
    try:
        model_loader.reload()
        return {"status": "ok", "message": "Model reloaded", "metadata": model_loader.metadata}
    except ModelLoadError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/ab/config")
async def ab_config():
    if ab_router is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "cohorts": ab_router.get_cohort_summary(),
    }


@app.post("/ab/update")
async def ab_update(cohort_name: str, traffic_share: float):
    if ab_router is None:
        raise HTTPException(status_code=400, detail="A/B testing not configured")
    if traffic_share < 0.0 or traffic_share > 1.0:
        raise HTTPException(status_code=400, detail="traffic_share must be between 0.0 and 1.0")
    ab_router.update_traffic_split(cohort_name, traffic_share)
    return {"status": "ok", "cohorts": ab_router.get_cohort_summary()}


@app.post("/ab/canary/start")
async def canary_start():
    if ab_router is None:
        raise HTTPException(status_code=400, detail="A/B testing not configured")
    result = ab_router.start_canary()
    return result


@app.get("/ab/canary/status")
async def canary_status():
    if ab_router is None:
        return {"enabled": False}
    return ab_router.check_canary()


@app.post("/ab/canary/advance")
async def canary_advance():
    if ab_router is None:
        raise HTTPException(status_code=400, detail="A/B testing not configured")
    return ab_router.advance_canary()


@app.post("/ab/canary/rollback")
async def canary_rollback(reason: str = "manual"):
    if ab_router is None:
        raise HTTPException(status_code=400, detail="A/B testing not configured")
    return ab_router.rollback_canary(reason=reason)
