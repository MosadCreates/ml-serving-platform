import logging
import os
import time
import threading
from typing import Optional, Any, Tuple

import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


class ModelLoadError(Exception):
    pass


class ModelLoader:
    def __init__(
        self,
        model_name: str,
        version_tag: str = "production",
        fallback_tag: str = "staging",
        cache_ttl_seconds: int = 300,
        tracking_uri: Optional[str] = None,
        request_timeout_seconds: int = 10,
        lazy: bool = False,
    ):
        self.model_name = model_name
        self.version_tag = version_tag
        self.fallback_tag = fallback_tag
        self.cache_ttl_seconds = cache_ttl_seconds

        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT_SECONDS", str(request_timeout_seconds))
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

        self._model: Any = None
        self._model_version: Optional[int] = None
        self._model_run_id: Optional[str] = None
        self._loaded_at: float = 0.0
        self._metadata: dict = {}
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None

        if not lazy:
            self.load()

    def _get_model_uri_by_alias(self, alias: str) -> Optional[str]:
        try:
            client = MlflowClient()
            mv = client.get_model_version_by_alias(self.model_name, alias)
            if mv is None:
                logger.warning(f"No model version found for alias '{alias}'")
                return None
            self._model_version = mv.version
            self._model_run_id = mv.run_id
            logger.info(f"Found model '{self.model_name}' version {mv.version} with alias '{alias}'")
            return f"models:/{self.model_name}@{alias}"
        except Exception as e:
            logger.warning(f"Failed to get model URI by alias '{alias}': {e}")
            return None

    def _load_model_from_uri(self, model_uri: str) -> Any:
        try:
            model = mlflow.sklearn.load_model(model_uri)
            logger.info(f"Model loaded from {model_uri}")
            return model
        except Exception as e:
            raise ModelLoadError(f"Failed to load model from {model_uri}: {e}") from e

    def load(self) -> None:
        logger.info(
            f"Loading model '{self.model_name}' with tag '{self.version_tag}' "
            f"(fallback: '{self.fallback_tag}')"
        )

        model_uri = self._get_model_uri_by_alias(self.version_tag)

        if model_uri is None and self.fallback_tag:
            logger.warning(f"Primary tag '{self.version_tag}' not found, trying fallback '{self.fallback_tag}'")
            model_uri = self._get_model_uri_by_alias(self.fallback_tag)

        if model_uri is None:
            raise ModelLoadError(
                f"Could not find model '{self.model_name}' with any configured alias"
            )

        self._model = self._load_model_from_uri(model_uri)
        self._loaded_at = time.time()

        self._metadata = {
            "model_name": self.model_name,
            "version_tag": self.version_tag,
            "model_version": self._model_version,
            "run_id": self._model_run_id,
            "loaded_at": self._loaded_at,
            "model_uri": model_uri,
        }
        logger.info(f"Model loaded successfully: {self._metadata}")

    def reload(self) -> None:
        logger.info("Forcing model reload...")
        self.load()

    def is_stale(self) -> bool:
        return (time.time() - self._loaded_at) > self.cache_ttl_seconds

    def refresh_if_stale(self) -> bool:
        if self.is_stale():
            logger.info("Model cache is stale, reloading...")
            try:
                self.load()
                return True
            except ModelLoadError as e:
                logger.error(f"Stale reload failed, using cached model: {e}")
                return False
        return False

    def predict(self, features: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self._model is None:
            raise ModelLoadError("No model loaded")

        predictions = self._model.predict(features)
        probabilities = None
        if hasattr(self._model, "predict_proba"):
            probabilities = self._model.predict_proba(features)
        return predictions, probabilities

    @property
    def model(self) -> Any:
        return self._model

    @property
    def metadata(self) -> dict:
        return {
            **self._metadata,
            "uptime_seconds": time.time() - self._loaded_at,
            "is_stale": self.is_stale(),
        }

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
