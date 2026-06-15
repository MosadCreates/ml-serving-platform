import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from threading import Lock

logger = logging.getLogger(__name__)


class PredictionLogger:
    def __init__(
        self,
        backend: str = "local",
        local_path: str = "logs/predictions/",
        gcs_bucket: Optional[str] = None,
        gcs_prefix: str = "prediction_logs/",
        flush_interval_seconds: int = 30,
        max_records_per_file: int = 10000,
    ):
        self.backend = backend
        self.local_path = local_path
        self.gcs_bucket = gcs_bucket
        self.gcs_prefix = gcs_prefix
        self.flush_interval_seconds = flush_interval_seconds
        self.max_records_per_file = max_records_per_file

        self._buffer: list[dict] = []
        self._buffer_lock = Lock()
        self._last_flush = time.time()
        self._record_count = 0

        if backend == "local":
            Path(local_path).mkdir(parents=True, exist_ok=True)
            logger.info(f"Prediction log directory: {local_path}")

    def log(
        self,
        features: list,
        prediction: int,
        probability: Optional[float],
        model_version: str,
        request_id: str,
        ab_cohort: Optional[str] = None,
        latency_ms: Optional[float] = None,
    ):
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "model_version": model_version,
            "ab_cohort": ab_cohort,
            "prediction": prediction,
            "probability": probability,
            "features": features,
            "latency_ms": latency_ms,
        }

        with self._buffer_lock:
            self._buffer.append(entry)
            self._record_count += 1

        should_flush = (
            len(self._buffer) >= self.max_records_per_file
            or (time.time() - self._last_flush) >= self.flush_interval_seconds
        )

        if should_flush:
            self.flush()

    def flush(self):
        with self._buffer_lock:
            if not self._buffer:
                return
            batch = self._buffer
            self._buffer = []
            self._last_flush = time.time()

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"predictions_{timestamp}_{self._record_count}.jsonl"

        if self.backend == "local":
            self._write_local(batch, filename)
        elif self.backend == "gcs":
            self._write_gcs(batch, filename)
        else:
            self._write_local(batch, filename)

    def _write_local(self, batch: list[dict], filename: str):
        filepath = os.path.join(self.local_path, filename)
        try:
            with open(filepath, "w") as f:
                for entry in batch:
                    f.write(json.dumps(entry) + "\n")
            logger.debug(f"Wrote {len(batch)} predictions to {filepath}")
        except Exception as e:
            logger.error(f"Failed to write prediction log to {filepath}: {e}")

    def _write_gcs(self, batch: list[dict], filename: str):
        try:
            from google.cloud import storage

            client = storage.Client()
            bucket = client.bucket(self.gcs_bucket)
            blob_path = f"{self.gcs_prefix}{filename}"
            blob = bucket.blob(blob_path)

            lines = "\n".join(json.dumps(entry) for entry in batch)
            blob.upload_from_string(lines)
            logger.debug(f"Uploaded {len(batch)} predictions to gs://{self.gcs_bucket}/{blob_path}")
        except Exception as e:
            logger.warning(f"GCS upload failed, falling back to local: {e}")
            self._write_local(batch, f"gcs_fallback_{filename}")

    def close(self):
        logger.info(f"Flushing {len(self._buffer)} remaining prediction log entries...")
        self.flush()
