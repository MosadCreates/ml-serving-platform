import time
from typing import Callable as Call

from prometheus_client import Counter, Histogram, Gauge, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

request_count = Counter(
    "model_requests_total",
    "Total number of prediction requests",
    labelnames=["endpoint", "method", "status"],
)

request_latency = Histogram(
    "model_request_latency_seconds",
    "Request latency in seconds",
    labelnames=["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

prediction_distribution = Gauge(
    "model_prediction_distribution",
    "Prediction class distribution",
    labelnames=["model_version", "prediction_class"],
)

drift_detected_gauge = Gauge(
    "drift_detected",
    "Drift detection status (1 = drift detected)",
    labelnames=["model_version"],
)

feature_psi_gauge = Gauge(
    "feature_psi_score",
    "PSI score per feature for drift detection",
    labelnames=["feature"],
)

ab_requests_total = Counter(
    "ab_requests_total",
    "A/B test request count",
    labelnames=["version", "cohort"],
)

ab_prediction_distribution = Gauge(
    "ab_prediction_distribution",
    "A/B prediction distribution per version",
    labelnames=["version", "prediction_class"],
)

error_count = Counter(
    "model_errors_total",
    "Total number of prediction errors",
    labelnames=["endpoint", "error_type"],
)


class PrometheusMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Call):
        endpoint = request.url.path
        method = request.method
        start_time = time.time()

        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        except Exception as exc:
            status = "500"
            error_count.labels(endpoint=endpoint, error_type=type(exc).__name__).inc()
            raise
        finally:
            elapsed = time.time() - start_time
            request_count.labels(endpoint=endpoint, method=method, status=status).inc()
            request_latency.labels(endpoint=endpoint).observe(elapsed)


def metrics_response() -> Response:
    return Response(content=generate_latest(), media_type="text/plain; charset=utf-8")
