#!/usr/bin/env python3
"""
Drift Detection Module — Population Stability Index (PSI)

Mathematical definition of PSI (Population Stability Index):

    PSI = Σ  (P_i - Q_i) × ln(P_i / Q_i)
           i

Where:
    P_i = proportion of actual (recent) samples in bin i
    Q_i = proportion of expected (reference) samples in bin i
    bins are computed from the reference distribution (typically 10 deciles)

Interpretation:
    PSI < 0.1   → No significant change (stable distribution)
    0.1 ≤ PSI < 0.2 → Moderate drift (investigate)
    PSI ≥ 0.2   → Severe drift (trigger retraining)

Why PSI over KS-test for production ML monitoring:
    1. PSI is a univariate measure that works on any distribution shape,
       while KS-test assumes continuous distributions
    2. PSI naturally handles categorical features via proportion comparison,
       KS-test requires continuous data
    3. PSI is additive across bins (easier to debug which bins contribute)
    4. PSI is well-calibrated with standard industry thresholds (0.1, 0.2)
       that translate directly to business decisions
    5. PSI is not affected by sample size inflation — KS-test's p-value
       becomes sensitive with large samples, flagging trivial drift

Usage:
    python src/drift/drift_detector.py --config configs/drift.yaml
"""

import argparse
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import re

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# Default feature definitions (matching training pipeline)
NUMERIC_FEATURES = [
    "age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week",
]
CATEGORICAL_FEATURES = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    bin_strategy: str = "quantile",
    epsilon: float = 1e-6,
) -> float:
    """
    Compute Population Stability Index between expected and actual distributions.

    Args:
        expected: Reference distribution (training data)
        actual: Current distribution (production data)
        n_bins: Number of bins for discretisation
        bin_strategy: 'quantile' (equal frequency) or 'uniform' (equal width)
        epsilon: Small constant to avoid log(0)

    Returns:
        PSI score (float)
    """
    if len(expected) == 0 or len(actual) == 0:
        logger.warning("Empty input to compute_psi — returning 0")
        return 0.0

    # Handle NaN values
    expected = expected[~np.isnan(expected)] if np.issubdtype(expected.dtype, np.number) else expected
    actual = actual[~np.isnan(actual)] if np.issubdtype(actual.dtype, np.number) else actual

    if len(expected) == 0 or len(actual) == 0:
        return 0.0

    # Compute bin edges from reference distribution
    if bin_strategy == "quantile":
        bin_edges = np.percentile(expected, np.linspace(0, 100, n_bins + 1))
    elif bin_strategy == "uniform":
        bin_edges = np.linspace(expected.min(), expected.max(), n_bins + 1)
    else:
        raise ValueError(f"Unknown bin strategy: {bin_strategy}")

    # Ensure unique edges (handle edge case of constant feature)
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 2:
        bin_edges = np.array([expected.min() - epsilon, expected.max() + epsilon])

    # Compute bin proportions
    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    # Convert to proportions (with epsilon to avoid division by zero)
    expected_pct = expected_counts / max(len(expected), 1)
    actual_pct = actual_counts / max(len(actual), 1)

    # Add epsilon where zero to keep log finite
    expected_pct = np.clip(expected_pct, epsilon, 1 - epsilon)
    actual_pct = np.clip(actual_pct, epsilon, 1 - epsilon)

    # Compute PSI
    psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))

    return float(psi)


def compute_psi_categorical(
    expected: np.ndarray,
    actual: np.ndarray,
    epsilon: float = 1e-6,
) -> float:
    """
    Compute PSI for categorical features using category proportion comparison.

    For categorical features, each unique category acts as a natural "bin".
    """
    expected_series = pd.Series(expected).astype(str)
    actual_series = pd.Series(actual).astype(str)

    all_categories = set(expected_series.unique()) | set(actual_series.unique())

    expected_counts = expected_series.value_counts()
    actual_counts = actual_series.value_counts()

    psi = 0.0
    for cat in all_categories:
        p = expected_counts.get(cat, 0) / max(len(expected_series), 1)
        q = actual_counts.get(cat, 0) / max(len(actual_series), 1)

        p = max(p, epsilon)
        q = max(q, epsilon)

        psi += (q - p) * np.log(q / p)

    return float(psi)


class DriftDetector:
    def __init__(self, config: dict):
        config = self._resolve_config(config)
        self.config = config
        self.detection_config = config.get("detection", {})
        self.feature_config = config.get("features", {})
        self.reference_config = config.get("reference", {})
        self.log_config = config.get("prediction_logs", {})
        self.output_config = config.get("output", {})
        self.alert_config = config.get("alerting", {})

        self.psi_threshold = float(self.detection_config.get("psi_threshold", 0.20))
        self.aggregate_threshold = float(self.detection_config.get("psi_aggregate_threshold", 0.15))
        self.n_bins = int(self.detection_config.get("n_bins", 10))
        self.bin_strategy = self.detection_config.get("bin_strategy", "quantile")
        self.window_hours = int(self.detection_config.get("window_hours", 24))
        self.min_samples = int(self.detection_config.get("min_samples", 100))

        self.numeric_features = self.feature_config.get("numeric", NUMERIC_FEATURES)
        self.categorical_features = self.feature_config.get("categorical", CATEGORICAL_FEATURES)

        self.reference_statistics: Optional[dict] = None
        self.prediction_logs: Optional[pd.DataFrame] = None
        self.drift_report: Optional[dict] = None

    @staticmethod
    def _resolve_config(obj):
        if isinstance(obj, str):
            return re.sub(
                r"\$\{([^}:-]+)(?::-([^}]*))?\}",
                lambda m: os.environ.get(m.group(1), m.group(2) or ""), obj,
            )
        elif isinstance(obj, dict):
            return {k: DriftDetector._resolve_config(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [DriftDetector._resolve_config(v) for v in obj]
        return obj

    # -----------------------------------------------------------------------
    # Reference distribution loading
    # -----------------------------------------------------------------------
    def load_reference(self, path: Optional[str] = None) -> dict:
        path = path or self.reference_config.get("path", "artifacts/reference_statistics.json")
        if not os.path.exists(path):
            logger.warning(f"Reference file not found at {path}")
            fallback_gcs = self.reference_config.get("fallback_gcs_bucket")
            if fallback_gcs:
                logger.info(f"Attempting GCS fallback from {fallback_gcs}")
                path = self._download_from_gcs(path)
            else:
                raise FileNotFoundError(f"Reference statistics not found: {path}")

        with open(path) as f:
            self.reference_statistics = json.load(f)
        logger.info(f"Loaded reference statistics from {path}")
        logger.info(f"  Samples: {self.reference_statistics['metadata']['n_samples']}")
        logger.info(f"  Classes: {self.reference_statistics['metadata']['class_distribution']}")
        return self.reference_statistics

    def _download_from_gcs(self, local_path: str) -> str:
        try:
            from google.cloud import storage

            bucket_name = self.reference_config["fallback_gcs_bucket"]
            gcs_key = self.reference_config.get("fallback_gcs_key", "artifacts/reference_statistics.json")

            client = storage.Client()
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(gcs_key)
            blob.download_to_filename(local_path)
            logger.info(f"Downloaded reference from gs://{bucket_name}/{gcs_key}")
            return local_path
        except Exception as e:
            raise FileNotFoundError(f"GCS download failed: {e}")

    # -----------------------------------------------------------------------
    # Prediction log loading
    # -----------------------------------------------------------------------
    def load_prediction_logs(self, window_hours: Optional[int] = None) -> pd.DataFrame:
        window_hours = window_hours or self.window_hours
        backend = self.log_config.get("backend", "local")

        if backend == "local":
            logs = self._load_local_logs(window_hours)
        elif backend == "gcs":
            logs = self._load_gcs_logs(window_hours)
        else:
            logs = self._load_local_logs(window_hours)

        if logs.empty:
            logger.warning("No prediction logs found in the specified window")
            return pd.DataFrame()

        logger.info(f"Loaded {len(logs)} prediction log entries from the last {window_hours}h")
        self.prediction_logs = logs
        return logs

    def _load_local_logs(self, window_hours: int) -> pd.DataFrame:
        log_dir = self.log_config.get("local_path", "logs/predictions/")
        file_pattern = self.log_config.get("file_pattern", "*.jsonl")

        path = Path(log_dir)
        if not path.exists():
            logger.warning(f"Prediction log directory not found: {log_dir}")
            return pd.DataFrame()

        records = []
        cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)

        for filepath in path.glob(file_pattern):
            try:
                with open(filepath) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        record = json.loads(line)
                        ts = record.get("timestamp", "")
                        try:
                            record_ts = datetime.fromisoformat(ts)
                            if record_ts >= cutoff:
                                records.append(record)
                        except (ValueError, TypeError):
                            records.append(record)
            except Exception as e:
                logger.warning(f"Error reading {filepath}: {e}")

        if not records:
            return pd.DataFrame()
        return pd.DataFrame(records)

    def _load_gcs_logs(self, window_hours: int) -> pd.DataFrame:
        try:
            from google.cloud import storage

            bucket_name = self.log_config.get("gcs_bucket", "")
            prefix = self.log_config.get("gcs_prefix", "prediction_logs/")

            client = storage.Client()
            bucket = client.bucket(bucket_name)
            blobs = bucket.list_blobs(prefix=prefix)

            cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)
            records = []

            for blob in blobs:
                if blob.name.endswith(".jsonl"):
                    content = blob.download_as_text()
                    for line in content.splitlines():
                        if not line.strip():
                            continue
                        record = json.loads(line)
                        ts = record.get("timestamp", "")
                        try:
                            record_ts = datetime.fromisoformat(ts)
                            if record_ts >= cutoff:
                                records.append(record)
                        except (ValueError, TypeError):
                            records.append(record)

            if not records:
                return pd.DataFrame()
            return pd.DataFrame(records)
        except Exception as e:
            logger.warning(f"GCS log loading failed: {e}")
            return pd.DataFrame()

    # -----------------------------------------------------------------------
    # PSI computation
    # -----------------------------------------------------------------------
    def compute_feature_psi(self, feature_name: str, expected_values: np.ndarray, actual_values: np.ndarray) -> float:
        if feature_name in self.numeric_features:
            return compute_psi(
                expected_values, actual_values,
                n_bins=self.n_bins,
                bin_strategy=self.bin_strategy,
            )
        elif feature_name in self.categorical_features:
            return compute_psi_categorical(expected_values, actual_values)
        else:
            logger.warning(f"Unknown feature type for '{feature_name}', treating as numeric")
            return compute_psi(expected_values, actual_values, n_bins=self.n_bins)

    def compute_aggregate_score(self, feature_psi_scores: Dict[str, float]) -> float:
        scores = list(feature_psi_scores.values())
        if not scores:
            return 0.0
        return float(np.mean(scores))

    # -----------------------------------------------------------------------
    # Drift check
    # -----------------------------------------------------------------------
    def check_drift(self) -> dict:
        if self.reference_statistics is None:
            raise ValueError("Reference statistics not loaded. Call load_reference() first.")

        if self.prediction_logs is None or self.prediction_logs.empty:
            logger.warning("No prediction logs loaded. Returning empty drift report.")
            return self._build_empty_report("No prediction data available")

        logs = self.prediction_logs

        # Check minimum sample requirement
        if len(logs) < self.min_samples:
            msg = f"Insufficient samples: {len(logs)} < {self.min_samples}"
            logger.warning(msg)
            return self._build_empty_report(msg)

        # Extract features from prediction logs
        if "features" not in logs.columns:
            msg = "Prediction logs do not contain 'features' column"
            logger.warning(msg)
            return self._build_empty_report(msg)

        # Parse features (stored as list in the log)
        feature_logs = logs["features"].tolist()
        if not feature_logs or not isinstance(feature_logs[0], (list, tuple)):
            msg = "Features column does not contain list data"
            logger.warning(msg)
            return self._build_empty_report(msg)

        # Convert to DataFrame with feature names
        n_features_expected = len(self.numeric_features) + len(self.categorical_features)
        feature_names = self.numeric_features + self.categorical_features
        df_actual = pd.DataFrame(feature_logs, columns=feature_names[:len(feature_logs[0])])

        # Compute PSI per feature
        feature_psi_scores = {}
        feature_details = {}
        drift_detected_features = []

        for feature in feature_names:
            if feature not in df_actual.columns:
                continue

            actual_values = df_actual[feature].dropna().values

            if feature in self.numeric_features:
                ref_stats = self.reference_statistics.get("numeric_features", {}).get(feature, {})
                ref_hist = ref_stats.get("histogram", {})
                # Generate expected values from reference histogram
                expected_values = self._generate_expected_from_stats(ref_stats, len(actual_values))
                if expected_values is None:
                    continue
            elif feature in self.categorical_features:
                ref_stats = self.reference_statistics.get("categorical_features", {}).get(feature, {})
                expected_values = self._generate_categorical_expected(ref_stats, len(actual_values))
                if expected_values is None:
                    continue
            else:
                continue

            psi_score = self.compute_feature_psi(feature, expected_values, actual_values)
            feature_psi_scores[feature] = psi_score
            feature_details[feature] = {
                "psi_score": round(psi_score, 6),
                "threshold": self.psi_threshold,
                "is_drift": psi_score > self.psi_threshold,
                "n_expected": len(expected_values),
                "n_actual": len(actual_values),
                "expected_mean": float(np.mean(expected_values)) if len(expected_values) > 0 else None,
                "actual_mean": float(np.mean(actual_values)) if len(actual_values) > 0 else None,
            }

            if psi_score > self.psi_threshold:
                drift_detected_features.append(feature)

        aggregate_psi = self.compute_aggregate_score(feature_psi_scores)
        drift_detected_aggregate = aggregate_psi > self.aggregate_threshold

        # Build report
        self.drift_report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "window_hours": self.window_hours,
            "model_version": self._get_model_version_from_logs(logs),
            "summary": {
                "total_features_checked": len(feature_psi_scores),
                "features_with_drift": len(drift_detected_features),
                "drift_detected_features": drift_detected_features,
                "aggregate_psi": round(aggregate_psi, 6),
                "aggregate_threshold": self.aggregate_threshold,
                "drift_detected_aggregate": drift_detected_aggregate,
                "drift_detected": len(drift_detected_features) > 0 or drift_detected_aggregate,
                "n_samples_analyzed": len(logs),
                "psi_threshold": self.psi_threshold,
            },
            "feature_psi_scores": feature_details,
            "distribution_summary": {
                "reference_n": self.reference_statistics["metadata"]["n_samples"],
                "reference_classes": self.reference_statistics["metadata"].get("class_distribution", {}),
                "actual_n": len(logs),
                "actual_prediction_distribution": self._get_prediction_distribution(logs),
            },
        }

        self._log_drift_summary()
        return self.drift_report

    def _generate_expected_from_stats(self, stats: dict, n: int) -> Optional[np.ndarray]:
        if not stats:
            return None
        hist = stats.get("histogram", {})
        counts = hist.get("counts", [])
        edges = hist.get("edges", [])

        if len(counts) == 0 or len(edges) < 2:
            mean = stats.get("mean", 0)
            std = stats.get("std", 1)
            return np.random.default_rng(42).normal(mean, max(std, 0.001), n)

        # Generate samples from the histogram distribution
        bin_probs = np.array(counts) / max(sum(counts), 1)
        bin_indices = np.random.default_rng(42).choice(len(bin_probs), size=n, p=bin_probs)

        samples = []
        for idx in bin_indices:
            low = edges[idx]
            high = edges[idx + 1]
            samples.append(np.random.default_rng(42).uniform(low, high))

        return np.array(samples)

    def _generate_categorical_expected(self, stats: dict, n: int) -> Optional[np.ndarray]:
        if not stats:
            return None
        value_counts = stats.get("value_counts", {})
        if not value_counts:
            return None

        categories = list(value_counts.keys())
        counts = np.array(list(value_counts.values()), dtype=float)
        probs = counts / max(counts.sum(), 1)

        return np.random.default_rng(42).choice(categories, size=n, p=probs)

    def _get_model_version_from_logs(self, logs: pd.DataFrame) -> str:
        if "model_version" in logs.columns:
            versions = logs["model_version"].dropna().unique()
            if len(versions) > 0:
                return ", ".join(str(v) for v in versions)
        return "unknown"

    def _get_prediction_distribution(self, logs: pd.DataFrame) -> dict:
        if "prediction" in logs.columns:
            dist = logs["prediction"].value_counts().to_dict()
            return {str(k): int(v) for k, v in dist.items()}
        return {}

    # -----------------------------------------------------------------------
    # Report handling
    # -----------------------------------------------------------------------
    def _build_empty_report(self, reason: str) -> dict:
        self.drift_report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "window_hours": self.window_hours,
            "model_version": "unknown",
            "summary": {
                "total_features_checked": 0,
                "features_with_drift": 0,
                "drift_detected": False,
                "n_samples_analyzed": 0,
                "error": reason,
            },
            "feature_psi_scores": {},
            "distribution_summary": {},
        }
        return self.drift_report

    def save_report(self, path: Optional[str] = None):
        if self.drift_report is None:
            logger.warning("No drift report to save")
            return

        path = path or os.path.join(
            self.output_config.get("report_dir", "reports/drift/"),
            f"drift_report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json",
        )
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(self.drift_report, f, indent=2, default=str)
        logger.info(f"Drift report saved to {path}")

        # Upload to GCS if configured
        if self.output_config.get("save_to_gcs", False):
            self._upload_report_to_gcs(path)

    def _upload_report_to_gcs(self, local_path: str):
        try:
            from google.cloud import storage

            bucket_name = self.config.get("upload", {}).get("gcs_bucket", "")
            prefix = self.output_config.get("gcs_report_prefix", "drift_reports/")
            blob_key = f"{prefix}{os.path.basename(local_path)}"

            client = storage.Client()
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(blob_key)
            blob.upload_from_filename(local_path)
            logger.info(f"Uploaded drift report to gs://{bucket_name}/{blob_key}")
        except Exception as e:
            logger.warning(f"GCS report upload failed: {e}")

    def _log_drift_summary(self):
        if self.drift_report is None:
            return
        summary = self.drift_report["summary"]
        if summary["drift_detected"]:
            logger.warning(
                f"DRIFT DETECTED — {summary['features_with_drift']}/{summary['total_features_checked']} "
                f"features drifting. Aggregate PSI: {summary['aggregate_psi']:.4f} "
                f"(threshold: {summary['aggregate_threshold']}). "
                f"Affected features: {summary['drift_detected_features']}"
            )
        else:
            logger.info(
                f"No drift detected. Aggregate PSI: {summary['aggregate_psi']:.4f} "
                f"(threshold: {summary['aggregate_threshold']}). "
                f"{summary['features_with_drift']}/{summary['total_features_checked']} features drifting."
            )

    # -----------------------------------------------------------------------
    # Alerting
    # -----------------------------------------------------------------------
    def send_alert(self):
        if not self.alert_config.get("enabled", True):
            return
        if self.drift_report is None or not self.drift_report["summary"].get("drift_detected", False):
            return

        webhook_url = self.alert_config.get("webhook_url", "")
        if not webhook_url:
            logger.info("No webhook URL configured for drift alerts")
            return

        template = self.alert_config.get("webhook_payload_template", {})
        summary = self.drift_report["summary"]

        for feature, details in self.drift_report.get("feature_psi_scores", {}).items():
            if details.get("is_drift", False):
                payload = {
                    "text": template.get("text", "🚨 Drift Detected!").format(
                        feature=feature,
                        psi_score=details["psi_score"],
                        threshold=details["threshold"],
                        model_version=self.drift_report.get("model_version", "unknown"),
                        timestamp=self.drift_report["timestamp"],
                    )
                }
                self._send_webhook(webhook_url, payload)

    def _send_webhook(self, url: str, payload: dict):
        try:
            import requests
            resp = requests.post(url, json=payload, timeout=10)
            if resp.status_code < 300:
                logger.info(f"Alert sent to {url} (status={resp.status_code})")
            else:
                logger.warning(f"Alert webhook returned {resp.status_code}: {resp.text}")
        except Exception as e:
            logger.warning(f"Failed to send alert webhook: {e}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Drift Detection Pipeline")
    parser.add_argument(
        "--config", type=str, default="configs/drift.yaml",
        help="Path to drift detection configuration file",
    )
    parser.add_argument(
        "--reference", type=str, default=None,
        help="Path to reference statistics JSON (overrides config)",
    )
    parser.add_argument(
        "--window-hours", type=int, default=None,
        help="Number of hours of prediction logs to analyze",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for drift report JSON",
    )
    parser.add_argument(
        "--no-alert", action="store_true",
        help="Skip sending alert webhook",
    )
    parser.add_argument(
        "--prometheus-port", type=int, default=None,
        help="Start Prometheus HTTP server on this port",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Resolve env vars
    def resolve(obj):
        if isinstance(obj, str):
            return re.sub(
                r"\$\{([^}:-]+)(?::-([^}]*))?\}",
                lambda m: os.environ.get(m.group(1), m.group(2) or ""), obj,
            )
        elif isinstance(obj, dict):
            return {k: resolve(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [resolve(v) for v in obj]
        return obj

    config = resolve(config)

    detector = DriftDetector(config)

    # Load reference
    ref_path = args.reference or config.get("reference", {}).get("path")
    detector.load_reference(ref_path)

    # Load prediction logs
    window = args.window_hours or config.get("detection", {}).get("window_hours", 24)
    detector.load_prediction_logs(window_hours=window)

    # Run drift check
    report = detector.check_drift()

    # Save report
    output_path = args.output or config.get("output", {}).get("report_dir", "reports/drift/")
    Path(output_path).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(output_path, f"drift_report_{timestamp}.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Report saved to {report_path}")

    # Send alert
    if not args.no_alert and report.get("summary", {}).get("drift_detected", False):
        detector.send_alert()

    # Export to Prometheus
    if args.prometheus_port:
        from prometheus_client import start_http_server, Gauge
        start_http_server(args.prometheus_port)

        drift_gauge = Gauge("drift_detected", "Drift status", ["model_version"])
        psi_gauge = Gauge("feature_psi_score", "PSI per feature", ["feature"])

        drift_gauge.labels(model_version=report.get("model_version", "unknown")).set(
            1 if report.get("summary", {}).get("drift_detected", False) else 0
        )
        for feature, details in report.get("feature_psi_scores", {}).items():
            psi_gauge.labels(feature=feature).set(details.get("psi_score", 0))

        logger.info(f"Prometheus metrics server on port {args.prometheus_port}")
        try:
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            logger.info("Prometheus server stopped")

    # Exit with status code for automation
    if report.get("summary", {}).get("drift_detected", False):
        logger.info("Drift detected — exiting with code 42")
        exit(42)

    logger.info("No drift detected — exiting with code 0")
    exit(0)


if __name__ == "__main__":
    main()
