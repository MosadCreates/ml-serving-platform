#!/usr/bin/env python3
"""
Drift Scheduler — Runs drift detection on a configurable cron schedule.

This script is designed to run as:
    1. A standalone process with an internal scheduler
    2. A Kubernetes CronJob (via cron schedule in config)
    3. A one-shot job (triggered by drift_detector.py via webhook)

Usage:
    # Run once immediately:
    python src/drift/drift_scheduler.py --config configs/drift.yaml

    # Run as a continuous scheduler:
    python src/drift/drift_scheduler.py --config configs/drift.yaml --daemon

    # Run with Prometheus metrics server:
    python src/drift/drift_scheduler.py --config configs/drift.yaml --prometheus-port 8001
"""

import argparse
import json
import logging
import os
import re
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml

from src.drift.drift_detector import DriftDetector

logger = logging.getLogger(__name__)

# Prometheus metrics (lazy initialised)
_metrics_initialised = False


def init_prometheus_metrics():
    global _metrics_initialised
    if _metrics_initialised:
        return

    try:
        from prometheus_client import Gauge, Counter, start_http_server

        global drift_detected_gauge, feature_psi_gauge, drift_run_counter, drift_run_duration

        drift_detected_gauge = Gauge(
            "drift_detected",
            "Drift detection status (1 = drift detected, 0 = no drift)",
            labelnames=["model_version"],
        )

        feature_psi_gauge = Gauge(
            "feature_psi_score",
            "PSI score per feature for drift detection",
            labelnames=["feature"],
        )

        drift_run_counter = Counter(
            "drift_runs_total",
            "Total number of drift detection runs",
            labelnames=["status"],
        )

        drift_run_duration = Gauge(
            "drift_run_duration_seconds",
            "Duration of the last drift detection run in seconds",
        )

        _metrics_initialised = True
        logger.info("Prometheus metrics registered")
    except ImportError:
        logger.warning("prometheus_client not available — metrics disabled")


def update_prometheus_metrics(report: dict, duration_seconds: float):
    init_prometheus_metrics()
    if not _metrics_initialised:
        return

    summary = report.get("summary", {})
    model_version = report.get("model_version", "unknown")

    drift_detected_gauge.labels(model_version=model_version).set(
        1 if summary.get("drift_detected", False) else 0
    )

    for feature, details in report.get("feature_psi_scores", {}).items():
        feature_psi_gauge.labels(feature=feature).set(details.get("psi_score", 0))

    status = "drift" if summary.get("drift_detected", False) else "ok"
    drift_run_counter.labels(status=status).inc()
    drift_run_duration.set(duration_seconds)


def trigger_retraining_job(report: dict, config: dict):
    """Trigger a retraining Kubernetes Job or HTTP webhook when drift is detected."""
    retrain_config = config.get("retraining_trigger", {})
    if not retrain_config.get("enabled", True):
        logger.info("Retraining trigger disabled")
        return

    trigger_type = retrain_config.get("type", "webhook")
    webhook_url = retrain_config.get("webhook_url", "")

    if trigger_type == "webhook" and webhook_url:
        try:
            import requests

            payload = {
                "event": "drift_detected",
                "timestamp": report.get("timestamp"),
                "model_version": report.get("model_version", "unknown"),
                "summary": {
                    "features_with_drift": report.get("summary", {}).get("features_with_drift", 0),
                    "aggregate_psi": report.get("summary", {}).get("aggregate_psi", 0),
                    "drift_detected_features": report.get("summary", {}).get("drift_detected_features", []),
                },
                "report_path": report.get("report_path", ""),
            }

            resp = requests.post(webhook_url, json=payload, timeout=30)
            logger.info(f"Retraining trigger sent to {webhook_url} (status={resp.status_code})")
        except Exception as e:
            logger.warning(f"Failed to trigger retraining webhook: {e}")
    else:
        logger.info("No retraining trigger configured. Set retraining_trigger.webhook_url.")


def run_drift_check(config: dict, report_dir: str) -> dict:
    """Run a single drift detection check and return the report."""
    start_time = time.time()

    detector = DriftDetector(config)

    ref_config = config.get("reference", {})
    detector.load_reference(ref_config.get("path", "artifacts/reference_statistics.json"))

    window_hours = config.get("detection", {}).get("window_hours", 24)
    detector.load_prediction_logs(window_hours=window_hours)

    report = detector.check_drift()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(report_dir, f"drift_report_{timestamp}.json")
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    report["report_path"] = report_path

    duration = time.time() - start_time
    logger.info(f"Drift check completed in {duration:.2f}s — report saved to {report_path}")

    update_prometheus_metrics(report, duration)

    return report


def parse_cron_interval(cron_expr: str) -> int:
    """Parse a simple cron expression to sleep interval in seconds."""
    parts = cron_expr.strip().split()
    if len(parts) < 5:
        logger.warning(f"Invalid cron expression: {cron_expr}, defaulting to 6h")
        return 6 * 3600

    minute = parts[0]
    hour = parts[1]

    if hour.startswith("*/"):
        interval_hours = int(hour[2:])
        return interval_hours * 3600
    elif minute == "0" and hour == "0":
        return 24 * 3600
    else:
        logger.info(f"Cron '{cron_expr}' — checking every hour")
        return 3600


def main():
    parser = argparse.ArgumentParser(description="Drift Detection Scheduler")
    parser.add_argument(
        "--config", type=str, default="configs/drift.yaml",
        help="Path to drift detection configuration",
    )
    parser.add_argument(
        "--daemon", action="store_true",
        help="Run as a continuous daemon (not one-shot)",
    )
    parser.add_argument(
        "--prometheus-port", type=int, default=8001,
        help="Prometheus HTTP metrics server port",
    )
    parser.add_argument(
        "--report-dir", type=str, default=None,
        help="Directory to save drift reports",
    )
    parser.add_argument(
        "--trigger-retrain", action="store_true",
        help="Trigger retraining webhook if drift detected",
    )
    parser.add_argument(
        "--once", action="store_true",
        help="Run once and exit (overrides --daemon)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Resolve env vars in config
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

    report_dir = args.report_dir or config.get("output", {}).get("report_dir", "reports/drift/")

    # Start Prometheus metrics server
    if args.prometheus_port:
        try:
            from prometheus_client import start_http_server
            start_http_server(args.prometheus_port)
            logger.info(f"Prometheus metrics server on port {args.prometheus_port}")
        except Exception as e:
            logger.warning(f"Failed to start Prometheus server: {e}")

    init_prometheus_metrics()

    if args.once:
        report = run_drift_check(config, report_dir)
        if args.trigger_retrain and report.get("summary", {}).get("drift_detected", False):
            trigger_retraining_job(report, config)
        sys.exit(42 if report.get("summary", {}).get("drift_detected") else 0)

    if not args.daemon:
        logger.info("Running one-shot drift check (use --daemon for continuous)")
        report = run_drift_check(config, report_dir)
        if args.trigger_retrain:
            trigger_retraining_job(report, config)
        sys.exit(42 if report.get("summary", {}).get("drift_detected") else 0)

    # Daemon mode: run on cron schedule
    logger.info("Starting drift detection daemon...")
    cron_expr = config.get("scheduling", {}).get("cron_schedule", "0 */6 * * *")
    sleep_seconds = parse_cron_interval(cron_expr)
    logger.info(f"Drift check schedule: every {sleep_seconds // 3600}h (cron: {cron_expr})")

    # Handle graceful shutdown
    shutdown = False

    def handle_signal(sig, frame):
        nonlocal shutdown
        logger.info(f"Received signal {sig}, shutting down...")
        shutdown = True

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    while not shutdown:
        try:
            report = run_drift_check(config, report_dir)
            if report.get("summary", {}).get("drift_detected", False):
                logger.warning("Drift detected! Triggering retraining...")
                trigger_retraining_job(report, config)

            logger.info(f"Next check in {sleep_seconds // 3600}h ({sleep_seconds}s)")
            for _ in range(sleep_seconds // 5):
                if shutdown:
                    break
                time.sleep(5)

        except KeyboardInterrupt:
            logger.info("Interrupted, shutting down")
            break
        except Exception as e:
            logger.exception(f"Drift check failed: {e}")
            time.sleep(60)

    logger.info("Drift scheduler stopped")


if __name__ == "__main__":
    main()
