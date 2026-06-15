#!/usr/bin/env python3
"""
A/B Test Analysis — Statistical comparison of model version cohorts.

Loads prediction logs, groups by cohort/model version, computes per-cohort
metrics, and runs statistical significance tests (chi-squared or proportion z-test).

Usage:
    python src/evaluation/ab_analysis.py --config configs/ab_testing.yaml
    python src/evaluation/ab_analysis.py --log-dir logs/predictions/ --output reports/ab_testing/
"""

import argparse
import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, List, Dict, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy import stats

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        config = yaml.safe_load(f)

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

    return resolve(config)


def load_prediction_logs(
    backend: str = "local",
    local_path: str = "logs/predictions/",
    gcs_bucket: Optional[str] = None,
    gcs_prefix: str = "prediction_logs/",
    window_hours: Optional[int] = None,
) -> pd.DataFrame:
    """Load prediction logs from local or GCS storage."""
    if backend == "local":
        logs = _load_local_logs(local_path, window_hours)
    elif backend == "gcs":
        logs = _load_gcs_logs(gcs_bucket, gcs_prefix, window_hours)
    else:
        logs = _load_local_logs(local_path, window_hours)

    if logs.empty:
        logger.warning("No prediction logs found")
        return pd.DataFrame()

    logger.info(f"Loaded {len(logs)} prediction log entries")
    return logs


def _load_local_logs(log_dir: str, window_hours: Optional[int] = None) -> pd.DataFrame:
    path = Path(log_dir)
    if not path.exists():
        logger.warning(f"Log directory not found: {log_dir}")
        return pd.DataFrame()

    records = []
    cutoff = None
    if window_hours:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)

    for filepath in sorted(path.glob("*.jsonl")):
        try:
            with open(filepath) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    if cutoff:
                        ts = record.get("timestamp", "")
                        try:
                            record_ts = datetime.fromisoformat(ts)
                            if record_ts < cutoff:
                                continue
                        except (ValueError, TypeError):
                            pass
                    records.append(record)
        except Exception as e:
            logger.warning(f"Error reading {filepath}: {e}")

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def _load_gcs_logs(bucket_name: str, prefix: str, window_hours: Optional[int] = None) -> pd.DataFrame:
    try:
        from google.cloud import storage
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        blobs = bucket.list_blobs(prefix=prefix)

        cutoff = None
        if window_hours:
            cutoff = datetime.now(timezone.utc) - timedelta(hours=window_hours)

        records = []
        for blob in blobs:
            if not blob.name.endswith(".jsonl"):
                continue
            content = blob.download_as_text()
            for line in content.splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                if cutoff:
                    ts = record.get("timestamp", "")
                    try:
                        record_ts = datetime.fromisoformat(ts)
                        if record_ts >= cutoff:
                            records.append(record)
                    except (ValueError, TypeError):
                        records.append(record)
                else:
                    records.append(record)

        if not records:
            return pd.DataFrame()
        return pd.DataFrame(records)
    except Exception as e:
        logger.warning(f"GCS log loading failed: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------
def proportion_z_test(counts_control: List[int], n_control: int, counts_treatment: List[int], n_treatment: int) -> Dict:
    """
    Two-proportion z-test for binary outcomes.

    Tests whether the proportion of predictions in a given class differs
    significantly between control and treatment cohorts.
    """
    results = {}
    if n_control == 0 or n_treatment == 0:
        return {"error": "zero sample size"}

    for i, (c1, c2) in enumerate(zip(counts_control, counts_treatment)):
        p1 = c1 / n_control
        p2 = c2 / n_treatment
        p_pooled = (c1 + c2) / (n_control + n_treatment)

        if p_pooled * (1 - p_pooled) == 0:
            z_stat = 0.0
            p_value = 1.0
        else:
            se = np.sqrt(p_pooled * (1 - p_pooled) * (1 / n_control + 1 / n_treatment))
            z_stat = (p1 - p2) / se if se > 0 else 0.0
            p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        results[f"class_{i}"] = {
            "control_proportion": round(p1, 4),
            "treatment_proportion": round(p2, 4),
            "absolute_difference": round(p1 - p2, 4),
            "z_statistic": round(z_stat, 4),
            "p_value": round(p_value, 6),
            "significant": p_value < 0.05,
        }

    return results


def chi_squared_test(
    control_counts: List[int],
    treatment_counts: List[int],
) -> Dict:
    """
    Chi-squared test of independence between cohort and prediction outcome.

    H0: The prediction distribution is independent of the cohort assignment.
    """
    contingency = np.array([control_counts, treatment_counts])

    if contingency.sum() == 0:
        return {"error": "empty contingency table"}

    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    return {
        "chi2_statistic": round(float(chi2), 4),
        "p_value": round(float(p_value), 6),
        "degrees_of_freedom": int(dof),
        "significant": float(p_value) < 0.05,
        "expected_frequencies": expected.tolist(),
    }


# ---------------------------------------------------------------------------
# A/B Analysis
# ---------------------------------------------------------------------------
class ANAnalyzer:
    def __init__(self, config: dict):
        self.config = config
        self.analysis_config = config.get("analysis", {})
        self.significance_level = float(self.analysis_config.get("significance_level", 0.05))
        self.min_sample_size = int(self.analysis_config.get("minimum_sample_size", 100))
        self.test_method = self.analysis_config.get("test_method", "proportion_z_test")
        self.logs: Optional[pd.DataFrame] = None
        self.report: Optional[dict] = None

    def analyze(self, logs: pd.DataFrame) -> dict:
        """Run full A/B analysis on prediction logs."""
        if logs.empty:
            return self._empty_report("No prediction logs")

        self.logs = logs
        required_cols = ["model_version", "prediction"]
        missing = [c for c in required_cols if c not in logs.columns]
        if missing:
            return self._empty_report(f"Missing columns: {missing}")

        # Group by model version and cohort
        cohorts = self._get_cohorts(logs)
        if not cohorts:
            return self._empty_report("No cohort data found")

        # Compute per-cohort metrics
        cohort_metrics = {}
        for cohort_name, cohort_df in cohorts.items():
            metrics = self._compute_cohort_metrics(cohort_df)
            cohort_metrics[cohort_name] = metrics

        # Compute pairwise statistical tests
        comparisons = self._compute_comparisons(cohorts)

        # Build report
        self.report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total_samples": len(logs),
            "cohorts": {
                name: {
                    "n_samples": len(df),
                    "model_version": df["model_version"].iloc[0] if "model_version" in df.columns else "unknown",
                    "prediction_distribution": logs[logs.index.isin(df.index)]["prediction"].value_counts().to_dict(),
                }
                for name, df in cohorts.items()
            },
            "cohort_metrics": cohort_metrics,
            "statistical_comparisons": comparisons,
            "significance_level": self.significance_level,
            "test_method": self.test_method,
        }

        self._log_summary()
        return self.report

    def _get_cohorts(self, logs: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        if "ab_cohort" in logs.columns:
            return {
                name: group for name, group in logs.groupby("ab_cohort")
            }
        elif "model_version" in logs.columns:
            return {
                f"version_{v}": group for v, group in logs.groupby("model_version")
            }
        return {}

    def _compute_cohort_metrics(self, df: pd.DataFrame) -> dict:
        metrics = {}

        # Prediction distribution
        if "prediction" in df.columns:
            pred_counts = df["prediction"].value_counts()
            metrics["prediction_distribution"] = {
                str(k): int(v) for k, v in pred_counts.items()
            }
            total = len(df)
            metrics["prediction_proportions"] = {
                str(k): round(v / total, 4) for k, v in pred_counts.items()
            }

        # Average confidence score
        if "probability" in df.columns:
            probs = df["probability"].dropna()
            if len(probs) > 0:
                metrics["average_confidence"] = round(float(probs.mean()), 4)
                metrics["confidence_std"] = round(float(probs.std()), 4)
            else:
                metrics["average_confidence"] = None

        # Error rate
        if "error" in df.columns:
            error_rate = df["error"].mean()
        else:
            error_rate = 0.0
        metrics["error_rate"] = round(float(error_rate), 4)

        # Latency stats
        if "latency_ms" in df.columns:
            latencies = df["latency_ms"].dropna()
            if len(latencies) > 0:
                metrics["latency"] = {
                    "mean_ms": round(float(latencies.mean()), 2),
                    "p50_ms": round(float(latencies.quantile(0.5)), 2),
                    "p95_ms": round(float(latencies.quantile(0.95)), 2),
                    "p99_ms": round(float(latencies.quantile(0.99)), 2),
                    "max_ms": round(float(latencies.max()), 2),
                }

        return metrics

    def _compute_comparisons(self, cohorts: Dict[str, pd.DataFrame]) -> list:
        cohort_names = list(cohorts.keys())
        comparisons = []

        for i in range(len(cohort_names)):
            for j in range(i + 1, len(cohort_names)):
                name_a = cohort_names[i]
                name_b = cohort_names[j]
                df_a = cohorts[name_a]
                df_b = cohorts[name_b]

                if len(df_a) < self.min_sample_size or len(df_b) < self.min_sample_size:
                    comparisons.append({
                        "cohort_a": name_a,
                        "cohort_b": name_b,
                        "n_a": len(df_a),
                        "n_b": len(df_b),
                        "skipped": True,
                        "reason": f"Sample size below minimum ({self.min_sample_size})",
                    })
                    continue

                comp = {
                    "cohort_a": name_a,
                    "cohort_b": name_b,
                    "n_a": len(df_a),
                    "n_b": len(df_b),
                    "skipped": False,
                }

                # Get prediction counts for each cohort
                pred_counts_a = df_a["prediction"].value_counts()
                pred_counts_b = df_b["prediction"].value_counts()
                all_classes = sorted(
                    set(list(pred_counts_a.index) + list(pred_counts_b.index))
                )
                counts_a = [int(pred_counts_a.get(c, 0)) for c in all_classes]
                counts_b = [int(pred_counts_b.get(c, 0)) for c in all_classes]

                # Run statistical test
                if self.test_method == "chi_squared":
                    comp["test"] = "chi_squared"
                    comp["result"] = chi_squared_test(counts_a, counts_b)
                elif self.test_method == "proportion_z_test":
                    comp["test"] = "proportion_z_test"
                    comp["result"] = proportion_z_test(
                        counts_a, len(df_a), counts_b, len(df_b)
                    )
                else:
                    comp["test"] = "chi_squared"
                    comp["result"] = chi_squared_test(counts_a, counts_b)

                comparisons.append(comp)

        return comparisons

    def _empty_report(self, reason: str) -> dict:
        self.report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "error": reason,
            "total_samples": 0,
            "cohorts": {},
            "cohort_metrics": {},
            "statistical_comparisons": [],
        }
        return self.report

    def _log_summary(self):
        if not self.report:
            return

        logger.info("A/B Analysis Summary:")
        logger.info(f"  Total samples: {self.report.get('total_samples', 0)}")
        for name, cohort in self.report.get("cohorts", {}).items():
            logger.info(f"  Cohort '{name}': {cohort.get('n_samples', 0)} samples, "
                        f"version={cohort.get('model_version', 'unknown')}")

        for comp in self.report.get("statistical_comparisons", []):
            if comp.get("skipped"):
                continue
            result = comp.get("result", {})
            if comp.get("test") == "chi_squared":
                sig = result.get("significant", False)
                p = result.get("p_value", 1.0)
                logger.info(
                    f"  {comp['cohort_a']} vs {comp['cohort_b']}: "
                    f"chi2={result.get('chi2_statistic', 0):.3f}, "
                    f"p={p:.4f}, "
                    f"{'SIGNIFICANT' if sig else 'not significant'}"
                )

    def save_report(self, path: Optional[str] = None):
        if self.report is None:
            logger.warning("No report to save")
            return

        path = path or os.path.join(
            self.analysis_config.get("report_dir", "reports/ab_testing/"),
            f"ab_analysis_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json",
        )
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.report, f, indent=2, default=str)
        logger.info(f"A/B analysis report saved to {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="A/B Test Analysis")
    parser.add_argument(
        "--config", type=str, default="configs/ab_testing.yaml",
    )
    parser.add_argument(
        "--log-dir", type=str, default=None,
        help="Override prediction log directory",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Override output report path",
    )
    parser.add_argument(
        "--window-hours", type=int, default=None,
        help="Only analyze logs from the last N hours",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    # Load logs
    log_config = config.get("prediction_logs", {})
    backend = log_config.get("backend", "local")
    local_path = args.log_dir or log_config.get("local_path", "logs/predictions/")

    logs = load_prediction_logs(
        backend=backend,
        local_path=local_path,
        gcs_bucket=log_config.get("gcs_bucket"),
        gcs_prefix=log_config.get("gcs_prefix", "prediction_logs/"),
        window_hours=args.window_hours,
    )

    if logs.empty:
        logger.error("No prediction logs available for analysis")
        sys.exit(1)

    # Run analysis
    analyzer = ANAnalyzer(config)
    report = analyzer.analyze(logs)
    analyzer.save_report(args.output)

    # Print summary
    for comp in report.get("statistical_comparisons", []):
        if comp.get("skipped"):
            continue
        result = comp.get("result", {})
        if result.get("significant"):
            logger.warning(
                f"Significant difference found between {comp['cohort_a']} and {comp['cohort_b']}"
            )

    logger.info("A/B analysis complete")


if __name__ == "__main__":
    import sys
    main()
