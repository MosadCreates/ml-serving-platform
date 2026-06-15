#!/usr/bin/env python3
"""
Automated Retraining Pipeline — Production ML Serving Platform

Triggered by:
    - Drift detector (PSI > threshold)
    - Scheduled cron (e.g., weekly)
    - Manual CLI invocation

Pipeline:
    1. Load reference data and apply distribution shift (simulation)
    2. Run full training pipeline (preprocessing + model training)
    3. Log experiment to MLflow with new data distribution parameters
    4. Compare new model metrics vs current production model
    5. Promote to production if improvement >= threshold
    6. Send notification webhook with results

Usage:
    python src/retraining/retrain.py --config configs/retraining.yaml
    python src/retraining/retrain.py --config configs/retraining.yaml --trigger drift
"""

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Tuple, Any

import numpy as np
import pandas as pd
import yaml
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

# Ensure project root is on sys.path when running as `python src/retraining/retrain.py`
_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.data.pipeline import AdultDataPipeline, NUMERIC_FEATURES, CATEGORICAL_FEATURES

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO"):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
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


# ---------------------------------------------------------------------------
# Data Drift Simulator
# ---------------------------------------------------------------------------
class DataDriftSimulator:
    """
    Simulates realistic distribution shift in the Adult Income dataset.

    Applied shifts:
        - Age: increase mean by `shift_severity * 10` years
        - Education-num: decrease by `shift_severity * 2` years
        - Hours-per-week: increase variance
        - Capital-gain: shift distribution toward higher values
        - Categorical: swap some category proportions
    """

    def __init__(self, severity: float = 0.3, random_seed: int = 42):
        self.severity = max(0.0, min(1.0, severity))
        self.rng = np.random.default_rng(random_seed)

    def apply_shift(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.severity < 0.01:
            logger.info("Shift severity near zero — no transformation applied")
            return df

        df = df.copy()
        logger.info(f"Applying distribution shift with severity={self.severity}")

        for col in df.columns:
            if col == "income":
                continue

            if col in ("age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"):
                df[col] = self._shift_numeric(df, col)
            elif col in ("workclass", "education", "marital-status", "occupation",
                         "relationship", "race", "sex", "native-country"):
                df[col] = self._shift_categorical(df, col)

        # Shift target proportion slightly (more ">50K" cases)
        target_col = "income"
        if target_col in df.columns:
            df.loc[self.rng.random(len(df)) < self.severity * 0.15, target_col] = ">50K"

        return df

    def _shift_numeric(self, df: pd.DataFrame, col: str) -> pd.Series:
        series = df[col].copy().astype(float)
        mean_val = series.mean()
        std_val = max(series.std(), 0.01)

        shift_configs = {
            "age": self.severity * 8,
            "fnlwgt": self.severity * 20000,
            "education-num": -self.severity * 2,
            "capital-gain": self.severity * 3000,
            "capital-loss": self.severity * 500,
            "hours-per-week": self.severity * 5,
        }

        shift = shift_configs.get(col, self.severity * std_val)
        noise = self.rng.normal(shift, std_val * self.severity * 0.5, len(series))
        shifted = series + noise

        # Clamp to plausible ranges
        bounds = {
            "age": (17, 100),
            "fnlwgt": (1000, 2000000),
            "education-num": (1, 20),
            "capital-gain": (0, 100000),
            "capital-loss": (0, 10000),
            "hours-per-week": (1, 100),
        }
        if col in bounds:
            lo, hi = bounds[col]
            shifted = shifted.clip(lo, hi)

        return shifted

    def _shift_categorical(self, df: pd.DataFrame, col: str) -> pd.Series:
        series = df[col].copy().astype(str)
        unique_vals = series.unique()
        if len(unique_vals) < 2:
            return series

        n_swap = int(len(series) * self.severity * 0.2)
        if n_swap < 1:
            return series

        swap_indices = self.rng.choice(len(series), size=n_swap, replace=False)
        for idx in swap_indices:
            current = series.iloc[idx]
            alternatives = [v for v in unique_vals if v != current]
            if alternatives:
                series.iloc[idx] = self.rng.choice(alternatives)

        return series


# ---------------------------------------------------------------------------
# Model Comparator
# ---------------------------------------------------------------------------
class ModelComparator:
    """
    Compares a newly trained model against the current production model
    registered in MLflow and decides whether to promote.
    """

    METRIC_ALIASES = {
        "auc": "roc_auc",
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
        "f1": "f1_score",
        "f1_score": "f1_score",
    }

    def __init__(self, config: dict):
        self.config = config
        val_config = config.get("validation", {})
        raw_metric = val_config.get("metric", "roc_auc")
        self.metric = self.METRIC_ALIASES.get(raw_metric, raw_metric)
        self.promotion_threshold = float(val_config.get("promotion_threshold", 0.02))
        self.min_improvement = float(val_config.get("min_improvement", 0.02))

    def get_production_model_metrics(self, model_name: str) -> Optional[Dict[str, float]]:
        try:
            client = MlflowClient()
            latest_versions = client.get_latest_versions(model_name, stages=["Production"])
            if not latest_versions:
                logger.info("No Production model found in registry")
                return None

            prod_version = latest_versions[0]
            run_id = prod_version.run_id
            run = client.get_run(run_id)

            metrics = {
                "roc_auc": run.data.metrics.get("roc_auc", 0),
                "accuracy": run.data.metrics.get("accuracy", 0),
                "f1_score": run.data.metrics.get("f1_score", 0),
                "test_roc_auc": run.data.metrics.get("test_roc_auc", 0),
            }
            logger.info(
                f"Current production model (v{prod_version.version}): "
                f"AUC={metrics['roc_auc']:.4f}, "
                f"run_id={run_id[:12]}..."
            )
            return metrics
        except Exception as e:
            logger.warning(f"Could not fetch production model metrics: {e}")
            return None

    def evaluate_promotion(
        self,
        new_metrics: Dict[str, float],
        production_metrics: Optional[Dict[str, float]],
    ) -> Dict[str, Any]:
        result = {
            "new_metrics": new_metrics,
            "production_metrics": production_metrics,
            "comparison_metric": self.metric,
            "promotion_threshold": self.promotion_threshold,
            "promoted": False,
            "reason": "",
        }

        if production_metrics is None:
            result["promoted"] = True
            result["reason"] = "No existing production model — promoting new model"
            logger.info("No production model — auto-promoting")
            return result

        new_val = new_metrics.get(self.metric, 0)
        prod_val = production_metrics.get(self.metric, 0)

        if new_val <= 0 and prod_val <= 0:
            result["promoted"] = True
            result["reason"] = "No valid metrics available — promoting as baseline"
            return result

        improvement = (new_val - prod_val) / max(abs(prod_val), 0.001)
        result["improvement"] = round(improvement, 4)
        result["absolute_difference"] = round(new_val - prod_val, 4)

        logger.info(
            f"Model comparison: new {self.metric}={new_val:.4f} vs "
            f"prod {self.metric}={prod_val:.4f} "
            f"(improvement={improvement:.2%})"
        )

        if improvement >= self.min_improvement:
            result["promoted"] = True
            result["reason"] = (
                f"New model improved {self.metric} by {improvement:.2%} "
                f"(threshold: {self.min_improvement:.2%})"
            )
            logger.info(f"Promoting new model — {result['reason']}")
        else:
            result["promoted"] = False
            result["reason"] = (
                f"New model {self.metric} improvement {improvement:.2%} "
                f"below threshold {self.min_improvement:.2%}. "
                f"Keeping current production model."
            )
            logger.info(f"Not promoting — {result['reason']}")

        return result

    def promote_model(
        self,
        model_name: str,
        new_run_id: str,
        new_version: int,
        result: Dict[str, Any],
    ):
        """Transition new model version to Production stage."""
        if not result.get("promoted", False):
            logger.info("Skipping promotion — model did not meet threshold")
            return

        try:
            client = MlflowClient()

            # Archive current production model
            current_prod = client.get_latest_versions(model_name, stages=["Production"])
            for mv in current_prod:
                client.transition_model_version_stage(
                    name=model_name,
                    version=mv.version,
                    stage="Archived",
                )
                logger.info(f"Archived previous production version {mv.version}")

            # Promote new model
            client.transition_model_version_stage(
                name=model_name,
                version=new_version,
                stage="Production",
            )

            # Set alias
            client.set_registered_model_alias(model_name, "production", new_version)

            # Tag with promotion metadata
            client.set_model_version_tag(
                name=model_name,
                version=new_version,
                key="promotion_reason",
                value=result.get("reason", ""),
            )
            client.set_model_version_tag(
                name=model_name,
                version=new_version,
                key="promoted_at",
                value=datetime.now(timezone.utc).isoformat(),
            )

            logger.info(f"Model {model_name} v{new_version} promoted to Production!")
        except Exception as e:
            logger.error(f"Promotion failed: {e}")
            result["promoted"] = False
            result["reason"] = f"Promotion failed: {e}"


# ---------------------------------------------------------------------------
# Notification
# ---------------------------------------------------------------------------
def send_notification(
    webhook_url: str,
    report: Dict[str, Any],
    config: dict,
):
    if not webhook_url:
        logger.info("No webhook URL configured — saving report to disk")
        return

    template = config.get("alerting", {}).get("webhook_payload_template", {})

    old_auc = None
    new_auc = None
    old_metrics = report.get("comparison", {}).get("production_metrics")
    new_metrics = report.get("comparison", {}).get("new_metrics")
    if old_metrics:
        old_auc = old_metrics.get("roc_auc", "N/A")
    if new_metrics:
        new_auc = new_metrics.get("roc_auc", "N/A")

    text = template.get("text", "").format(
        old_model_version=report.get("previous_model_version", "none"),
        new_model_version=report.get("new_model_version", "unknown"),
        old_auc=old_auc,
        new_auc=new_auc,
        improvement=report.get("comparison", {}).get("improvement", 0),
        promoted="Yes" if report.get("comparison", {}).get("promoted", False) else "No",
        drift_scores=json.dumps(report.get("drift_trigger", {})),
        timestamp=report.get("timestamp", ""),
    )

    payload = {"text": text}
    try:
        import requests
        resp = requests.post(webhook_url, json=payload, timeout=10)
        logger.info(f"Notification sent to webhook (status={resp.status_code})")
    except Exception as e:
        logger.warning(f"Webhook send failed: {e}")


# ---------------------------------------------------------------------------
# Main retraining pipeline
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Automated Retraining Pipeline")
    parser.add_argument(
        "--config", type=str, default="configs/retraining.yaml",
        help="Path to retraining configuration file",
    )
    parser.add_argument(
        "--trigger", type=str, default="manual",
        choices=["manual", "drift", "scheduled"],
        help="Trigger source for the retraining run",
    )
    parser.add_argument(
        "--drift-report", type=str, default=None,
        help="Path to drift report JSON that triggered this retraining",
    )
    parser.add_argument(
        "--training-config", type=str, default="configs/training.yaml",
        help="Path to training configuration file",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run pipeline without promoting or sending notifications",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    training_config = load_config(args.training_config)
    setup_logging(config.get("general", {}).get("log_level", "INFO"))

    random_seed = config.get("general", {}).get("random_seed", 42)
    np.random.seed(random_seed)

    mlflow_tracking_uri = training_config.get("mlflow", {}).get("tracking_uri", "http://mlflow:5000")
    experiment_name = training_config.get("mlflow", {}).get("experiment_name", "adult_income_classification")
    model_name = training_config.get("mlflow", {}).get("model_name", "adult_income_classifier")

    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    logger.info("=" * 60)
    logger.info(f"Automated Retraining Pipeline — trigger={args.trigger}")
    logger.info("=" * 60)

    # -----------------------------------------------------------------------
    # 1. Load drift trigger context (if available)
    # -----------------------------------------------------------------------
    drift_trigger = {}
    if args.drift_report:
        try:
            with open(args.drift_report) as f:
                drift_trigger = json.load(f)
            logger.info(f"Loaded drift report: {args.drift_report}")
            logger.info(
                f"  Features with drift: {drift_trigger.get('summary', {}).get('drift_detected_features', [])}"
            )
        except Exception as e:
            logger.warning(f"Failed to load drift report: {e}")

    # -----------------------------------------------------------------------
    # 2. Load and simulate shifted data
    # -----------------------------------------------------------------------
    logger.info("Step 1/6: Loading baseline data")
    pipeline = AdultDataPipeline(training_config, random_seed=random_seed)

    train_df, test_df = pipeline.download(force=False)
    train_df = pipeline.clean(train_df)
    test_df = pipeline.clean(test_df)

    # Apply distribution shift to simulate production data drift
    shift_severity = config.get("pipeline", {}).get("fresh_data_generator", {}).get("shift_severity", 0.3)
    shift_features = config.get("pipeline", {}).get("fresh_data_generator", {}).get("shift_features", None)

    simulator = DataDriftSimulator(severity=shift_severity, random_seed=random_seed)
    train_df_shifted = simulator.apply_shift(train_df)

    logger.info(f"Applied shift severity={shift_severity}: "
                f"train={len(train_df_shifted)} samples, "
                f"test={len(test_df)} samples")

    # -----------------------------------------------------------------------
    # 3. Train/val/test split and preprocessing
    # -----------------------------------------------------------------------
    logger.info("Step 2/6: Splitting and preprocessing data")

    test_size = training_config["general"]["test_size"]
    val_size = training_config["general"]["val_size"]
    stratify = training_config["general"]["stratify"]

    X_train, X_val, X_test, y_train, y_val, y_test = pipeline.split(
        train_df_shifted,
        test_size=test_size,
        val_size=val_size,
        stratify=stratify,
        random_seed=random_seed,
    )

    X_train_processed, y_train_encoded = pipeline.fit_transform(X_train, y_train)
    X_val_processed = pipeline.transform(X_val)
    X_test_processed = pipeline.transform(X_test)

    feature_names = pipeline.get_feature_names()
    logger.info(f"Transformed features: {len(feature_names)}")

    # Save updated reference statistics and preprocessor
    artifact_dir = training_config.get("upload", {}).get("local_artifact_dir", "artifacts")
    Path(artifact_dir).mkdir(parents=True, exist_ok=True)
    pipeline.save_pipeline(os.path.join(artifact_dir, "preprocessing_pipeline.joblib"))
    pipeline.save_reference_statistics(os.path.join(artifact_dir, "reference_statistics.json"))

    # -----------------------------------------------------------------------
    # 4. Train new model (XGBoost)
    # -----------------------------------------------------------------------
    logger.info("Step 3/6: Training new model")

    models_config = training_config.get("models", {})
    xgb_config = models_config.get("v2_xgboost", {})
    xgb_params = xgb_config.get("params", {})

    import xgboost as xgb

    with mlflow.start_run(run_name="retraining_auto") as run:
        run_id = run.info.run_id
        mlflow.set_tags({
            "trigger": args.trigger,
            "shift_severity": str(shift_severity),
            "retraining": "true",
            "dataset_shifted": "true",
        })
        mlflow.log_params({
            **xgb_params,
            "shift_severity": shift_severity,
            "trigger": args.trigger,
            "n_train": len(X_train_processed),
            "n_val": len(X_val_processed),
            "n_test": len(X_test_processed),
        })

        model = xgb.XGBClassifier(**xgb_params)
        model.fit(
            X_train_processed, y_train_encoded,
            eval_set=[(X_val_processed, y_val_encoded)],
            verbose=False,
        )

        # Validation metrics
        y_val_pred = model.predict(X_val_processed)
        y_val_proba = model.predict_proba(X_val_processed)
        val_metrics = {
            "roc_auc": float(roc_auc_score(y_val_encoded, y_val_proba[:, 1])),
            "accuracy": float(accuracy_score(y_val_encoded, y_val_pred)),
            "f1_score": float(f1_score(y_val_encoded, y_val_pred, average="weighted")),
        }
        mlflow.log_metrics(val_metrics)

        # Test metrics
        y_test_pred = model.predict(X_test_processed)
        y_test_proba = model.predict_proba(X_test_processed)
        test_metrics = {
            "test_roc_auc": float(roc_auc_score(y_test, y_test_proba[:, 1])),
            "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
            "test_f1_score": float(f1_score(y_test, y_test_pred, average="weighted")),
        }
        mlflow.log_metrics(test_metrics)

        # Log model
        signature = infer_signature(X_train_processed[:5], y_train_encoded[:5])
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_train_processed[:5],
        )

        # Log classification report
        report = classification_report(y_test, y_test_pred, output_dict=True)
        mlflow.log_dict(report, "classification_report.json")

        # Register model
        model_version = mlflow.register_model(
            model_uri=f"runs:/{run_id}/model",
            name=model_name,
        )

        # Tag with version
        client = MlflowClient()
        client.set_registered_model_alias(model_name, "staging", model_version.version)
        client.set_model_version_tag(
            name=model_name, version=model_version.version,
            key="trigger", value=args.trigger,
        )
        client.set_model_version_tag(
            name=model_name, version=model_version.version,
            key="shift_severity", value=str(shift_severity),
        )

        logger.info(
            f"New model trained — run_id={run_id}, version={model_version.version}"
        )
        logger.info(f"  Validation: {val_metrics}")
        logger.info(f"  Test:       {test_metrics}")

    # -----------------------------------------------------------------------
    # 5. Compare with production model and decide promotion
    # -----------------------------------------------------------------------
    logger.info("Step 4/6: Comparing with production model")

    comparator = ModelComparator(config)
    production_metrics = comparator.get_production_model_metrics(model_name)
    promotion_result = comparator.evaluate_promotion(val_metrics, production_metrics)

    # Promote if conditions met (unless dry-run)
    if promotion_result.get("promoted", False) and not args.dry_run:
        comparator.promote_model(model_name, run_id, model_version.version, promotion_result)

    # -----------------------------------------------------------------------
    # 6. Save retraining report
    # -----------------------------------------------------------------------
    logger.info("Step 5/6: Saving retraining report")

    retrain_report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "trigger": args.trigger,
        "run_id": run_id,
        "model_name": model_name,
        "new_model_version": f"v{model_version.version}",
        "previous_model_version": production_metrics if production_metrics else "none",
        "shift_severity": shift_severity,
        "drift_trigger": {
            "features_with_drift": drift_trigger.get("summary", {}).get("drift_detected_features", []),
            "aggregate_psi": drift_trigger.get("summary", {}).get("aggregate_psi", None),
        } if drift_trigger else None,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "comparison": {
            "new_metrics": val_metrics,
            "production_metrics": production_metrics,
            "improvement": promotion_result.get("improvement"),
            "absolute_difference": promotion_result.get("absolute_difference"),
            "promoted": promotion_result.get("promoted", False),
            "reason": promotion_result.get("reason", ""),
        },
        "config_snapshot": {
            "shift_severity": shift_severity,
            "promotion_threshold": config.get("validation", {}).get("promotion_threshold", 0.02),
        },
    }

    report_dir = config.get("output", {}).get("report_dir", "reports/retraining/")
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    report_path = os.path.join(
        report_dir,
        f"retrain_report_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json",
    )
    with open(report_path, "w") as f:
        json.dump(retrain_report, f, indent=2, default=str)
    logger.info(f"Retraining report saved to {report_path}")

    # Upload to GCS if configured
    if config.get("output", {}).get("save_to_gcs", False):
        try:
            from google.cloud import storage
            bucket_name = config.get("output", {}).get("gcs_report_prefix", "retraining_reports/")
            client_storage = storage.Client()
            bucket = client_storage.bucket(bucket_name)
            blob_key = f"retraining_reports/{os.path.basename(report_path)}"
            blob = bucket.blob(blob_key)
            blob.upload_from_filename(report_path)
            logger.info(f"Uploaded report to gs://{bucket_name}/{blob_key}")
        except Exception as e:
            logger.warning(f"GCS upload failed: {e}")

    # -----------------------------------------------------------------------
    # 7. Send notification
    # -----------------------------------------------------------------------
    logger.info("Step 6/6: Sending notification")

    webhook_url = config.get("alerting", {}).get("webhook_url", "")
    if not args.dry_run:
        send_notification(webhook_url, retrain_report, config)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("Retraining Complete")
    logger.info(f"  Trigger:         {args.trigger}")
    logger.info(f"  New model:       v{model_version.version} (run_id={run_id[:12]}...)")
    logger.info(f"  Validation AUC:  {val_metrics.get('roc_auc', 0):.4f}")
    logger.info(f"  Test AUC:        {test_metrics.get('test_roc_auc', 0):.4f}")

    if production_metrics:
        logger.info(f"  Previous AUC:    {production_metrics.get('roc_auc', 0):.4f}")
        logger.info(f"  Improvement:     {promotion_result.get('improvement', 0):.2%}")

    logger.info(f"  Promoted:        {promotion_result.get('promoted', False)}")
    logger.info(f"  Reason:          {promotion_result.get('reason', 'N/A')}")
    logger.info("=" * 60)

    return retrain_report


if __name__ == "__main__":
    main()
