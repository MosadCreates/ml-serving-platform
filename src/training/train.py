#!/usr/bin/env python3
"""
Model Training Pipeline — Production ML Serving Platform

Trains two model versions (LogisticRegression v1, XGBoost v2) on the
UCI Adult Income dataset, logs everything to MLflow, registers models
in the Model Registry, and uploads artifacts to cloud storage.

Usage:
    python src/training/train.py --config configs/training.yaml
"""

import argparse
import logging
import os
import sys
import json
import tempfile
from pathlib import Path
from typing import Dict, Optional

# Ensure project root is on sys.path for direct script execution
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import yaml
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, classification_report

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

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
    # Resolve environment variable references in config values
    config = _resolve_env_vars(config)
    logger.info(f"Loaded configuration from {config_path}")
    return config


def _resolve_env_vars(obj):
    """Recursively resolve ${VAR_NAME:-default} patterns in config values."""
    if isinstance(obj, str):
        import re
        pattern = r"\$\{([^}:-]+)(?::-([^}]*))?\}"
        return re.sub(pattern, lambda m: os.environ.get(m.group(1), m.group(2) or ""), obj)
    elif isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_vars(v) for v in obj]
    return obj


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: Optional[np.ndarray] = None) -> Dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred, average="weighted")),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
        except Exception:
            metrics["roc_auc"] = 0.0
    return metrics


def train_logistic_regression(X_train, y_train, X_val, y_val, params: dict) -> tuple:
    logger.info("Training LogisticRegression v1...")
    model = LogisticRegression(**params)
    model.fit(X_train, y_train)

    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)
    metrics = compute_metrics(y_val, y_val_pred, y_val_proba)

    logger.info(f"LogisticRegression v1 validation metrics: {metrics}")
    return model, metrics


def train_xgboost(X_train, y_train, X_val, y_val, params: dict) -> tuple:
    logger.info("Training XGBoost v2...")
    import xgboost as xgb

    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    y_val_pred = model.predict(X_val)
    y_val_proba = model.predict_proba(X_val)
    metrics = compute_metrics(y_val, y_val_pred, y_val_proba)

    logger.info(f"XGBoost v2 validation metrics: {metrics}")
    return model, metrics


def register_model_in_mlflow(
    client: MlflowClient,
    model_name: str,
    run_id: str,
    version_tag: str,
    stage: str,
    metrics: Dict[str, float],
    description: str = "",
):
    """Register a model run in MLflow Model Registry and set its stage tag."""
    try:
        model_version = client.create_registered_model(model_name)
        logger.info(f"Created registered model: {model_name}")
    except Exception:
        model_version = client.get_registered_model(model_name)
        logger.info(f"Using existing registered model: {model_name}")

    result = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=model_name,
    )

    client.set_registered_model_alias(model_name, version_tag, result.version)

    if stage:
        client.transition_model_version_stage(
            name=model_name,
            version=result.version,
            stage=stage,
        )

    client.set_model_version_tag(
        name=model_name,
        version=result.version,
        key="version_tag",
        value=version_tag,
    )

    for metric_name, metric_value in metrics.items():
        client.set_model_version_tag(
            name=model_name,
            version=result.version,
            key=f"val_{metric_name}",
            value=str(metric_value),
        )

    logger.info(
        f"Registered model {model_name} v{result.version} "
        f"with tag '{version_tag}' in stage '{stage}'"
    )
    return result


def upload_to_cloud(local_path: str, remote_key: str, use_gcp: bool, bucket: str):
    """Upload a local file to cloud storage (GCS or S3/MinIO)."""
    if use_gcp:
        try:
            from google.cloud import storage
            client = storage.Client()
            bucket_obj = client.bucket(bucket)
            blob = bucket_obj.blob(remote_key)
            blob.upload_from_filename(local_path)
            logger.info(f"Uploaded {local_path} to gs://{bucket}/{remote_key}")
        except Exception as e:
            logger.warning(f"GCS upload failed (is GCP configured?): {e}")
            logger.info("Falling back to local-only storage")
    else:
        try:
            import boto3
            s3_endpoint = os.environ.get("MLFLOW_S3_ENDPOINT_URL", "http://minio:9000")
            s3 = boto3.client(
                "s3",
                endpoint_url=s3_endpoint,
                aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"),
                aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin"),
            )
            s3.upload_file(local_path, bucket, remote_key)
            logger.info(f"Uploaded {local_path} to s3://{bucket}/{remote_key}")
        except Exception as e:
            logger.warning(f"S3 upload failed: {e}")
            logger.info("Keeping artifacts locally")


def main():
    parser = argparse.ArgumentParser(description="Model Training Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training.yaml",
        help="Path to YAML training configuration file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline without logging to MLflow",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config.get("general", {}).get("log_level", "INFO"))

    random_seed = config["general"]["random_seed"]
    np.random.seed(random_seed)

    logger.info("=" * 60)
    logger.info("Starting model training pipeline")
    logger.info("=" * 60)

    # -----------------------------------------------------------------------
    # 1. Data pipeline
    # -----------------------------------------------------------------------
    pipeline = AdultDataPipeline(config, random_seed=random_seed)

    logger.info("Step 1/5: Loading and preprocessing data")
    train_df, test_df = pipeline.download(force=False)
    train_df = pipeline.clean(train_df)
    test_df = pipeline.clean(test_df)

    test_size = config["general"]["test_size"]
    val_size = config["general"]["val_size"]
    stratify = config["general"]["stratify"]

    X_train, X_val, X_test, y_train, y_val, y_test = pipeline.split(
        train_df,
        test_size=test_size,
        val_size=val_size,
        stratify=stratify,
        random_seed=random_seed,
    )

    logger.info(f"Feature counts — numeric: {len(NUMERIC_FEATURES)}, categorical: {len(CATEGORICAL_FEATURES)}")

    # -----------------------------------------------------------------------
    # 2. Preprocessing
    # -----------------------------------------------------------------------
    logger.info("Step 2/5: Building and fitting preprocessor")
    X_train_processed, y_train_encoded = pipeline.fit_transform(X_train, y_train)
    X_val_processed = pipeline.transform(X_val)
    X_test_processed = pipeline.transform(X_test)

    feature_names = pipeline.get_feature_names()
    logger.info(f"Transformed feature count: {len(feature_names)}")

    # -----------------------------------------------------------------------
    # 3. MLflow setup
    # -----------------------------------------------------------------------
    tracking_uri = config["mlflow"]["tracking_uri"]
    experiment_name = config["mlflow"]["experiment_name"]
    model_name = config["mlflow"]["model_name"]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    experiment = mlflow.get_experiment_by_name(experiment_name)
    logger.info(f"MLflow experiment: {experiment_name} (ID: {experiment.experiment_id})")

    client = MlflowClient(tracking_uri=tracking_uri)

    # -----------------------------------------------------------------------
    # 4. Train models
    # -----------------------------------------------------------------------
    logger.info("Step 3/5: Training models")

    models_config = config["models"]
    trained_models = {}

    for model_key, model_cfg in models_config.items():
        if not model_cfg.get("enabled", True):
            logger.info(f"Skipping disabled model: {model_key}")
            continue

        version_tag = model_cfg["version_tag"]
        stage = model_cfg.get("stage", "staging")
        model_params = model_cfg["params"]

        logger.info(f"Training model: {model_key} (tag: {version_tag}, stage: {stage})")

        with mlflow.start_run(run_name=model_key) as run:
            run_id = run.info.run_id

            mlflow.set_tags({
                "model_key": model_key,
                "version_tag": version_tag,
                "stage": stage,
                "dataset": "adult_income",
                "experiment": experiment_name,
            })

            mlflow.log_params(model_params)
            mlflow.log_params({
                "test_size": test_size,
                "val_size": val_size,
                "random_seed": random_seed,
                "n_train": len(X_train),
                "n_val": len(X_val),
                "n_test": len(X_test),
            })

            if model_cfg["model_class"] == "sklearn.linear_model.LogisticRegression":
                model, metrics = train_logistic_regression(
                    X_train_processed, y_train_encoded,
                    X_val_processed, y_val_encoded,
                    model_params,
                )
            elif model_cfg["model_class"] == "xgboost.XGBClassifier":
                model, metrics = train_xgboost(
                    X_train_processed, y_train_encoded,
                    X_val_processed, y_val_encoded,
                    model_params,
                )
            else:
                logger.warning(f"Unknown model class: {model_cfg['model_class']}")
                continue

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log training data signature
            input_example = X_train_processed[:5]
            signature = infer_signature(X_train_processed, model.predict(X_train_processed[:5]))

            # Log the model
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                signature=signature,
                input_example=input_example,
                registered_model_name=None,
            )

            # Log feature importance plot
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                importance_dict = {
                    feature_names[i]: float(importances[i])
                    for i in range(min(len(feature_names), len(importances)))
                }
                mlflow.log_dict(importance_dict, "feature_importances.json")

                # Log top-20 feature importance as params
                top_features = sorted(importance_dict.items(), key=lambda x: -x[1])[:20]
                for rank, (feat, imp) in enumerate(top_features):
                    mlflow.log_param(f"top_feature_{rank+1}", f"{feat}: {imp:.4f}")

            # Log classification report
            y_test_pred = model.predict(X_test_processed)
            y_test_proba = model.predict_proba(X_test_processed) if hasattr(model, "predict_proba") else None
            test_metrics = compute_metrics(y_test, y_test_pred, y_test_proba)
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

            report = classification_report(y_test, y_test_pred, output_dict=True)
            mlflow.log_dict(report, "classification_report.json")

            # Register model in MLflow Registry
            if not args.dry_run:
                register_model_in_mlflow(
                    client=client,
                    model_name=model_name,
                    run_id=run_id,
                    version_tag=version_tag,
                    stage=stage.upper(),
                    metrics=metrics,
                    description=f"{model_key} trained on Adult Income dataset",
                )

            trained_models[model_key] = {
                "model": model,
                "run_id": run_id,
                "metrics": metrics,
                "test_metrics": test_metrics,
                "version_tag": version_tag,
            }

            logger.info(f"Completed: {model_key} — run_id={run_id}")
            logger.info(f"  Validation: {json.dumps(metrics, indent=2)}")
            logger.info(f"  Test:       {json.dumps(test_metrics, indent=2)}")

    # -----------------------------------------------------------------------
    # 5. Save artifacts locally and upload to cloud
    # -----------------------------------------------------------------------
    logger.info("Step 4/5: Saving and uploading artifacts")

    artifact_dir = config.get("upload", {}).get("local_artifact_dir", "artifacts")
    Path(artifact_dir).mkdir(parents=True, exist_ok=True)

    pipeline_path = os.path.join(artifact_dir, "preprocessing_pipeline.joblib")
    pipeline.save_pipeline(pipeline_path)

    stats_path = os.path.join(artifact_dir, "reference_statistics.json")
    pipeline.save_reference_statistics(stats_path)

    model_v1_path = os.path.join(artifact_dir, "model_v1.joblib")
    model_v2_path = os.path.join(artifact_dir, "model_v2.joblib")

    if "v1_logistic_regression" in trained_models:
        joblib.dump(trained_models["v1_logistic_regression"]["model"], model_v1_path)
    if "v2_xgboost" in trained_models:
        joblib.dump(trained_models["v2_xgboost"]["model"], model_v2_path)

    # Also save a manifest
    manifest = {
        "experiment_name": experiment_name,
        "model_name": model_name,
        "random_seed": random_seed,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_test": len(X_test),
        "features": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "models": {
            k: {
                "run_id": v["run_id"],
                "version_tag": v["version_tag"],
                "val_metrics": v["metrics"],
                "test_metrics": v["test_metrics"],
            }
            for k, v in trained_models.items()
        },
        "timestamp": pd.Timestamp.now().isoformat(),
    }
    manifest_path = os.path.join(artifact_dir, "training_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Upload to cloud
    use_gcp = config.get("upload", {}).get("use_gcp", "false") == "true"
    bucket = config.get("upload", {}).get("gcs_bucket", "mlflow")

    files_to_upload = config.get("upload", {}).get("include", [])
    for filename in files_to_upload:
        local_file = os.path.join(artifact_dir, filename)
        if os.path.exists(local_file):
            upload_to_cloud(local_file, f"artifacts/{filename}", use_gcp, bucket)

    # Also upload manifest
    upload_to_cloud(manifest_path, "artifacts/training_manifest.json", use_gcp, bucket)

    logger.info("Step 5/5: Training pipeline complete")
    logger.info("=" * 60)
    logger.info("Summary:")
    logger.info(f"  Experiment: {experiment_name}")
    logger.info(f"  Tracking URI: {tracking_uri}")
    for model_key, info in trained_models.items():
        logger.info(f"  {model_key}: run_id={info['run_id']}, tag={info['version_tag']}")
        logger.info(f"    Val: {json.dumps(info['metrics'])}")
        logger.info(f"    Test: {json.dumps(info['test_metrics'])}")
    logger.info(f"  Artifacts saved to: {os.path.abspath(artifact_dir)}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
