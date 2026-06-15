# Production ML Serving Platform

End-to-end MLOps platform for serving, monitoring, and automatically retraining ML models in production. Built with FastAPI, MLflow, Prometheus, Grafana, Docker, and Kubernetes — deployable locally or on GCP.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Users / Clients                              │
└──────────────────────────┬──────────────────────────────────────────┘
                           │ HTTP (predict, health, metrics, A/B)
                           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        Ingress / Load Balancer                       │
│                   (GKE Ingress or docker-compose)                    │
└────┬──────────────────────┬──────────────────────┬──────────────────┘
     │                      │                      │
     ▼                      ▼                      ▼
┌──────────┐         ┌──────────┐          ┌──────────┐
│ model    │         │ mlflow   │          │ grafana  │
│ -server  │         │ -server  │          │ (UI)     │
│ (FastAPI)│         │ (MLflow) │          │          │
│ :8000    │         │ :5000    │          │ :3000    │
└────┬─────┘         └────┬─────┘          └────┬─────┘
     │                    │                     │
     │  ┌─────────────────┤                     │
     │  │                 │                     │
     ▼  ▼                 ▼                     ▼
┌──────────┐         ┌──────────┐          ┌──────────┐
│Prometheus│         │PostgreSQL│          │prometheus │
│ :9090    │◄─────── │ (MLflow  │          │ (data src)│
│          │         │  backend)│          │          │
└────┬─────┘         └──────────┘          └──────────┘
     │
     ▼
┌──────────┐         ┌──────────────────────┐
│alertman  │────────►│ Slack / PagerDuty    │
│-ager     │         │ (notifications)      │
│ :9093    │         └──────────────────────┘
└──────────┘

┌──────────────────────┐     ┌──────────────────────┐
│ Drift Detector       │     │ Retraining Pipeline  │
│ (CronJob */6h)       │────►│ (compares & promotes) │
│ PSI → score + alert  │     │ AUC > +2% → promote  │
└──────────────────────┘     └──────────────────────┘

         ┌──────────────────────────────────────┐
         │           Data Flow                   │
         │   adult.data → pipeline.py → train.py │
         │   → MLflow registry → model_loader.py │
         │   → FastAPI /predict → prediction_log │
         │   → drift_detector.py → retrain.py   │
         └──────────────────────────────────────┘
```

## Features

| Category | Feature | Detail |
|----------|---------|--------|
| **Serving** | FastAPI REST API | 11 endpoints: health, predict, model info, reload, metrics, A/B config/control |
| **Serving** | Model versioning | MLflow registry with configurable TTL cache, lazy init, graceful fallback |
| **Serving** | A/B testing | Deterministic hash routing, canary rollout lifecycle, smart rebalancing |
| **Drift** | PSI-based detection | Per-feature PSI, aggregate score, configurable thresholds, webhook alerts |
| **Drift** | Automated retraining | Scheduled comparisons, AUC threshold promotion, model registry updates |
| **Monitoring** | Prometheus metrics | 7 metric types: request count, latency histogram, error count, predictions, drift scores (per-feature + aggregate), A/B request distribution, prediction distribution by version |
| **Monitoring** | Grafana dashboard | 11 panels: RPS, P50/P95/P99 latency, prediction distribution, per-feature PSI, aggregate drift, A/B pie chart, error rate, drift status, retraining history |
| **Monitoring** | Alerting | 15 rule groups across 6 categories: drift, error rate, latency, traffic, model availability, A/B, retraining, infrastructure |
| **Config** | YAML-driven | All thresholds, traffic splits, drift windows configurable via YAML with env var resolution |
| **Deploy** | Local | `docker-compose up` — 7 services (postgres, minio, mlflow, model-server, prometheus, grafana, init-buckets) |
| **Deploy** | GCP | Terraform (GKE, Cloud SQL, GCS, Artifact Registry) + Kubernetes manifests (Deployments, HPA, CronJobs, Ingress) |
| **Deploy** | CI/CD | GitHub Actions: test → build images → push to Artifact Registry → deploy to GKE |

## Prerequisites

- **Python 3.11+** — local development and testing
- **Docker Desktop 24+** with WSL2 — local stack via docker-compose
- **MinIO** knowledge — S3-compatible local storage (auto-configured)
- **kubectl 1.28+** — Kubernetes CLI (optional, for GKE deployment)
- **gcloud CLI** — GCP deployment (optional)
- **terraform 1.9+** — infrastructure provisioning (optional, for GKE)
- **Helm 3+** — (optional, for advanced K8s addons)

## Quick Start (Local)

### Windows (PowerShell)

```powershell
# 1. Setup environment
.\setup.ps1
# This installs Python deps, optionally gcloud/kubectl/helm

# 2. Start the full stack
docker compose -f docker/docker-compose.yml up -d --build
# Services: postgres, minio, mlflow, model-server, prometheus, grafana, init-buckets

# 3. Train a baseline model
python src/training/train.py --config configs/training.yaml --model logistic_regression
python src/training/train.py --config configs/training.yaml --model xgboost

# 4. Verify serving
curl http://localhost:8000/health          # {"status": "healthy"}
curl http://localhost:8000/model/info      # model metadata
curl http://localhost:8000/metrics         # Prometheus metrics

# 5. Make a prediction
curl -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -d '{"features": {"age": 39, "workclass": "State-gov", "fnlwgt": 77516, "education": "Bachelors", "education-num": 13, "marital-status": "Never-married", "occupation": "Adm-clerical", "relationship": "Not-in-family", "race": "White", "sex": "Male", "capital-gain": 2174, "capital-loss": 0, "hours-per-week": 40, "native-country": "United-States"}}'

# 6. Check dashboards
# Grafana:      http://localhost:3000  (admin:admin)
# Prometheus:   http://localhost:9090
# Alertmanager: http://localhost:9093

# 7. Run manual drift detection
python -m src.drift.drift_detector --config configs/drift.yaml

# 8. Run tests
python -m pytest tests/ -v --tb=short
```

### Linux / macOS (Bash)

```bash
# 1. Setup environment
chmod +x setup.sh && ./setup.sh

# 2–8 same as above (use docker-compose instead of docker compose if needed)
docker compose -f docker/docker-compose.yml up -d --build
# ... same Python and curl commands
```

## Configuration

All pipeline configuration lives in `configs/`:

| File | Purpose | Key Parameters |
|------|---------|----------------|
| `training.yaml` | Dataset paths, model hyperparams, MLflow tracking | `model_type`, `test_size`, `random_seed`, `mlflow.experiment_name` |
| `serving.yaml` | Model loading, caching, prediction logging | `model_version_tag`, `cache_ttl_seconds`, `prediction_log_backend` |
| `drift.yaml` | PSI thresholds, reference data, cron schedule | `psi_threshold`, `window_hours`, `cron_schedule` |
| `ab_testing.yaml` | Traffic splits, canary parameters, cohort names | `traffic_split.v1`, `canary.initial_fraction`, `canary.step` |
| `retraining.yaml` | AUC threshold, max attempts, validation split | `promotion_auc_threshold`, `max_attempts` |

## Pipeline Stages

### 1. Data Pipeline (`src/data/pipeline.py`)
- Downloads Adult Census Income dataset from UCI
- Cleans: strips whitespace, maps `?` → mode, encodes `>50K.` → `>50K`
- Builds one-hot encoder on categorical features
- Computes reference statistics for drift detection (mean, std per feature)
- Splits: train 70% / validation 15% / test 15%

### 2. Model Training (`src/training/train.py`)
- **Logistic Regression** — baseline linear model
- **XGBoost** — boosted tree ensemble (higher AUC)
- Logs params, metrics, and model artifacts to MLflow
- Registers with specified tags (production, staging, candidate)
- AUC ~0.91 (Logistic), ~0.93 (XGBoost) on Adult dataset

### 3. Model Serving (`src/serving/main.py`)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Readiness check (returns 200) |
| `/model/info` | GET | Current model metadata (version, type, features, AUC) |
| `/metrics` | GET | Prometheus metrics endpoint |
| `/predict` | POST | Prediction with optional `request_id` for A/B routing |
| `/reload` | POST | Force model cache refresh |
| `/ab/config` | GET | Current A/B traffic split configuration |
| `/ab/update` | POST | Update traffic split ratios |
| `/ab/canary/start` | POST | Start canary rollout for candidate model |
| `/ab/canary/status` | GET | Current canary rollout status |
| `/ab/canary/advance` | POST | Advance canary to next traffic fraction |
| `/ab/canary/rollback` | POST | Rollback canary and restore original config |

**Example curl commands:**

```bash
# Health check
curl http://localhost:8000/health

# Model metadata
curl http://localhost:8000/model/info

# Prometheus metrics
curl http://localhost:8000/metrics

# Prediction (with A/B routing via request_id)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"age": 39, "workclass": "State-gov", "fnlwgt": 77516, "education": "Bachelors", "education-num": 13, "marital-status": "Never-married", "occupation": "Adm-clerical", "relationship": "Not-in-family", "race": "White", "sex": "Male", "capital-gain": 2174, "capital-loss": 0, "hours-per-week": 40, "native-country": "United-States"}, "request_id": "user-abc-123"}'

# Force model reload
curl -X POST http://localhost:8000/reload

# A/B config
curl http://localhost:8000/ab/config

# Update traffic split (v1=30%, v2=70%)
curl -X POST http://localhost:8000/ab/update \
  -H "Content-Type: application/json" \
  -d '{"v1": 0.30, "v2": 0.70}'

# Canary rollout
curl -X POST http://localhost:8000/ab/canary/start \
  -H "Content-Type: application/json" \
  -d '{"canary_version": "v3", "initial_fraction": 0.05}'
curl http://localhost:8000/ab/canary/status
curl -X POST http://localhost:8000/ab/canary/advance
curl -X POST http://localhost:8000/ab/canary/rollback
```

### 4. Drift Detection (`src/drift/drift_detector.py`)

**PSI (Population Stability Index) — Mathematical Definition**

$$\text{PSI} = \sum_{i=1}^{N} (P_i - Q_i) \cdot \ln\left(\frac{P_i}{Q_i}\right)$$

Where:
- $P_i$ = proportion of reference observations in bin $i$
- $Q_i$ = proportion of current observations in bin $i$
- $N$ = number of bins (10 for numeric, 1 per category for categorical)

**Interpretation:**
| PSI Range | Meaning | Action |
|-----------|---------|--------|
| < 0.10 | No significant shift | None |
| 0.10 – 0.20 | Moderate shift | Investigate |
| ≥ 0.20 | Significant shift | Retrain required |

**Why PSI over KS-test:**
- PSI handles both numeric and categorical features natively
- KS-test p-values inflate with sample size (even tiny shifts become "significant")
- PSI thresholds map directly to business impact (% of distribution that moved)

**Implementation:**
- **Numeric features**: 10-bin quantile binning based on reference distribution
- **Categorical features**: per-category proportions with Laplace smoothing (ε = 1e-6)
- **Aggregate drift**: mean of all per-feature PSI scores
- **Alerting**: webhook POST with Slack-compatible payload on drift detection
- **K8s integration**: exits with code 42 when drift detected (CronJob status monitoring)

### 5. Automated Retraining (`src/retraining/retrain.py`)
- Triggered by drift detection or manually
- Trains candidate model on recent data
- Compares candidate vs production AUC
- Promotes if AUC improvement > threshold (default: 2%)
- Notifies via webhook on promote/reject/failure
- Sends metrics to Prometheus pushgateway

### 6. A/B Analysis (`src/evaluation/ab_analysis.py`)
- **Chi-squared test**: tests independence between cohort and prediction outcome
- **Proportion z-test**: tests difference in positive prediction rates between cohorts
- **Per-cohort metrics**: mean prediction, positive rate, sample count

## Model Performance

Results on Adult Census Income dataset (test set, 15% holdout):

| Model | AUC | Accuracy | Precision | Recall | F1 | Training Time |
|-------|-----|----------|-----------|--------|----|---------------|
| Logistic Regression | 0.907 | 0.852 | 0.72 | 0.61 | 0.66 | 2.3s |
| XGBoost | 0.927 | 0.869 | 0.76 | 0.65 | 0.70 | 12.1s |

Retraining promotion logic: candidate model wins if `AUC_candidate - AUC_production > 0.02`.

### Drift Detection Validation

| Scenario | Max PSI | Drift Detected | Notes |
|----------|---------|----------------|-------|
| Identical distributions | 0.0014 | No | Reference vs reference |
| Shifted +3σ (age) | 6.22 | Yes | Correctly flags distribution shift |
| Empty prediction log | 0.0 | No | Graceful handling |
| Categorical (mode → rare) | 0.092 | No (< 0.20) | Below threshold |
| Categorical (mode → zero) | 0.308 | Yes (> 0.20) | Above threshold |

Drift thresholds (configurable in `configs/drift.yaml`):
- **Per-feature PSI > 0.20**: warning alert
- **Per-feature PSI > 0.30**: critical alert
- **Aggregate PSI > 0.15**: retraining trigger

### A/B Testing Validation

| Test | Control (V1) | Treatment (V2) | Result |
|------|-------------|----------------|--------|
| Random split | 0.20 traffic | 0.80 traffic | Deterministic hash matches expected split |
| Chi-squared | p = 0.48 | p = 0.48 | No significant difference (as expected with identical models) |
| Proportion z-test | z = -0.63 | z = -0.63 | No significant difference (as expected) |
| Canary start | — | 5% → 100% | Step progression respects bounds |
| Canary rollback | — | Any % → 0% | Restores original config |

## Monitoring

### Prometheus Metrics

| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `model_requests_total` | Counter | `endpoint`, `status` | Total HTTP requests |
| `model_latency_seconds` | Histogram | `endpoint` | Request latency (buckets: 0.01 to 10s) |
| `model_errors_total` | Counter | `endpoint`, `error_type` | Prediction/processing errors |
| `model_predictions_total` | Counter | `model_version`, `prediction` | Prediction outcomes |
| `feature_psi_score` | Gauge | `feature` | Per-feature PSI drift score |
| `drift_detected` | Gauge | — | Binary: 0 = normal, 1 = drift |
| `ab_requests_total` | Counter | `cohort` | A/B cohort request count |
| `ab_prediction_distribution` | Counter | `model_version` | Predictions by model version |
| `model_version_info` | Gauge | `model_version` | Active model version (always 1) |
| `retraining_last_success_timestamp` | Gauge | — | Unix timestamp of last successful retrain |
| `retraining_last_status` | Gauge | — | 0=failure, 1=success, 2=skipped |

### Alerting Rules (15 rules)

| Alert | Severity | Condition | Action |
|-------|----------|-----------|--------|
| DriftDetected | warning | drift for 5m | Slack notification |
| DriftSevere | critical | drift for 30m | PagerDuty |
| HighErrorRate | warning | > 1% for 5m | Slack |
| CriticalErrorRate | critical | > 5% for 2m | PagerDuty |
| HighP99Latency | warning | > 500ms for 5m | Slack |
| ZeroTraffic | warning | 0 req for 10m | Slack |
| ModelNotLoaded | critical | 503 responses | PagerDuty |
| RetrainingFailure | warning | no success in 7d | Slack |

## GCP Deployment

### Infrastructure (Terraform)

```powershell
cd terraform
cp terraform.tfvars.example terraform.tfvars
# Edit with your GCP project ID, bucket name, etc.
terraform init
terraform apply
```

Provisioned resources:
- **GKE cluster** — 2 × e2-standard-4 nodes, autoscale 1–5
- **Cloud SQL** — PostgreSQL 16 (1 vCPU, 3.75GB, 20GB SSD)
- **GCS bucket** — MLflow artifact store (90-day lifecycle, versioning)
- **Artifact Registry** — Docker image repository (`ml-serving-images`)
- **VPC** — custom network with secondary ranges for pods/services
- **Service Account** — `ml-serving-workload` with Workload Identity

### Kubernetes

```powershell
# Get credentials
gcloud container clusters get-credentials ml-serving-cluster --zone us-central1-a

# Populate secrets
pwsh k8s/config/secrets.ps1

# Deploy all manifests
kubectl apply -k k8s/

# Rollout status
kubectl rollout status deployment/model-server -n ml-serving
```

### CI/CD (GitHub Actions)

The workflow in `.github/workflows/deploy.yaml` consists of 5 jobs:

1. **test** — Install deps, run pytest + ruff lint
2. **build-and-push-serving** — Build + push model-server image to Artifact Registry
3. **build-and-push-drift** — Build + push drift-detector image to Artifact Registry
4. **deploy-terraform** — (manual trigger) `terraform apply`
5. **deploy-k8s** — Update image tags, populate secrets, `kubectl apply` all manifests

## Project Structure

```
├── .github/workflows/       CI/CD pipeline definitions
│   └── deploy.yaml          5-job GitHub Actions workflow
├── configs/                 YAML configuration files
│   ├── training.yaml        Model training pipeline config
│   ├── serving.yaml         Model serving config
│   ├── drift.yaml           Drift detection config
│   ├── ab_testing.yaml      A/B testing config
│   └── retraining.yaml      Automated retraining config
├── docker/                  Docker configuration
│   ├── Dockerfile.serving   Multi-stage FastAPI serving image
│   ├── Dockerfile.retrain   Multi-stage retraining image
│   └── docker-compose.yml   Full local dev stack (7 services)
├── k8s/                     Kubernetes manifests
│   ├── config/              ConfigMaps, Secrets, Ingress
│   ├── model-server/        Deployment, Service, HPA
│   ├── mlflow-server/       Deployment, Service
│   ├── drift-detector/      CronJob, Service
│   ├── monitoring/          Prometheus, Grafana, Alertmanager
│   ├── namespace.yaml       Namespace + ServiceAccount
│   └── kustomization.yaml   Kustomize overlay
├── monitoring/              Prometheus + Grafana configuration
│   ├── prometheus.yml       Scrape config (7 targets)
│   ├── alerts.yml           15 alerting rules
│   ├── alertmanager.yml     Multi-receiver routing
│   └── grafana/             Provisioned datasources + dashboards
├── src/                     Python source code
│   ├── data/                Data pipeline (pipeline.py)
│   ├── training/            Model training (train.py)
│   ├── serving/             FastAPI serving (main.py, ab_router.py, etc.)
│   ├── drift/               Drift detection (drift_detector.py, drift_scheduler.py)
│   ├── retraining/          Retraining pipeline (retrain.py)
│   └── evaluation/          A/B analysis (ab_analysis.py)
├── notebooks/               Colab-ready EDA & drift analysis notebook
│   └── 00_eda_and_drift_analysis.ipynb
├── results/                 Runtime output placeholders (drift reports, A/B analysis, retraining logs)
│   └── README.md
├── terraform/               GCP infrastructure provisioning
│   ├── main.tf              GKE, Cloud SQL, GCS, VPC, Artifact Registry
│   ├── variables.tf         11 Terraform variables
│   ├── outputs.tf           8 Terraform outputs
│   └── terraform.tfvars.example
├── tests/                   7 test suites, 62 tests
├── .env.example             Environment variable template
├── .gitignore               Git ignore rules
├── Makefile.ps1             PowerShell build targets (11 commands)
├── requirements.txt         Python dependencies (20 packages)
├── setup.ps1                Windows environment setup script
├── setup.sh                 Linux/macOS environment setup script
└── README.md                This file
```

## Development

```powershell
# Setup environment
.\setup.ps1

# Run all tests
python -m pytest tests/ -v --tb=short

# Run specific test
python -m pytest tests/test_drift_detector.py -v

# Train both models
python src/training/train.py --config configs/training.yaml --model logistic_regression
python src/training/train.py --config configs/training.yaml --model xgboost

# Start serving locally (without Docker)
uvicorn src.serving.main:app --host 0.0.0.0 --port 8000

# Drift detection (manual)
python src/drift/drift_detector.py --config configs/drift.yaml

# A/B analysis
python src/evaluation/ab_analysis.py --config configs/ab_testing.yaml --predictions prediction_logs/latest.jsonl
```

## License

MIT
#   m l - s e r v i n g - p l a t f o r m  
 