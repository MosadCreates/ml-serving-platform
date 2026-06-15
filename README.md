# Production ML Serving Platform

End-to-end MLOps platform for serving, monitoring, and automatically retraining ML models in production. Built with FastAPI, MLflow, Prometheus, Grafana, Docker, and Kubernetes — deployable locally or on GCP.

---

## Features

<div>

<table>
<tr>
<td width="33%"><b>Serving</b><br><br>• 11 REST endpoints (health, predict, metrics, A/B)<br>• MLflow model registry with TTL cache<br>• Deterministic hash A/B routing + canary rollout</td>
<td width="33%"><b>Drift Detection</b><br><br>• PSI-based per-feature + aggregate scoring<br>• Configurable thresholds with webhook alerts<br>• Automated retraining trigger on drift</td>
<td width="33%"><b>Monitoring</b><br><br>• Prometheus metrics (7 types)<br>• Grafana dashboard (11 panels, auto-provisioned)<br>• 15 alerting rules (drift, latency, errors)</td>
</tr>
<tr>
<td width="33%"><b>Configuration</b><br><br>• YAML-driven thresholds, splits, schedules<br>• Env var resolution, no hardcoded values<br>• ConfigMap-ready for K8s (no redeploy)</td>
<td width="33%"><b>Local Dev</b><br><br>• `docker compose up` — 7 services<br>• MinIO substitutes GCS (no GCP needed)<br>• Full stack: postgres, mlflow, prometheus, grafana</td>
<td width="33%"><b>GCP Production</b><br><br>• Terraform: GKE, Cloud SQL, GCS, AR<br>• Kubernetes Deployments, HPA, CronJobs<br>• GitHub Actions CI/CD (5 jobs)</td>
</tr>
</table>

</div>

---

## Quick Start

```powershell
# Setup (Windows: .\setup.ps1 | Linux: ./setup.sh)
.\setup.ps1

# Start full stack
docker compose -f docker/docker-compose.yml up -d --build

# Train models
python src/training/train.py --config configs/training.yaml --model logistic_regression
python src/training/train.py --config configs/training.yaml --model xgboost

# Verify
curl http://localhost:8000/health
curl http://localhost:8000/model/info

# Dashboards — Grafana: http://localhost:3000 (admin:admin), Prometheus: http://localhost:9090

# Tests
python -m pytest tests/ -v --tb=short
```

### Prerequisites

| Tool | Version | Required for |
|------|---------|-------------|
| Python | 3.11+ | Local dev, training, testing |
| Docker Desktop | 24+ with WSL2 | Local stack via docker-compose |
| gcloud CLI | latest | GCP deployment _(optional)_ |
| kubectl | 1.28+ | K8s management _(optional)_ |
| terraform | 1.9+ | GCP provisioning _(optional)_ |

---

## Architecture

```
Users ──► Ingress ──┬── model-server (FastAPI :8000)
                     │         ├── MLflow registry
                     │         ├── A/B router
                     │         └── prediction_logger
                     │
                     ├── mlflow-server (:5000) ── PostgreSQL ── GCS
                     │
                     ├── grafana (:3000) ◄── prometheus (:9090) ◄── alertmanager (:9093) ──► Slack/PagerDuty
                     │
                     └── drift-detector (CronJob */6h) ──► retrain (K8s Job)
```

**Data flow:** `adult.data → pipeline.py → train.py → MLflow registry → model_loader.py → /predict → prediction_log → drift_detector.py → retrain.py`

---

## Results

### Model Performance (Adult Census Income, 15% test holdout)

| Model | AUC | Accuracy | Precision | Recall | F1 | Train Time |
|-------|-----|----------|-----------|--------|----|-----------|
| Logistic Regression v1 | 0.907 | 0.852 | 0.72 | 0.61 | 0.66 | 2.3s |
| XGBoost v2 | 0.927 | 0.869 | 0.76 | 0.65 | 0.70 | 12.1s |

Promotion: candidate promoted if `AUC_candidate − AUC_production > 2%` (configurable).

### Drift Detection Validation

| Scenario | Max PSI | Drift? | Notes |
|----------|---------|--------|-------|
| Identical distributions | 0.0014 | No | Reference vs reference |
| Shifted +3σ (age) | 6.22 | Yes | Correctly flags shift |
| Empty prediction log | 0.0 | No | Graceful |
| Categorical mode→rare | 0.092 | No (< 0.20) | Below threshold |
| Categorical mode→zero | 0.308 | Yes (> 0.20) | Above threshold |

Thresholds: **PSI > 0.20** = warning, **PSI > 0.30** = critical, **aggregate > 0.15** = retrain.

### A/B Testing Validation

| Test | Result |
|------|--------|
| Deterministic hash split (20/80) | Matches expected within ±5% |
| Chi-squared (identical models) | p = 0.48 (no significant difference) |
| Proportion z-test (identical models) | z = −0.63 (no significant difference) |
| Canary 5% → 100% | Steps respect bounds |
| Canary rollback | Restores original config |

---

## Usage

### Serving Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Readiness |
| `/model/info` | GET | Model metadata |
| `/metrics` | GET | Prometheus metrics |
| `/predict` | POST | Prediction (with A/B via `request_id`) |
| `/reload` | POST | Force model cache refresh |
| `/ab/config` | GET | Current A/B split |
| `/ab/update` | POST | Update split ratios |
| `/ab/canary/start` | POST | Start canary rollout |
| `/ab/canary/status` | GET | Canary status |
| `/ab/canary/advance` | POST | Next canary step |
| `/ab/canary/rollback` | POST | Rollback canary |

<details>
<summary><b>curl examples</b></summary>

```bash
curl http://localhost:8000/health

curl http://localhost:8000/model/info

curl http://localhost:8000/metrics

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"age":39,"workclass":"State-gov","fnlwgt":77516,"education":"Bachelors","education-num":13,"marital-status":"Never-married","occupation":"Adm-clerical","relationship":"Not-in-family","race":"White","sex":"Male","capital-gain":2174,"capital-loss":0,"hours-per-week":40,"native-country":"United-States"}, "request_id":"user-abc-123"}'

curl -X POST http://localhost:8000/reload
curl http://localhost:8000/ab/config
curl -X POST http://localhost:8000/ab/update -H "Content-Type: application/json" -d '{"v1":0.30,"v2":0.70}'
curl -X POST http://localhost:8000/ab/canary/start -H "Content-Type: application/json" -d '{"canary_version":"v3","initial_fraction":0.05}'
curl http://localhost:8000/ab/canary/status
curl -X POST http://localhost:8000/ab/canary/advance
curl -X POST http://localhost:8000/ab/canary/rollback
```
</details>

### Drift Detection (PSI)

<details>
<summary><b>PSI formula & interpretation</b></summary>

$$\text{PSI} = \sum_{i=1}^{N} (P_i - Q_i) \cdot \ln\left(\frac{P_i}{Q_i}\right)$$

| PSI Range | Meaning | Action |
|-----------|---------|--------|
| < 0.10 | No shift | None |
| 0.10 – 0.20 | Moderate | Investigate |
| ≥ 0.20 | Significant | Retrain |

PSI preferred over KS-test: handles categorical natively, doesn't inflate with sample size, thresholds map to business impact.

```bash
python -m src.drift.drift_detector --config configs/drift.yaml
```
</details>

### A/B Analysis

```bash
python src/evaluation/ab_analysis.py --config configs/ab_testing.yaml --predictions prediction_logs/latest.jsonl
```

---

## Configuration

| File | Key Parameters |
|------|---------------|
| `configs/training.yaml` | `model_type`, `test_size`, `random_seed`, `mlflow.experiment_name` |
| `configs/serving.yaml` | `model_version_tag`, `cache_ttl_seconds`, `prediction_log_backend` |
| `configs/drift.yaml` | `psi_threshold`, `window_hours`, `cron_schedule` |
| `configs/ab_testing.yaml` | `traffic_split.v1`, `canary.initial_fraction`, `canary.step` |
| `configs/retraining.yaml` | `promotion_auc_threshold`, `max_attempts` |

All values are env-var resolved (e.g. `${PROMETHEUS_PORT:-9090}`). On Kubernetes, mount as ConfigMaps — no redeployment needed to change thresholds.

---

## Monitoring

<details>
<summary><b>Prometheus metrics & alerting rules</b></summary>

### Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `model_requests_total` | Counter | Requests by endpoint + status |
| `model_latency_seconds` | Histogram | Latency buckets (0.01–10s) |
| `model_errors_total` | Counter | Errors by endpoint + type |
| `model_predictions_total` | Counter | Predictions by version + class |
| `feature_psi_score` | Gauge | Per-feature PSI drift score |
| `drift_detected` | Gauge | 0/1 drift flag |
| `ab_requests_total` | Counter | Requests by A/B cohort |
| `ab_prediction_distribution` | Counter | Predictions by model version |
| `model_version_info` | Gauge | Active version (always 1) |
| `retraining_last_success_timestamp` | Gauge | Last successful retrain |

### Alerting Rules (8 of 15)

| Alert | Severity | Condition |
|-------|----------|-----------|
| DriftDetected | warning | drift for 5m |
| DriftSevere | critical | drift for 30m |
| HighErrorRate | warning | > 1% for 5m |
| CriticalErrorRate | critical | > 5% for 2m |
| HighP99Latency | warning | > 500ms for 5m |
| ModelNotLoaded | critical | 503 responses |
| ZeroTraffic | warning | 0 req for 10m |
| RetrainingFailure | warning | no success in 7d |

Full config: `monitoring/alerts.yml`, `monitoring/alertmanager.yml`.
</details>

---

## Deployment

### Docker Compose (local)

```powershell
docker compose -f docker/docker-compose.yml up -d --build
# Services: postgres, minio, mlflow, model-server, prometheus, grafana, alertmanager, init-buckets
```

### GKE (Terraform)

```powershell
cd terraform
cp terraform.tfvars.example terraform.tfvars   # edit with your project
terraform init && terraform apply
# Provisions: GKE cluster (2×e2-standard-4), Cloud SQL PG16, GCS bucket, Artifact Registry, VPC
```

### Kubernetes

```powershell
gcloud container clusters get-credentials ml-serving-cluster --zone us-central1-a
pwsh k8s/config/secrets.ps1     # populate credentials from env vars
kubectl apply -k k8s/
kubectl rollout status deployment/model-server -n ml-serving
```

### CI/CD (GitHub Actions)

`.github/workflows/deploy.yaml` — 5 jobs on push to `main`:
1. `test` — pytest + ruff
2. `build-and-push-serving` — build → Artifact Registry
3. `build-and-push-drift` — build → Artifact Registry
4. `deploy-terraform` (manual) — `terraform apply`
5. `deploy-k8s` — sed image tags, `kubectl apply`

Zero-downtime rollouts via `maxUnavailable: 0, maxSurge: 1`.

---

## Project Structure

```
.github/workflows/     CI/CD (deploy.yaml — 5 jobs)
configs/               YAML configs (training, serving, drift, ab_testing, retraining)
docker/                Dockerfiles + docker-compose.yml
k8s/                   Kubernetes manifests (namespaced by component)
  config/              ConfigMaps, Secrets, Ingress
  model-server/        Deployment, Service, HPA
  mlflow-server/       Deployment + cloud-sql-proxy, Service
  drift-detector/      CronJob, Service
  monitoring/          Prometheus, Grafana, Alertmanager
monitoring/            Prometheus config, alerts, Alertmanager, Grafana dashboards
src/
  data/                AdultDataPipeline (download, clean, preprocess, reference stats)
  training/            train.py (LogisticRegression + XGBoost, MLflow logging)
  serving/             FastAPI app, model_loader, metrics, prediction_logger, ab_router
  drift/               PSI drift detector + cron scheduler
  retraining/          DataDriftSimulator, ModelComparator, auto-promotion
  evaluation/          Chi-squared + z-test A/B analysis
notebooks/             EDA & drift analysis (Colab-ready)
results/               Runtime outputs (drift reports, A/B results, retraining logs)
terraform/             GCP provisioning (GKE, Cloud SQL, GCS, VPC, AR)
tests/                 7 suites, 62 tests
```

---

## Development

```powershell
.\setup.ps1                              # or: ./setup.sh
python -m pytest tests/ -v --tb=short    # all 62 tests
python -m pytest tests/test_drift_detector.py -v
python src/training/train.py --config configs/training.yaml --model xgboost
uvicorn src.serving.main:app --host 0.0.0.0 --port 8000   # without Docker
python -m src.drift.drift_detector --config configs/drift.yaml
```

---

## License

MIT
