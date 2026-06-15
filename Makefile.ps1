param(
    [Parameter(Position=0)]
    [ValidateSet("help","setup","infra","train","serve","monitor","drift","retrain","deploy","clean","logs","ps")]
    [string]$Target = "help"
)

$ROOT = $PSScriptRoot
$VENV_PY = Join-Path $ROOT ".venv\Scripts\python.exe"

function Write-Step  { Write-Host "`e[36m====== $args ======`e[0m" }
function Write-Info  { Write-Host "`e[32m[INFO]`e[0m  $args" }
function Write-Error { Write-Host "`e[31m[ERROR]`e[0m $args" }

function Ensure-Venv {
    if (-not (Test-Path $VENV_PY)) {
        Write-Error "Virtual env not found. Run: .\Makefile.ps1 -Target setup"
        exit 1
    }
}

function Invoke-Help {
    Write-Host @"
Usage: .\Makefile.ps1 -Target <target>

Targets:
  setup       Install Python deps, create venv, verify environment
  infra       Start all docker-compose services (Postgres, MinIO, MLflow, etc.)
  train       Run model training pipeline (v1: LogisticRegression, v2: XGBoost)
  serve       Start FastAPI model serving container
  monitor     Open Prometheus and Grafana URLs in browser
  drift       Run drift detection on prediction logs
  retrain     Run automated retraining pipeline
  deploy      Apply Kubernetes manifests to GKE cluster
  clean       Stop docker-compose and remove containers/volumes
  logs        Tail logs from a specific service (requires -Service param)
  ps          List running docker-compose services

Examples:
  .\Makefile.ps1 -Target setup
  .\Makefile.ps1 -Target infra
  .\Makefile.ps1 -Target train
  .\Makefile.ps1 -Target logs
"@
}

function Invoke-Setup {
    Write-Step "Setting up environment..."
    & "powershell.exe" -File (Join-Path $ROOT "setup.ps1") @args
}

function Invoke-Infra {
    Write-Step "Starting infrastructure with docker-compose..."
    $composeFile = Join-Path $ROOT "docker\docker-compose.yml"
    if (-not (Test-Path $composeFile)) {
        Write-Error "docker-compose.yml not found at $composeFile"
        exit 1
    }
    Set-Location -LiteralPath (Join-Path $ROOT "docker")
    docker compose -f docker-compose.yml --env-file (Join-Path $ROOT ".env") up -d
    if ($LASTEXITCODE -eq 0) {
        Write-Info "All services started. Use '.\Makefile.ps1 -Target ps' to list."
        Write-Info "FastAPI:    http://localhost:8000"
        Write-Info "MLflow UI:  http://localhost:5000"
        Write-Info "MinIO UI:   http://localhost:9001"
        Write-Info "Prometheus: http://localhost:9090"
        Write-Info "Grafana:    http://localhost:3000"
    }
    Set-Location $ROOT
}

function Invoke-Train {
    Write-Step "Running model training pipeline..."
    Ensure-Venv
    $configFile = Join-Path $ROOT "configs\training.yaml"
    if (-not (Test-Path $configFile)) {
        Write-Error "Training config not found at $configFile"
        exit 1
    }
    & $VENV_PY (Join-Path $ROOT "src\training\train.py") --config $configFile
}

function Invoke-Serve {
    Write-Step "Starting model server..."
    Ensure-Venv
    $configFile = Join-Path $ROOT "configs\serving.yaml"
    if (-not (Test-Path $configFile)) {
        Write-Error "Serving config not found at $configFile"
        exit 1
    }
    # Build and start the serving container via docker-compose
    Set-Location -LiteralPath (Join-Path $ROOT "docker")
    docker compose -f docker-compose.yml --env-file (Join-Path $ROOT ".env") up -d model-server
    Set-Location $ROOT
    Write-Info "Model server starting at http://localhost:8000"
    Write-Info "Health check: curl http://localhost:8000/health"
    Write-Info "Prediction:   curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{\"features\": {...}}'"
}

function Invoke-Monitor {
    Write-Step "Opening monitoring dashboards..."
    Write-Info "Prometheus: http://localhost:9090"
    Write-Info "Grafana:    http://localhost:3000 (admin:admin)"
    Start-Process "http://localhost:9090"
    Start-Process "http://localhost:3000"
}

function Invoke-Drift {
    Write-Step "Running drift detection..."
    Ensure-Venv
    $configFile = Join-Path $ROOT "configs\drift.yaml"
    if (-not (Test-Path $configFile)) {
        Write-Error "Drift config not found at $configFile"
        exit 1
    }
    & $VENV_PY (Join-Path $ROOT "src\drift\drift_detector.py") --config $configFile
}

function Invoke-Retrain {
    Write-Step "Running automated retraining..."
    Ensure-Venv
    $configFile = Join-Path $ROOT "configs\retraining.yaml"
    if (-not (Test-Path $configFile)) {
        Write-Error "Retraining config not found at $configFile"
        exit 1
    }
    & $VENV_PY (Join-Path $ROOT "src\retraining\retrain.py") --config $configFile
}

function Invoke-Deploy {
    Write-Step "Deploying to GKE..."
    Write-Info "Ensure: (1) kubectl is configured, (2) docker images are pushed to Artifact Registry"
    Write-Info "kubectl apply -f k8s/..."
    $k8sDir = Join-Path $ROOT "k8s"
    if (-not (Test-Path $k8sDir)) {
        Write-Error "k8s/ directory not found — create it first or run full project setup"
        exit 1
    }
    kubectl apply -f $k8sDir --recursive
    if ($LASTEXITCODE -eq 0) {
        Write-Info "Deployment applied. Watch with: kubectl get pods -w"
    }
}

function Invoke-Clean {
    Write-Step "Stopping all services..."
    Set-Location -LiteralPath (Join-Path $ROOT "docker")
    docker compose -f docker-compose.yml down --volumes --remove-orphans
    if ($LASTEXITCODE -eq 0) {
        Write-Info "All containers stopped and volumes removed."
    }
    Set-Location $ROOT
}

function Invoke-Logs {
    param([string]$Service = "")
    if ([string]::IsNullOrWhiteSpace($Service)) {
        Write-Host "Available services:"
        Set-Location -LiteralPath (Join-Path $ROOT "docker")
        docker compose -f docker-compose.yml ps --services
        Set-Location $ROOT
        $Service = Read-Host "Enter service name"
    }
    Set-Location -LiteralPath (Join-Path $ROOT "docker")
    docker compose -f docker-compose.yml logs -f $Service
    Set-Location $ROOT
}

function Invoke-Ps {
    Set-Location -LiteralPath (Join-Path $ROOT "docker")
    docker compose -f docker-compose.yml ps
    Set-Location $ROOT
}

# Dispatch
switch ($Target) {
    "help"    { Invoke-Help }
    "setup"   { Invoke-Setup }
    "infra"   { Invoke-Infra }
    "train"   { Invoke-Train }
    "serve"   { Invoke-Serve }
    "monitor" { Invoke-Monitor }
    "drift"   { Invoke-Drift }
    "retrain" { Invoke-Retrain }
    "deploy"  { Invoke-Deploy }
    "clean"   { Invoke-Clean }
    "logs"    { Invoke-Logs }
    "ps"      { Invoke-Ps }
    default   { Invoke-Help }
}
