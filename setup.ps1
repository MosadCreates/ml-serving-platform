param(
    [switch]$SkipGCP,
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$RED   = "`e[31m"
$GREEN = "`e[32m"
$YELLOW = "`e[33m"
$CYAN  = "`e[36m"
$NC    = "`e[0m"

function Write-Info  { Write-Host "${GREEN}[INFO]${NC}  $args" }
function Write-Warn  { Write-Host "${YELLOW}[WARN]${NC}  $args" }
function Write-Error { Write-Host "${RED}[ERROR]${NC} $args" }
function Write-Step  { Write-Host "`n${CYAN}====== $args ======${NC}" }

if ($Help) {
    Write-Host @"
setup.ps1 — Production ML Serving Platform environment setup

Usage:
    .\setup.ps1                # Full setup (CLI tools + Python deps)
    .\setup.ps1 -SkipGCP       # Skip gcloud/kubectl/helm installation
    .\setup.ps1 -Help          # Show this help

What it does:
    1. Checks prerequisites: Windows 10+, Python 3.11+, Git, Docker Desktop
    2. Creates Python virtual environment and installs dependencies
    3. Offers to install gcloud CLI, kubectl, and Helm (manual download)
    4. Copies .env.example to .env if not present
    5. Verifies everything works
"@
    exit 0
}

# ---------------------------------------------------------------------------
# Step 1: Check prerequisites
# ---------------------------------------------------------------------------
Write-Step "Step 1/5 — Checking prerequisites"

Write-Info "Checking OS..."
$osInfo = Get-CimInstance -ClassName Win32_OperatingSystem
$osVersion = [version]$osInfo.Version
if ($osVersion.Major -lt 10) {
    Write-Error "Windows 10 or later required. Detected: $($osInfo.Caption)"
    exit 1
}
Write-Info "OK — $($osInfo.Caption)"

# Python
Write-Info "Checking Python..."
try {
    $pyVer = (python --version 2>&1)
    if ($pyVer -match "Python (\d+)\.(\d+)") {
        $major = [int]$Matches[1]
        $minor = [int]$Matches[2]
        if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 11)) {
            Write-Error "Python 3.11+ required. Detected: $pyVer"
            Write-Info "Download: https://www.python.org/downloads/"
            exit 1
        }
    }
    Write-Info "OK — $pyVer"
} catch {
    Write-Error "Python not found. Download from: https://www.python.org/downloads/"
    exit 1
}

# Git
Write-Info "Checking Git..."
try {
    $gitVer = (git --version 2>&1)
    Write-Info "OK — $gitVer"
} catch {
    Write-Warn "Git not found. Download from: https://git-scm.com/download/win"
    Write-Warn "Proceeding without Git (recommended for version control)"
}

# Docker
Write-Info "Checking Docker Desktop..."
try {
    $dockerVer = (docker --version 2>&1)
    $composeVer = (docker compose version 2>&1)
    Write-Info "OK — $dockerVer"
    Write-Info "OK — $composeVer"
} catch {
    Write-Error "Docker Desktop not found or not running."
    Write-Info "Download from: https://docs.docker.com/desktop/setup/install/windows-install/"
    Write-Info "Ensure Docker Desktop is running, then re-run this script."
    exit 1
}

# ---------------------------------------------------------------------------
# Step 2: Python virtual environment
# ---------------------------------------------------------------------------
Write-Step "Step 2/5 — Setting up Python virtual environment"

$venvPath = Join-Path $PSScriptRoot ".venv"
if (-not (Test-Path $venvPath)) {
    Write-Info "Creating virtual environment at $venvPath..."
    python -m venv $venvPath
} else {
    Write-Info "Virtual environment already exists — activating"
}

# Activate and upgrade pip
$pip = Join-Path $venvPath "Scripts\pip.exe"
$python = Join-Path $venvPath "Scripts\python.exe"
& $python -m pip install --upgrade pip --quiet

Write-Info "Installing requirements.txt..."
& $pip install -r (Join-Path $PSScriptRoot "requirements.txt") --quiet
if ($LASTEXITCODE -ne 0) {
    Write-Error "pip install failed. Check requirements.txt."
    exit 1
}
Write-Info "Python dependencies installed successfully."

# Registration script
$activateScript = Join-Path $venvPath "Scripts\Activate.ps1"
Write-Info "To activate: $activateScript"

# ---------------------------------------------------------------------------
# Step 3: CLI tools — gcloud, kubectl, helm (manual download)
# ---------------------------------------------------------------------------
if (-not $SkipGCP) {
    Write-Step "Step 3/5 — CLI tools (gcloud, kubectl, helm)"

    # ---- gcloud ----
    $gcloudPath = "$env:ProgramFiles\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
    if (-not (Test-Path $gcloudPath)) {
        Write-Warn "gcloud CLI not found."
        Write-Host ""
        Write-Host "${CYAN}Download gcloud SDK:${NC}"
        Write-Host "  1. Open: https://dl.google.com/dl/cloudsdk/channels/rapid/GoogleCloudSDKInstaller.exe"
        Write-Host "  2. Run the installer (choose for all users, install to: $env:ProgramFiles\Google\Cloud SDK)"
        Write-Host "  3. Restart your terminal after installation"
        Write-Host ""
        $resp = Read-Host "After installing gcloud, press Enter to continue (or type 'skip' to skip)"
        if ($resp -eq "skip") { Write-Warn "Skipping gcloud" }
        else {
            $retry = $true
            while ($retry) {
                if (Test-Path $gcloudPath) {
                    Write-Info "gcloud found at $gcloudPath"
                    & $gcloudPath --version 2>&1 | Select-Object -First 1 | Write-Info
                    $retry = $false
                } else {
                    Write-Warn "gcloud still not detected at $gcloudPath"
                    $resp2 = Read-Host "Retry detection? (y/n)"
                    if ($resp2 -ne "y") { $retry = $false; Write-Warn "Skipping gcloud" }
                }
            }
        }
    } else {
        Write-Info "gcloud found at $gcloudPath"
        & $gcloudPath --version 2>&1 | Select-Object -First 1 | Write-Info
    }

    # ---- kubectl ----
    $kubectlPath = "$env:ProgramData\chocolatey\bin\kubectl.exe"
    if (-not (Test-Path $kubectlPath)) { $kubectlPath = "$env:LOCALAPPDATA\Microsoft\WindowsApps\kubectl.exe" }
    if (-not (Test-Path $kubectlPath)) { $kubectlPath = "$env:USERPROFILE\.kubectl\kubectl.exe" }
    $kubectlInPath = $null
    try { $kubectlInPath = (Get-Command kubectl -ErrorAction Stop).Source } catch {}
    if (-not $kubectlInPath) {
        Write-Warn "kubectl not found."
        Write-Host ""
        Write-Host "${CYAN}Download kubectl:${NC}"
        Write-Host "  1. Open: https://dl.k8s.io/release/v1.30.0/bin/windows/amd64/kubectl.exe"
        Write-Host "  2. Save to: $env:USERPROFILE\.kubectl\kubectl.exe"
        Write-Host "  3. Add that directory to your PATH environment variable"
        Write-Host ""
        $resp = Read-Host "After downloading, press Enter to continue (or 'skip')"
        if ($resp -ne "skip") {
            $kubectlDir = "$env:USERPROFILE\.kubectl"
            if ((Test-Path "$kubectlDir\kubectl.exe")) {
                Write-Info "kubectl found at $kubectlDir\kubectl.exe"
                if (-not ($env:Path -like "$kubectlDir*")) {
                    Write-Warn "Add $kubectlDir to your PATH, or use: `$env:Path += ';$kubectlDir'"
                }
            } else {
                Write-Warn "kubectl still not detected — skipping"
            }
        } else {
            Write-Warn "Skipping kubectl"
        }
    } else {
        Write-Info "kubectl found at $kubectlInPath"
    }

    # ---- Helm ----
    $helmInPath = $null
    try { $helmInPath = (Get-Command helm -ErrorAction Stop).Source } catch {}
    if (-not $helmInPath) {
        Write-Warn "Helm not found."
        Write-Host ""
        Write-Host "${CYAN}Download Helm:${NC}"
        Write-Host "  1. Open: https://get.helm.sh/helm-v3.15.0-windows-amd64.zip"
        Write-Host "  2. Extract to: $env:USERPROFILE\.helm\"
        Write-Host "     (so that helm.exe is at $env:USERPROFILE\.helm\windows-amd64\helm.exe)"
        Write-Host "  3. Add that directory to your PATH environment variable"
        Write-Host ""
        $resp = Read-Host "After downloading, press Enter to continue (or 'skip')"
        if ($resp -ne "skip") {
            $helmDirs = @(
                "$env:USERPROFILE\.helm\windows-amd64\helm.exe",
                "$env:USERPROFILE\.helm\helm.exe",
                "$env:ProgramData\chocolatey\bin\helm.exe"
            )
            $foundHelm = $false
            foreach ($p in $helmDirs) {
                if (Test-Path $p) { Write-Info "Helm found at $p"; $foundHelm = $true; break }
            }
            if (-not $foundHelm) { Write-Warn "Helm still not detected — skipping" }
        } else {
            Write-Warn "Skipping Helm"
        }
    } else {
        Write-Info "Helm found at $helmInPath"
    }

    Write-Step "GCP Authentication (optional)"
    Write-Host "If you have a GCP project, authenticate now."
    $doAuth = Read-Host "Authenticate with gcloud? (y/N)"
    if ($doAuth -eq "y" -and (Test-Path $gcloudPath)) {
        & $gcloudPath auth login
        $projectId = Read-Host "Enter GCP project ID"
        if ($projectId) {
            & $gcloudPath config set project $projectId
            Write-Info "Enabled required APIs..."
            & $gcloudPath services enable container.googleapis.com storage.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com
        }
    } else {
        Write-Info "GCP auth skipped — local dev with MinIO is fully functional"
    }
} else {
    Write-Info "Skipping GCP tool installation (--SkipGCP flag)"
}

# ---------------------------------------------------------------------------
# Step 4: Environment file
# ---------------------------------------------------------------------------
Write-Step "Step 4/5 — Environment configuration"

$envFile = Join-Path $PSScriptRoot ".env"
if (-not (Test-Path $envFile)) {
    Copy-Item (Join-Path $PSScriptRoot ".env.example") $envFile
    Write-Info "Created .env from .env.example — edit it to match your environment"
} else {
    Write-Info ".env already exists — keeping existing configuration"
}

# ---------------------------------------------------------------------------
# Step 5: Verification
# ---------------------------------------------------------------------------
Write-Step "Step 5/5 — Verification"

Write-Info "Checking Python packages..."
& $python -c "import numpy; import pandas; import sklearn; import xgboost; import fastapi; import mlflow; import prometheus_client; import yaml; print('All core packages OK')" 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Info "All Python dependencies verified."
} else {
    Write-Error "Some Python packages failed to import. Run: pip install -r requirements.txt"
}

Write-Info "Docker status:"
docker info 2>&1 | Select-String "Server Version|Name" | ForEach-Object { Write-Info "  $_" }

Write-Host ""
Write-Host "${GREEN}============================================${NC}"
Write-Host "${GREEN}  Setup complete!${NC}"
Write-Host "${GREEN}============================================${NC}"
Write-Host ""
Write-Host "Next steps:"
Write-Host "  1. Activate venv:    .\.venv\Scripts\Activate.ps1"
Write-Host "  2. Start services:   .\Makefile.ps1 -Target infra"
Write-Host "  3. Train model:      .\Makefile.ps1 -Target train"
Write-Host "  4. View dashboard:   .\Makefile.ps1 -Target monitor"
Write-Host ""
Write-Host "${YELLOW}Tip:${NC} To use GCP, edit .env and set USE_GCP=true with your project details."
Write-Host ""
