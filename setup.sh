#!/usr/bin/env bash
# =============================================================================
# Production ML Serving Platform — Environment Setup (Linux/macOS)
# =============================================================================
# Usage:
#   chmod +x setup.sh && ./setup.sh          # Full setup
#   ./setup.sh --skip-gcp                    # Skip gcloud/kubectl/helm
#   ./setup.sh --help                        # Show help
#
# For Windows, use: .\setup.ps1
# =============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; }
step()  { echo -e "\n${CYAN}====== $* ======${NC}"; }

SKIP_GCP=false
if [[ "${1:-}" == "--skip-gcp" ]]; then SKIP_GCP=true; fi
if [[ "${1:-}" == "--help" ]]; then
    cat <<'HELP'
setup.sh — Production ML Serving Platform environment setup

Usage:
    ./setup.sh                # Full setup (CLI tools + Python deps)
    ./setup.sh --skip-gcp     # Skip gcloud/kubectl/helm installation
    ./setup.sh --help         # Show this help

What it does:
    1. Checks prerequisites: Python 3.11+, Git, Docker
    2. Creates Python virtual environment and installs dependencies
    3. Installs gcloud CLI, kubectl, and Helm (skippable)
    4. Copies .env.example to .env if not present
    5. Verifies everything works
HELP
    exit 0
fi

# ---------------------------------------------------------------------------
# Step 1: Check prerequisites
# ---------------------------------------------------------------------------
step "Step 1/5 — Checking prerequisites"

info "Checking OS..."
case "$(uname -s)" in
    Linux*)   OS="Linux";;
    Darwin*)  OS="macOS";;
    *)        error "Unsupported OS: $(uname -s)"; exit 1;;
esac
info "OK — $OS"

info "Checking Python..."
PY_VER=$(python3 --version 2>&1 || python --version 2>&1 || echo "not found")
if ! echo "$PY_VER" | grep -qE "Python 3\.(1[1-9]|[2-9][0-9])"; then
    error "Python 3.11+ required. Found: $PY_VER"
    info "Download: https://www.python.org/downloads/"
    exit 1
fi
info "OK — $PY_VER"

info "Checking Git..."
if command -v git &>/dev/null; then
    info "OK — $(git --version)"
else
    warn "Git not found — install via your package manager"
fi

info "Checking Docker..."
if command -v docker &>/dev/null && docker info &>/dev/null; then
    info "OK — $(docker --version)"
else
    error "Docker not found or not running."
    info "Install: https://docs.docker.com/get-docker/"
    exit 1
fi

# ---------------------------------------------------------------------------
# Step 2: Python virtual environment
# ---------------------------------------------------------------------------
step "Step 2/5 — Setting up Python virtual environment"

PYTHON=$(command -v python3 || command -v python)
VENV_DIR="$PWD/.venv"

if [ ! -d "$VENV_DIR" ]; then
    info "Creating virtual environment..."
    "$PYTHON" -m venv "$VENV_DIR"
fi

info "Activating virtual environment..."
source "$VENV_DIR/bin/activate" 2>/dev/null || source "$VENV_DIR/Scripts/activate" 2>/dev/null

info "Upgrading pip..."
pip install --upgrade pip --quiet

info "Installing requirements..."
pip install -r requirements.txt --quiet
info "Python dependencies installed."

# ---------------------------------------------------------------------------
# Step 3: CLI tools (optional)
# ---------------------------------------------------------------------------
if [ "$SKIP_GCP" = false ]; then
    step "Step 3/5 — CLI tools (gcloud, kubectl, helm)"

    if ! command -v gcloud &>/dev/null; then
        warn "gcloud not found."
        info "Install: https://cloud.google.com/sdk/docs/install"
        info "Or use: ./setup.sh --skip-gcp (local dev works without GCP)"
        read -rp "Press Enter after installing gcloud (or type 'skip'): " resp
        if [ "$resp" = "skip" ]; then
            warn "Skipping gcloud"
        fi
    else
        info "gcloud found: $(gcloud --version 2>&1 | head -1)"
    fi

    if ! command -v kubectl &>/dev/null; then
        warn "kubectl not found."
        info "Install: https://kubernetes.io/docs/tasks/tools/"
        read -rp "Press Enter after installing kubectl (or 'skip'): " resp
        if [ "$resp" != "skip" ]; then
            command -v kubectl &>/dev/null && info "kubectl found" || warn "kubectl still not found"
        fi
    else
        info "kubectl found: $(kubectl version --client 2>&1 | head -1)"
    fi

    if ! command -v helm &>/dev/null; then
        warn "Helm not found."
        info "Install: https://helm.sh/docs/intro/install/"
        read -rp "Press Enter after installing Helm (or 'skip'): " resp
        if [ "$resp" != "skip" ]; then
            command -v helm &>/dev/null && info "Helm found" || warn "Helm still not found"
        fi
    else
        info "Helm found: $(helm version --short 2>&1)"
    fi
else
    info "Skipping GCP tool installation (--skip-gcp)"
fi

# ---------------------------------------------------------------------------
# Step 4: Environment file
# ---------------------------------------------------------------------------
step "Step 4/5 — Environment configuration"

if [ ! -f ".env" ]; then
    cp .env.example .env
    info "Created .env from .env.example — edit to match your environment"
else
    info ".env already exists — keeping existing"
fi

# ---------------------------------------------------------------------------
# Step 5: Verification
# ---------------------------------------------------------------------------
step "Step 5/5 — Verification"

source "$VENV_DIR/bin/activate" 2>/dev/null || source "$VENV_DIR/Scripts/activate" 2>/dev/null

info "Checking Python packages..."
python -c "
import numpy, pandas, sklearn, xgboost, fastapi, mlflow, prometheus_client, yaml
print('All core packages OK')
" 2>&1 && info "Python dependencies verified." || error "Some packages failed. Run: pip install -r requirements.txt"

info "Docker status:"
docker info 2>&1 | grep -E "Server Version|OSType" | while IFS= read -r line; do info "  $line"; done

echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  Setup complete!${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""
echo "Next steps:"
echo "  1. Activate venv:     source .venv/bin/activate"
echo "  2. Start services:    make infra       # or: docker compose -f docker/docker-compose.yml up -d"
echo "  3. Train model:       make train       # or: python src/training/train.py --config configs/training.yaml --model xgboost"
echo "  4. View dashboard:    make monitor     # http://localhost:3000 (admin:admin)"
echo ""
echo "Tip: To use GCP, edit .env and set USE_GCP=true with your project details."
