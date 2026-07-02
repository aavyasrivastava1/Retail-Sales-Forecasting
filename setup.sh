#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"

echo "==> Setting up Retail Sales Forecasting environment"

if ! command -v python3 &>/dev/null; then
    echo "Error: python3 is required but not found."
    exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
    echo "==> Creating virtual environment at .venv"
    python3 -m venv "$VENV_DIR"
fi

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

echo "==> Installing dependencies"
pip install --upgrade pip --quiet
pip install -r "$PROJECT_DIR/requirements.txt"

echo ""
echo "Setup complete. Run the pipeline with:"
echo "  ./run.sh"
echo ""
echo "Or activate manually:"
echo "  source .venv/bin/activate"
