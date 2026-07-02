#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "Virtual environment not found. Running setup first..."
    "$PROJECT_DIR/setup.sh"
fi

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

cd "$PROJECT_DIR"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PROJECT_DIR/.matplotlib}"
mkdir -p "$MPLCONFIGDIR"
python run.py "$@"
