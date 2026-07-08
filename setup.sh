#!/usr/bin/env bash
# ============================================================
# AAROGYA-DHRUVA — Scaffolding and Installation Setup Script
# ============================================================

set -e

echo "=== 🩺 Starting Aarogya-Dhruva Environment Setup ==="

# 1. Check Python version
if ! command -v python &> /dev/null; then
    echo "❌ Error: Python is not installed. Please install Python 3.10 or higher."
    exit 1
fi

PYTHON_VERSION=$(python -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "✓ Found Python $PYTHON_VERSION"

# 2. Configure virtual environment
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment (.venv)..."
    python -m venv .venv
else
    echo "✓ Virtual environment already exists."
fi

# Determine virtual environment activation path based on OS
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    ACTIVATE_PATH=".venv/Scripts/activate"
else
    ACTIVATE_PATH=".venv/bin/activate"
fi

echo "Activating virtual environment via $ACTIVATE_PATH..."
source "$ACTIVATE_PATH"

# 3. Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# 4. Install dependencies
echo "Installing project dependencies from requirements-dev.txt..."
pip install -r requirements-dev.txt

# 5. Create directories for data and model weights
echo "Creating data and models directories..."
mkdir -p data models/vit_anemia models/phi3-asha-lora models/rag_db

# 6. Run basic verification tests
echo "Running validation unit tests..."
pytest -v

echo "============================================================"
echo "✓ Aarogya-Dhruva Setup Complete!"
echo "To activate the environment: source $ACTIVATE_PATH"
echo "To start the edge server   : uvicorn api.app:app --reload"
echo "To view the browser demo   : Open demo/index.html in browser"
echo "============================================================"