#!/bin/bash
echo "==================================================="
echo "  Starting AgriSight Rover Mission Control Setup"
echo "==================================================="

# Check for Python3
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Python3 could not be found. Please install Python 3.10+."
    exit 1
fi

# Create venv if missing
if [ ! -d "venv" ]; then
    echo "[1/3] Creating virtual environment (venv)..."
    python3 -m venv venv
fi

# Activate and Install
source venv/bin/activate
echo "[2/3] Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Launch App
echo "[3/3] Launching Mission Control..."
python app.py