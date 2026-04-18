#!/bin/bash
# Geospatial AI Environment Setup Script

echo "--- Initializing Geospatial AI Environment ---"

# Step 1: Create Virtual Environment
if [ ! -d "venv" ]; then
    echo "[1/3] Creating virtual environment..."
    python -m venv venv
else
    echo "[1/3] Virtual environment already exists."
fi

# Step 2: Activate and Install Dependencies
echo "[2/3] Installing dependencies..."
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Step 3: Create directory structure
echo "[3/3] Preparing folders..."
mkdir -p models inputs outputs

echo "--- Setup Complete ---"
echo "Run the server using: source venv/bin/activate && python app.py"
