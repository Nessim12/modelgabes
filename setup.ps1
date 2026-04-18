# Geospatial AI Environment Setup Script for Windows

Write-Host "--- Initializing Geospatial AI Environment ---" -ForegroundColor Cyan

# Step 1: Create Virtual Environment
if (!(Test-Path -Path "venv")) {
    Write-Host "[1/3] Creating virtual environment..."
    python -m venv venv
} else {
    Write-Host "[1/3] Virtual environment already exists."
}

# Step 2: Activate and Install Dependencies
Write-Host "[2/3] Installing dependencies..." -ForegroundColor Cyan
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# Step 3: Create directory structure
Write-Host "[3/3] Preparing folders..." -ForegroundColor Cyan
if (!(Test-Path -Path "models")) { New-Item -ItemType Directory -Path "models" }
if (!(Test-Path -Path "inputs")) { New-Item -ItemType Directory -Path "inputs" }
if (!(Test-Path -Path "outputs")) { New-Item -ItemType Directory -Path "outputs" }

Write-Host "--- Setup Complete ---" -ForegroundColor Green
Write-Host "Run the server using: .\venv\Scripts\Activate.ps1; python app.py"
