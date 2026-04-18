# Geospatial AI - Satellite Image Classification Module

This module provides a production-ready environment and inference API for classifying satellite imagery (JPG, PNG, and GeoTIFF). It uses a **ResNet-50** backbone and is optimized for remote sensing datasets like **EuroSAT**.

## 🚀 Quick Start (Windows)

1.  **Run the setup script**:
    ```powershell
    .\setup.ps1
    ```
2.  **Start the API server**:
    ```powershell
    .\venv\Scripts\Activate.ps1
    python app.py
    ```

## 🚀 Quick Start (Linux/macOS)

1.  **Run the setup script**:
    ```bash
    chmod +x setup.sh
    ./setup.sh
    ```
2.  **Start the API server**:
    ```bash
    source venv/bin/activate
    python app.py
    ```

## 🛰️ Automated Data Collection
You don't need to manually find images of Gabès! Use these tools to fetch them from space:

1.  **Download Gabès Imagery**:
    ```powershell
    python fetch_gabes_data.py
    ```
    *This fetches recent Sentinel-2 satellite data for the Gabès area.*

2.  **Generate Training Tiles**:
    ```powershell
    python crop_gabes.py
    ```
    *This splits the large image into fragments for the AI to learn from.*

## 📡 API Usage

Once the server is running (default: `http://localhost:8000`), you can send images for classification.

### Python Example
```python
import requests

url = "http://localhost:8000/predict"
file_path = "inputs/sample_satellite_image.tif"

with open(file_path, "rb") as f:
    response = requests.post(url, files={"file": f})

print(response.json())
```

### Curl Example
```bash
curl -X POST "http://localhost:8000/predict" -F "file=@inputs/test_image.jpg"
```

## 📂 Project Structure

-   `model.py`: Contains the `SatelliteClassifier` class (ResNet-50).
-   `app.py`: FastAPI implementation with GeoTIFF support via `rasterio`.
-   `requirements.txt`: Python dependencies.
-   `models/`: Place your trained `.pth` weights here (default: `models/resnet50_eurosat.pth`).
-   `inputs/`: Recommended folder for testing datasets.

## 📊 Recommended Dataset: EuroSAT
To test this model, we recommend downloading the [EuroSAT Dataset](https://github.com/phelber/EuroSAT).
-   Place a few images in the `inputs/` folder.
-   The default classes align with EuroSAT: `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`.

---
*Created by Antigravity - Expert Geospatial ML Engineer*
