import os
import pystac_client
import rioxarray
import xarray as xr
import numpy as np
from PIL import Image

def fetch_gabes():
    # 1. Connect to Earth Search
    print("Connecting to satellite catalog...")
    URL = "https://earth-search.aws.element84.com/v1"
    catalog = pystac_client.Client.open(URL)
    
    # 2. Gabes Bounding Box
    bbox = [10.05, 33.85, 10.18, 33.98]
    
    print("Searching for recent clear imagery of Gabes, Tunisia...")
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime="2024-01-01/2026-04-18",
        query={"eo:cloud_cover": {"lt": 5}},
        sortby=[{"field": "properties.datetime", "direction": "desc"}]
    )
    
    items = list(search.items())
    if not items:
        print("No clear images found.")
        return

    item = items[0]
    print(f"Using imagery from {item.datetime}")
    
    # 3. Use the 'visual' asset (True Color RGB COG)
    visual_url = item.assets["visual"].href
    print("Fetching visual data from cloud storage...")
    
    # 4. Open and Clip directly from the URL
    print("Connecting to cloud asset (lazy loading headers)...")
    try:
        with rioxarray.open_rasterio(visual_url) as rds:
            print(f"Full image dimensions: {rds.rio.width}x{rds.rio.height}")
            
            print(f"Clipping to selection: {bbox}")
            clipped = rds.rio.clip_box(
                minx=bbox[0], miny=bbox[1], maxx=bbox[2], maxy=bbox[3], 
                crs="EPSG:4326"
            )
            
            print(f"Download size: {clipped.rio.width}x{clipped.rio.height} pixels.")
            print("Downloading pixel data now...")
            img_values = clipped.values
            print("Download complete.")
    except Exception as e:
        print(f"Error during download: {e}")
        return
        
    print("Processing image data...")
    # Transpose to (Y, X, Bands)
    img_array = img_values.transpose(1, 2, 0)
    
    # Normalize if necessary (Visual is usually 8-bit, but check)
    if img_array.max() > 255:
        img_array = (img_array / (img_array.max() / 255.0)).astype(np.uint8)
    else:
        img_array = img_array.astype(np.uint8)
        
    # 5. Save
    os.makedirs("inputs", exist_ok=True)
    output_jpg = "inputs/gabes_preview.jpg"
    img = Image.fromarray(img_array)
    img.save(output_jpg)
    print(f"Success! Satellite preview saved to: {output_jpg}")
    print("\nNext step: Run 'python crop_gabes.py' to generate your training dataset.")

if __name__ == "__main__":
    fetch_gabes()
