import requests
import os

# Configuration
URL_PREDICT = "http://localhost:8000/predict"
URL_SEGMENT = "http://localhost:8000/segment"
GABES_IMAGE = "inputs/gabes.png"

def run_analysis():
    print(f"--- Full AI Analysis: {GABES_IMAGE} ---")
    
    if not os.path.exists(GABES_IMAGE):
        print(f"Error: {GABES_IMAGE} not found!")
        return

    try:
        with open(GABES_IMAGE, 'rb') as f:
            file_data = f.read()
            
        # 1. Classification
        print("Step 1: Classification...")
        res_class = requests.post(URL_PREDICT, files={'file': ('gabes.png', file_data)})
        if res_class.status_code == 200:
            data = res_class.json()
            print(f"Result: {data['predicted_class']} ({data['confidence']*100:.2f}%)")
        
        # 2. Segmentation
        print("\nStep 2: Segmentation (Mapping)...")
        res_seg = requests.post(URL_SEGMENT, files={'file': ('gabes.png', file_data)})
        if res_seg.status_code == 200:
            data = res_seg.json()
            print(f"Map saved to: {data['mask_url']}")
            print("Done!")
        else:
            print(f"Segmentation Error: {res_seg.text}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    run_analysis()
