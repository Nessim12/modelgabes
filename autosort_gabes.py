import os
import shutil
import numpy as np
from PIL import Image

def autosort():
    source_dir = "dataset/Gabes_Samples"
    
    if not os.path.exists(source_dir):
        print(f"Error: {source_dir} not found.")
        return

    files = [f for f in os.listdir(source_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"Auto-sorting {len(files)} fragments based on color heuristics...")
    
    moved_count = 0
    for file_name in files:
        path = os.path.join(source_dir, file_name)
        img = Image.open(path).convert("RGB")
        img_np = np.array(img)
        
        # Calculate average colors
        avg_r = np.mean(img_np[:,:,0])
        avg_g = np.mean(img_np[:,:,1])
        avg_b = np.mean(img_np[:,:,2])
        
        # Heuristic Logic
        category = "Residential" # Default
        
        # 1. Sea: High Blue and very low Red/Green
        if avg_b > avg_r * 1.5 and avg_b > avg_g * 1.2:
            category = "Sea"
        # 2. Oasis: High Green
        elif avg_g > avg_r * 1.1 and avg_g > avg_b * 1.1:
            category = "Oasis"
        # 3. Empty/Desert: High Red/Yellow (Brownish)
        elif avg_r > 160 and avg_g > 140 and avg_b < 130:
            category = "Empty"
        # 4. Industrial: Very gray (R, G, B are very close and medium intensity)
        elif abs(avg_r - avg_g) < 10 and abs(avg_g - avg_b) < 10 and avg_r > 100:
            category = "Industrial"
            
        # Move the file
        target_dir = os.path.join("dataset", category)
        os.makedirs(target_dir, exist_ok=True)
        shutil.move(path, os.path.join(target_dir, file_name))
        moved_count += 1

    print(f"Successfully auto-sorted {moved_count} images into subfolders.")
    print("Please check the folders to make sure the AI guessed correctly!")

if __name__ == "__main__":
    autosort()
