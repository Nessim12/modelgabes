from PIL import Image
import os

def generate_dataset(input_dir="inputs", output_dir="dataset/Gabes_Samples", tile_size=256):
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Support multiple formats
    valid_extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    
    source_files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)]
    
    if not source_files:
        print(f"Error: No images found in '{input_dir}'.")
        return

    total_count = 0
    for file_name in source_files:
        source_path = os.path.join(input_dir, file_name)
        img = Image.open(source_path)
        width, height = img.size
        
        print(f"Processing {file_name} ({width}x{height})...")
        
        file_count = 0
        for y in range(0, height - tile_size, tile_size // 2): # Use overlap to get more data
            for x in range(0, width - tile_size, tile_size // 2):
                box = (x, y, x + tile_size, y + tile_size)
                tile = img.crop(box)
                tile = tile.convert("RGB")
                tile_path = os.path.join(output_dir, f"tile_{file_name}_{file_count}.jpg")
                tile.save(tile_path, "JPEG")
                file_count += 1
                total_count += 1
            
    print(f"Success! Created {total_count} satellite fragments in '{output_dir}'.")
    print("Now you can move these images into category folders like 'Industrial' or 'Sea' for training.")

if __name__ == "__main__":
    generate_dataset()

if __name__ == "__main__":
    generate_dataset()
