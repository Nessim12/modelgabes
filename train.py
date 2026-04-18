import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
from model import SatelliteClassifier

# 1. Settings
DATASET_PATH = "dataset"
MODEL_SAVE_PATH = "models/gabes_expert.pth"
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.001

def train_model():
    if not os.path.exists(DATASET_PATH):
        print(f"Error: No dataset found at {DATASET_PATH}. Please create category folders (Sea, Oasis, etc.) and add photos.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}...")

    # 2. Data Preparation
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = datasets.ImageFolder(DATASET_PATH, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    num_classes = len(dataset.classes)
    print(f"Detected Classes: {dataset.classes}")

    # 3. Model Initialization
    model = SatelliteClassifier(num_classes=num_classes, pretrained=True)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    print("\nStarting Training...")
    model.train()
    for epoch in range(EPOCHS):
        running_loss = 0.0
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(dataloader):.4f}")

    # 5. Save the Brain
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\nTraining Complete! Expert brain saved to {MODEL_SAVE_PATH}")
    print("Restart your app.py to use this new expert brain.")

if __name__ == "__main__":
    train_model()
