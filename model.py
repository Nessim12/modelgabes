import torch
import torch.nn as nn
from torchvision import models

class SatelliteClassifier(nn.Module):
    """
    ResNet-50 based classifier for satellite imagery.
    Configured for modularity and easy weights loading.
    """
    def __init__(self, num_classes=10, pretrained=True):
        super(SatelliteClassifier, self).__init__()
        # Load a pre-trained ResNet-50 backbone
        # Using weights=models.ResNet50_Weights.DEFAULT for newer torchvision versions
        try:
            self.model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        except AttributeError:
            # Fallback for older torchvision
            self.model = models.resnet50(pretrained=pretrained)
        
        # Modify the final fully connected layer to match the number of classes
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, num_classes)
        
    def forward(self, x):
        return self.model(x)

class SatelliteSegmenter(nn.Module):
    """
    Lightweight U-Net architecture for Satellite Image Segmentation.
    """
    def __init__(self, n_channels=3, n_classes=10):
        super(SatelliteSegmenter, self).__init__()
        
        def double_conv(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            )

        self.inc = double_conv(n_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), double_conv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), double_conv(128, 256))
        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv1 = double_conv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv2 = double_conv(128, 64)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        
        x = self.up1(x3)
        x = torch.cat([x, x2], dim=1)
        x = self.up_conv1(x)
        
        x = self.up2(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up_conv2(x)
        
        return self.outc(x)

def load_model(weights_path=None, num_classes=10, device='cpu', is_segmentation=False):
    """
    Helper function to initialize the model (Classifier or Segmenter).
    """
    if is_segmentation:
        model = SatelliteSegmenter(n_classes=num_classes)
    else:
        model = SatelliteClassifier(num_classes=num_classes, pretrained=(weights_path is None))
    
    if weights_path and torch.os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
    
    model.to(device)
    model.eval()
    return model
