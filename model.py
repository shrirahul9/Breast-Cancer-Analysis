"""
EfficientNetB0 Model for Breast Cancer Detection

This module defines the neural network architecture matching the Colab-trained model
with frozen backbone and 256-node classifier head.
"""

import torch
import torch.nn as nn
import timm


class BreastCancerClassifier(nn.Module):
    """
    Breast Cancer Classifier using EfficientNetB0 transfer learning.
    
    Architecture matches the Colab-trained model:
        EfficientNetB0 (frozen) -> Classifier (1280->256->2)
    """
    
    def __init__(self, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        
        # Load EfficientNetB0 backbone
        self.backbone = timm.create_model(
            'efficientnet_b0',
            pretrained=False,  # We'll load our own weights
            num_classes=0,
            global_pool='avg'
        )
        
        # Classifier head (matches Colab model: 1280 -> 256 -> 2)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.backbone.num_features, 256),  # 1280 -> 256
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)


def create_model(num_classes: int = 2, pretrained: bool = False, device: str = 'cpu'):
    """Create the model and move to device."""
    model = BreastCancerClassifier(num_classes=num_classes)
    return model.to(device)


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    model = create_model(device=device)
    
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total:,}")
    
    # Test forward pass
    dummy = torch.randn(1, 3, 128, 128).to(device)
    output = model(dummy)
    print(f"Input: {dummy.shape} -> Output: {output.shape}")
