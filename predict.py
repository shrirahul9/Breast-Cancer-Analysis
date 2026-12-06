"""
Prediction Utilities for Breast Cancer Detection

This module provides the BreastCancerPredictor class for making predictions
on histopathology images using the trained model.
"""

import sys
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from PIL import Image
from torchvision import transforms

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from model import create_model


class BreastCancerPredictor:
    """
    Predictor class for breast cancer detection.
    
    Loads the trained model and provides methods for inference on images.
    """
    
    def __init__(self, model_path: str, device: str = None, image_size: int = 128):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to trained model (.pth file)
            device: Device to run inference on (auto-detect if None)
            image_size: Input image size (default 128 to match training)
        """
        # Auto-detect device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        self.image_size = image_size
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Image preprocessing (matches training)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        # Class labels
        self.class_names = ['Benign (Non-IDC)', 'Malignant (IDC)']
    
    def _load_model(self, model_path: str) -> nn.Module:
        """Load trained model from checkpoint."""
        model = create_model(num_classes=2, pretrained=False, device=self.device)
        
        # Load weights
        state_dict = torch.load(model_path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.eval()
        
        print(f"[OK] Model loaded from {model_path}")
        print(f"[OK] Running on: {self.device}")
        
        return model
    
    @torch.no_grad()
    def predict_pil(self, image: Image.Image) -> Dict:
        """
        Make prediction on a PIL Image.
        
        Args:
            image: PIL Image object
        
        Returns:
            Dictionary with prediction results
        """
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Preprocess
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Run inference
        with autocast():
            outputs = self.model(tensor)
            probabilities = torch.softmax(outputs, dim=1)
        
        # Get prediction
        confidence, class_id = probabilities.max(1)
        class_id = class_id.item()
        confidence = confidence.item()
        
        return {
            'class_id': class_id,
            'class_name': self.class_names[class_id],
            'confidence': confidence,
            'probabilities': {
                'non_idc': probabilities[0, 0].item(),
                'idc': probabilities[0, 1].item()
            },
            'is_cancer': class_id == 1
        }
    
    @torch.no_grad()
    def predict(self, image_path: str) -> Dict:
        """
        Make prediction on an image file.
        
        Args:
            image_path: Path to image file
        
        Returns:
            Dictionary with prediction results
        """
        image = Image.open(image_path).convert('RGB')
        return self.predict_pil(image)


def main():
    """Test prediction on a sample image."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        return
    
    image_path = sys.argv[1]
    model_path = Path(__file__).parent.parent / 'models' / 'breast_cancer_model.pth'
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return
    
    predictor = BreastCancerPredictor(str(model_path))
    result = predictor.predict(image_path)
    
    print("\n" + "=" * 50)
    print("PREDICTION RESULT")
    print("=" * 50)
    print(f"Prediction:  {result['class_name']}")
    print(f"Confidence:  {result['confidence']*100:.2f}%")
    print("-" * 50)
    print("Probabilities:")
    print(f"  Benign:    {result['probabilities']['non_idc']*100:.2f}%")
    print(f"  Malignant: {result['probabilities']['idc']*100:.2f}%")
    print("=" * 50)


if __name__ == "__main__":
    main()
