"""
Data Loader for IDC Breast Cancer Histopathology Dataset

This module handles loading, preprocessing, and augmentation of the IDC dataset.
The dataset structure is: patient_id/class/image.png where class 0 = non-cancerous, 1 = cancerous
"""

import os
import random
from pathlib import Path
from typing import Tuple, List, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from sklearn.model_selection import train_test_split


class IDCDataset(Dataset):
    """
    Custom Dataset for IDC Breast Cancer Histopathology images.
    
    Args:
        root_dir: Root directory containing patient folders
        transform: Optional transform to apply to images
        subset: Optional list of (image_path, label) tuples to use
    """
    
    def __init__(
        self, 
        root_dir: str, 
        transform: Optional[transforms.Compose] = None,
        subset: Optional[List[Tuple[str, int]]] = None
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform
        
        if subset is not None:
            self.samples = subset
        else:
            self.samples = self._load_samples()
        
        # Class distribution info
        self.class_counts = self._get_class_counts()
    
    def _load_samples(self) -> List[Tuple[str, int]]:
        """Load all image paths and their labels from the dataset directory."""
        samples = []
        
        # Iterate through patient folders
        for patient_folder in self.root_dir.iterdir():
            if not patient_folder.is_dir():
                continue
            
            # Skip the IDC_regular folder if it exists at root level
            if patient_folder.name.startswith('IDC_regular'):
                continue
                
            # Check for class subfolders (0 and 1)
            for class_folder in patient_folder.iterdir():
                if not class_folder.is_dir():
                    continue
                
                try:
                    label = int(class_folder.name)
                    if label not in [0, 1]:
                        continue
                except ValueError:
                    continue
                
                # Load all images in this class folder
                for img_path in class_folder.iterdir():
                    if img_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                        samples.append((str(img_path), label))
        
        print(f"Loaded {len(samples)} images from {self.root_dir}")
        return samples
    
    def _get_class_counts(self) -> dict:
        """Get count of samples per class."""
        counts = {0: 0, 1: 0}
        for _, label in self.samples:
            counts[label] += 1
        return counts
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_transforms(image_size: int = 224, is_training: bool = True) -> transforms.Compose:
    """
    Get image transforms for training or validation/testing.
    
    Args:
        image_size: Target size for images (default 224 for EfficientNet)
        is_training: Whether to apply data augmentation
    
    Returns:
        Composed transforms
    """
    if is_training:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


def create_data_loaders(
    root_dir: str,
    batch_size: int = 32,
    image_size: int = 224,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    num_workers: int = 4,
    random_seed: int = 42
) -> Tuple[DataLoader, DataLoader, DataLoader, dict]:
    """
    Create train, validation, and test data loaders.
    
    Args:
        root_dir: Root directory containing patient folders
        batch_size: Batch size for data loaders
        image_size: Target image size
        train_ratio: Ratio of data for training
        val_ratio: Ratio of data for validation
        test_ratio: Ratio of data for testing
        num_workers: Number of workers for data loading
        random_seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_weights)
    """
    # Set random seeds for reproducibility
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    
    # Load all samples first (without transforms)
    full_dataset = IDCDataset(root_dir, transform=None)
    all_samples = full_dataset.samples
    
    # Get labels for stratified split
    labels = [label for _, label in all_samples]
    
    # First split: train vs (val + test)
    train_samples, temp_samples, train_labels, temp_labels = train_test_split(
        all_samples, labels,
        test_size=(val_ratio + test_ratio),
        stratify=labels,
        random_state=random_seed
    )
    
    # Second split: val vs test
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=(test_ratio / (val_ratio + test_ratio)),
        stratify=temp_labels,
        random_state=random_seed
    )
    
    print(f"\nDataset split:")
    print(f"  Training:   {len(train_samples):,} samples")
    print(f"  Validation: {len(val_samples):,} samples")
    print(f"  Test:       {len(test_samples):,} samples")
    
    # Create datasets with appropriate transforms
    train_dataset = IDCDataset(
        root_dir, 
        transform=get_transforms(image_size, is_training=True),
        subset=train_samples
    )
    val_dataset = IDCDataset(
        root_dir,
        transform=get_transforms(image_size, is_training=False),
        subset=val_samples
    )
    test_dataset = IDCDataset(
        root_dir,
        transform=get_transforms(image_size, is_training=False),
        subset=test_samples
    )
    
    # Calculate class weights for imbalanced dataset
    train_class_counts = train_dataset.class_counts
    total_train = sum(train_class_counts.values())
    class_weights = {
        0: total_train / (2 * train_class_counts[0]),
        1: total_train / (2 * train_class_counts[1])
    }
    
    print(f"\nClass distribution (training):")
    print(f"  Class 0 (Non-IDC): {train_class_counts[0]:,} ({100*train_class_counts[0]/total_train:.1f}%)")
    print(f"  Class 1 (IDC):     {train_class_counts[1]:,} ({100*train_class_counts[1]/total_train:.1f}%)")
    print(f"\nClass weights: {class_weights}")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, class_weights


if __name__ == "__main__":
    # Test the data loader
    import sys
    
    root_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    
    train_loader, val_loader, test_loader, class_weights = create_data_loaders(
        root_dir=root_dir,
        batch_size=32,
        num_workers=0  # Use 0 for testing
    )
    
    # Test loading a batch
    print("\nTesting batch loading...")
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels: {labels[:10]}")
