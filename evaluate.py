"""
Evaluation Script for Breast Cancer Detection Model

This script generates comprehensive evaluation metrics and visualizations:
- Confusion Matrix
- ROC Curve with AUC
- Training History Plots
- Metrics JSON (accuracy, precision, recall, F1, specificity)
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import autocast
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from data_loader import create_data_loaders
from model import create_model


def load_model(model_path: str, device: str = 'cuda') -> nn.Module:
    """Load trained model from checkpoint."""
    model = create_model(num_classes=2, pretrained=False, device=device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def get_predictions(
    model: nn.Module,
    data_loader,
    device: str = 'cuda'
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get model predictions on a dataset.
    
    Returns:
        Tuple of (true_labels, predicted_labels, probabilities)
    """
    model.eval()
    
    all_labels = []
    all_preds = []
    all_probs = []
    
    for images, labels in tqdm(data_loader, desc='Evaluating'):
        images = images.to(device)
        
        with autocast():
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
        
        _, predicted = outputs.max(1)
        
        all_labels.extend(labels.numpy())
        all_preds.extend(predicted.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of class 1 (IDC)
    
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str,
    class_names: List[str] = ['Non-IDC', 'IDC']
):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 16}
    )
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    
    # Add percentages
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            percentage = cm[i, j] / total * 100
            plt.text(
                j + 0.5, i + 0.7,
                f'({percentage:.1f}%)',
                ha='center', va='center',
                fontsize=10, color='gray'
            )
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to {save_path}")


def plot_roc_curve(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    save_path: str
):
    """Plot and save ROC curve."""
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='#2563eb', lw=2, label=f'ROC Curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Random Classifier')
    
    # Fill area under curve
    plt.fill_between(fpr, tpr, alpha=0.3, color='#2563eb')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=16, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved ROC curve to {save_path}")
    
    return roc_auc


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    save_path: str
):
    """Plot and save Precision-Recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color='#059669', lw=2, label=f'PR Curve (AUC = {pr_auc:.4f})')
    
    plt.fill_between(recall, precision, alpha=0.3, color='#059669')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
    plt.legend(loc='lower left', fontsize=11)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved precision-recall curve to {save_path}")
    
    return pr_auc


def plot_training_history(history_path: str, save_path: str):
    """Plot and save training history."""
    with open(history_path) as f:
        history = json.load(f)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Loss plot
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    train_acc_pct = [a * 100 for a in history['train_acc']]
    val_acc_pct = [a * 100 for a in history['val_acc']]
    axes[1].plot(epochs, train_acc_pct, 'b-', label='Training Accuracy', linewidth=2)
    axes[1].plot(epochs, val_acc_pct, 'r-', label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    # Learning rate plot
    axes[2].plot(epochs, history['learning_rate'], 'g-', linewidth=2)
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('Learning Rate', fontsize=12)
    axes[2].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[2].set_yscale('log')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved training history to {save_path}")


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray
) -> Dict:
    """Calculate comprehensive evaluation metrics."""
    # Confusion matrix values
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred)),
        'recall': float(recall_score(y_true, y_pred)),  # Sensitivity
        'f1_score': float(f1_score(y_true, y_pred)),
        'specificity': float(tn / (tn + fp)),
        'roc_auc': float(auc(*roc_curve(y_true, y_probs)[:2])),
        'confusion_matrix': {
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp)
        },
        'total_samples': int(len(y_true)),
        'class_distribution': {
            'non_idc': int((y_true == 0).sum()),
            'idc': int((y_true == 1).sum())
        }
    }
    
    return metrics


def main():
    """Main evaluation function."""
    # Paths
    project_dir = Path(__file__).parent.parent
    model_path = project_dir / 'models' / 'breast_cancer_model.pth'
    history_path = project_dir / 'models' / 'training_history.json'
    eval_dir = project_dir / 'evaluation'
    
    # Create evaluation directory
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    # Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Check if model exists
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please run train.py first to train the model.")
        return
    
    # Load model
    print("\nLoading trained model...")
    model = load_model(str(model_path), device)
    
    # Create test data loader
    print("\nLoading test dataset...")
    _, _, test_loader, _ = create_data_loaders(
        root_dir=str(project_dir),
        batch_size=32,
        num_workers=4
    )
    
    # Get predictions
    print("\nGenerating predictions on test set...")
    y_true, y_pred, y_probs = get_predictions(model, test_loader, device)
    
    # Generate visualizations
    print("\nGenerating evaluation visualizations...")
    
    # Confusion Matrix
    plot_confusion_matrix(
        y_true, y_pred,
        str(eval_dir / 'confusion_matrix.png')
    )
    
    # ROC Curve
    roc_auc = plot_roc_curve(
        y_true, y_probs,
        str(eval_dir / 'roc_curve.png')
    )
    
    # Precision-Recall Curve
    pr_auc = plot_precision_recall_curve(
        y_true, y_probs,
        str(eval_dir / 'precision_recall_curve.png')
    )
    
    # Training History
    if history_path.exists():
        plot_training_history(
            str(history_path),
            str(eval_dir / 'training_history.png')
        )
    
    # Calculate and save metrics
    print("\nCalculating evaluation metrics...")
    metrics = calculate_metrics(y_true, y_pred, y_probs)
    
    with open(eval_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {eval_dir / 'metrics.json'}")
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Test Samples: {metrics['total_samples']:,}")
    print(f"  - Non-IDC: {metrics['class_distribution']['non_idc']:,}")
    print(f"  - IDC:     {metrics['class_distribution']['idc']:,}")
    print("-"*60)
    print(f"Accuracy:    {metrics['accuracy']*100:.2f}%")
    print(f"Precision:   {metrics['precision']*100:.2f}%")
    print(f"Recall:      {metrics['recall']*100:.2f}%")
    print(f"F1 Score:    {metrics['f1_score']*100:.2f}%")
    print(f"Specificity: {metrics['specificity']*100:.2f}%")
    print(f"ROC AUC:     {metrics['roc_auc']:.4f}")
    print("-"*60)
    print("Confusion Matrix:")
    print(f"  True Negatives:  {metrics['confusion_matrix']['true_negatives']:,}")
    print(f"  False Positives: {metrics['confusion_matrix']['false_positives']:,}")
    print(f"  False Negatives: {metrics['confusion_matrix']['false_negatives']:,}")
    print(f"  True Positives:  {metrics['confusion_matrix']['true_positives']:,}")
    print("="*60)
    print(f"\nAll evaluation files saved to: {eval_dir}")


if __name__ == "__main__":
    main()
