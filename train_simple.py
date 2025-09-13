#!/usr/bin/env python3
"""
Simple training script for AiCAR project without wandb.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models
import logging
import numpy as np
from pathlib import Path

# Import local modules
from src.data_prep import DataPreprocessor
from src.config import *

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_simple_model(num_classes_cleanliness=2, num_classes_integrity=2):
    """Create a simple multi-task model."""
    # Load pretrained ResNet18
    backbone = models.resnet18(pretrained=True)
    
    # Remove the final classification layer
    backbone = nn.Sequential(*list(backbone.children())[:-1])
    
    # Add custom heads for each task
    class MultiTaskModel(nn.Module):
        def __init__(self, backbone, num_classes_cleanliness, num_classes_integrity):
            super().__init__()
            self.backbone = backbone
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.flatten = nn.Flatten()
            
            # Task-specific heads
            self.cleanliness_head = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(512, num_classes_cleanliness)
            )
            self.integrity_head = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(512, num_classes_integrity)
            )
        
        def forward(self, x):
            features = self.backbone(x)
            features = self.avgpool(features)
            features = self.flatten(features)
            
            cleanliness_out = self.cleanliness_head(features)
            integrity_out = self.integrity_head(features)
            
            return {
                'cleanliness': cleanliness_out,
                'integrity': integrity_out
            }
    
    return MultiTaskModel(backbone, num_classes_cleanliness, num_classes_integrity)

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct_cleanliness = 0
    correct_integrity = 0
    total_samples = 0
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(device)
        cleanliness_labels = labels['cleanliness'].to(device)
        integrity_labels = labels['integrity'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        
        # Calculate losses
        loss_cleanliness = criterion(outputs['cleanliness'], cleanliness_labels)
        loss_integrity = criterion(outputs['integrity'], integrity_labels)
        total_loss_batch = loss_cleanliness + loss_integrity
        
        total_loss_batch.backward()
        optimizer.step()
        
        total_loss += total_loss_batch.item()
        
        # Calculate accuracy
        _, pred_cleanliness = torch.max(outputs['cleanliness'], 1)
        _, pred_integrity = torch.max(outputs['integrity'], 1)
        
        correct_cleanliness += (pred_cleanliness == cleanliness_labels).sum().item()
        correct_integrity += (pred_integrity == integrity_labels).sum().item()
        total_samples += images.size(0)
        
        if batch_idx % 10 == 0:
            logger.info(f'Batch {batch_idx}, Loss: {total_loss_batch.item():.4f}')
    
    avg_loss = total_loss / len(dataloader)
    acc_cleanliness = correct_cleanliness / total_samples
    acc_integrity = correct_integrity / total_samples
    
    return avg_loss, acc_cleanliness, acc_integrity

def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0
    correct_cleanliness = 0
    correct_integrity = 0
    total_samples = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            cleanliness_labels = labels['cleanliness'].to(device)
            integrity_labels = labels['integrity'].to(device)
            
            outputs = model(images)
            
            # Calculate losses
            loss_cleanliness = criterion(outputs['cleanliness'], cleanliness_labels)
            loss_integrity = criterion(outputs['integrity'], integrity_labels)
            total_loss += (loss_cleanliness + loss_integrity).item()
            
            # Calculate accuracy
            _, pred_cleanliness = torch.max(outputs['cleanliness'], 1)
            _, pred_integrity = torch.max(outputs['integrity'], 1)
            
            correct_cleanliness += (pred_cleanliness == cleanliness_labels).sum().item()
            correct_integrity += (pred_integrity == integrity_labels).sum().item()
            total_samples += images.size(0)
    
    avg_loss = total_loss / len(dataloader)
    acc_cleanliness = correct_cleanliness / total_samples
    acc_integrity = correct_integrity / total_samples
    
    return avg_loss, acc_cleanliness, acc_integrity

def main():
    """Main training function."""
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    logger.info(f"Using device: {device}")
    
    # Data
    preprocessor = DataPreprocessor()
    image_paths, labels = preprocessor.load_local_data()
    
    if not image_paths:
        logger.error("No data found. Please prepare data first.")
        logger.error(f"Expected data directory: {preprocessor.DATA_DIR}")
        logger.error("Current directory structure:")
        import os
        for root, dirs, files in os.walk("data"):
            level = root.replace("data", "").count(os.sep)
            indent = " " * 2 * level
            logger.error(f"{indent}{os.path.basename(root)}/")
            subindent = " " * 2 * (level + 1)
            for file in files[:5]:  # Show first 5 files
                logger.error(f"{subindent}{file}")
            if len(files) > 5:
                logger.error(f"{subindent}... and {len(files) - 5} more files")
        raise ValueError("No data found. Please prepare data first.")
    
    print(f"Found {len(image_paths)} images")
    logger.info(f"Found {len(image_paths)} images")
    print(f"Sample image paths: {[str(p) for p in image_paths[:3]]}")
    logger.info(f"Sample image paths: {[str(p) for p in image_paths[:3]]}")
    print(f"Cleanliness label distribution: {dict(zip(*np.unique(labels['cleanliness'], return_counts=True)))}")
    logger.info(f"Cleanliness label distribution: {dict(zip(*np.unique(labels['cleanliness'], return_counts=True)))}")
    print(f"Integrity label distribution: {dict(zip(*np.unique(labels['integrity'], return_counts=True)))}")
    logger.info(f"Integrity label distribution: {dict(zip(*np.unique(labels['integrity'], return_counts=True)))}")
    
    # Create data splits
    splits, split_labels = preprocessor.create_data_splits(image_paths, labels)
    datasets = preprocessor.create_datasets(splits, split_labels, "baseline")
    
    # Create dataloaders with smaller batch size for small dataset
    batch_size = min(4, len(datasets["train"]))  # Use smaller batch size
    dataloaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size, shuffle=True),
        "val": DataLoader(datasets["val"], batch_size=batch_size, shuffle=False)
    }
    
    print(f"Train samples: {len(datasets['train'])}, Val samples: {len(datasets['val'])}")
    logger.info(f"Train samples: {len(datasets['train'])}, Val samples: {len(datasets['val'])}")
    
    # Model
    model = create_simple_model().to(device)
    print("Model created successfully")
    logger.info("Model created successfully")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    num_epochs = 5  # Reduced for quick testing
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        logger.info(f"\nEpoch {epoch+1}/{num_epochs}")
        
        # Train
        train_loss, train_acc_clean, train_acc_intact = train_epoch(
            model, dataloaders["train"], criterion, optimizer, device
        )
        
        # Validate
        val_loss, val_acc_clean, val_acc_intact = validate(
            model, dataloaders["val"], criterion, device
        )
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc (Clean): {train_acc_clean:.4f}, Train Acc (Intact): {train_acc_intact:.4f}")
        logger.info(f"Train Loss: {train_loss:.4f}, Train Acc (Clean): {train_acc_clean:.4f}, Train Acc (Intact): {train_acc_intact:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc (Clean): {val_acc_clean:.4f}, Val Acc (Intact): {val_acc_intact:.4f}")
        logger.info(f"Val Loss: {val_loss:.4f}, Val Acc (Clean): {val_acc_clean:.4f}, Val Acc (Intact): {val_acc_intact:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "artifacts/best.pt")
            print("Saved new best model!")
            logger.info("Saved new best model!")
    
    print("\nTraining completed!")
    logger.info("\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    logger.info(f"Best validation loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        raise