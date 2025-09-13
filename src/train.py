"""Training script for AiCAR project.

Handles model training with validation, early stopping, and checkpoint saving.
"""

import os
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
import wandb
from torch.utils.tensorboard import SummaryWriter

from config import (
    TRAIN_CONFIG, DEVICE_CONFIG, SEEDS, LOGGING_CONFIG,
    RUNS_DIR, ARTIFACTS_DIR, MODEL_PATHS
)
from data_prep import DataPreprocessor
from model import ModelFactory, ModelUtils

# Set up logging
logging.basicConfig(
    level=getattr(logging, LOGGING_CONFIG["log_level"]),
    format=LOGGING_CONFIG["log_format"]
)
logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        self.monitor_op = np.less if mode == "min" else np.greater
    
    def __call__(self, score: float) -> bool:
        """Check if training should stop early."""
        if self.best_score is None:
            self.best_score = score
        elif self.monitor_op(score, self.best_score - self.min_delta):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class MetricsTracker:
    """Track training and validation metrics."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.metrics = {
            "train": {"loss": [], "cleanliness_loss": [], "integrity_loss": [], 
                     "cleanliness_acc": [], "integrity_acc": []},
            "val": {"loss": [], "cleanliness_loss": [], "integrity_loss": [], 
                   "cleanliness_acc": [], "integrity_acc": []}
        }
    
    def update(self, phase: str, metrics: Dict[str, float]):
        """Update metrics for a phase."""
        for key, value in metrics.items():
            if key in self.metrics[phase]:
                self.metrics[phase][key].append(value)
    
    def get_latest(self, phase: str) -> Dict[str, float]:
        """Get latest metrics for a phase."""
        return {key: values[-1] if values else 0.0 
                for key, values in self.metrics[phase].items()}
    
    def get_best(self, phase: str, metric: str, mode: str = "min") -> float:
        """Get best metric value."""
        values = self.metrics[phase].get(metric, [])
        if not values:
            return float('inf') if mode == "min" else float('-inf')
        return min(values) if mode == "min" else max(values)


class Trainer:
    """Main trainer class."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        scheduler,
        device: torch.device,
        config: Dict,
        experiment_name: str = "experiment"
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.experiment_name = experiment_name
        
        # Initialize tracking
        self.metrics_tracker = MetricsTracker()
        self.early_stopping = EarlyStopping(
            patience=config["early_stopping_patience"],
            mode="min"
        )
        
        # Mixed precision training
        self.scaler = GradScaler() if config["mixed_precision"] else None
        
        # Logging
        self.run_dir = RUNS_DIR / experiment_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.run_dir / "tensorboard"))
        
        # WandB (optional)
        self.use_wandb = False
        try:
            if LOGGING_CONFIG.get("wandb_project"):
                wandb.init(
                    project=LOGGING_CONFIG["wandb_project"],
                    name=experiment_name,
                    config=config
                )
                self.use_wandb = True
        except Exception as e:
            logger.warning(f"Failed to initialize WandB: {e}")
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_epoch = 0
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        running_loss = 0.0
        running_task_losses = {"cleanliness": 0.0, "integrity": 0.0}
        running_corrects = {"cleanliness": 0, "integrity": 0}
        total_samples = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1} [Train]")
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs = inputs.to(self.device)
            targets = {task: targets[task].to(self.device) for task in targets}
            
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.scaler:
                with autocast():
                    outputs = self.model(inputs)
                    loss, task_losses = self.criterion(outputs, targets)
                
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config["gradient_clip_norm"] > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config["gradient_clip_norm"]
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(inputs)
                loss, task_losses = self.criterion(outputs, targets)
                
                loss.backward()
                
                # Gradient clipping
                if self.config["gradient_clip_norm"] > 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config["gradient_clip_norm"]
                    )
                
                self.optimizer.step()
            
            # Update scheduler if it's step-based
            if isinstance(self.scheduler, OneCycleLR):
                self.scheduler.step()
            
            # Statistics
            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size
            
            for task in ["cleanliness", "integrity"]:
                running_task_losses[task] += task_losses[task].item() * batch_size
                
                # Calculate accuracy
                _, preds = torch.max(outputs[task], 1)
                running_corrects[task] += torch.sum(preds == targets[task]).item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Clean_Acc': f'{running_corrects["cleanliness"] / total_samples:.3f}',
                'Intact_Acc': f'{running_corrects["integrity"] / total_samples:.3f}'
            })
        
        # Calculate epoch metrics
        epoch_loss = running_loss / total_samples
        epoch_metrics = {
            "loss": epoch_loss,
            "cleanliness_loss": running_task_losses["cleanliness"] / total_samples,
            "integrity_loss": running_task_losses["integrity"] / total_samples,
            "cleanliness_acc": running_corrects["cleanliness"] / total_samples,
            "integrity_acc": running_corrects["integrity"] / total_samples
        }
        
        return epoch_metrics
    
    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()
        
        running_loss = 0.0
        running_task_losses = {"cleanliness": 0.0, "integrity": 0.0}
        running_corrects = {"cleanliness": 0, "integrity": 0}
        total_samples = 0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch+1} [Val]")
        
        with torch.no_grad():
            for inputs, targets in pbar:
                inputs = inputs.to(self.device)
                targets = {task: targets[task].to(self.device) for task in targets}
                
                # Forward pass
                if self.scaler:
                    with autocast():
                        outputs = self.model(inputs)
                        loss, task_losses = self.criterion(outputs, targets)
                else:
                    outputs = self.model(inputs)
                    loss, task_losses = self.criterion(outputs, targets)
                
                # Statistics
                batch_size = inputs.size(0)
                running_loss += loss.item() * batch_size
                total_samples += batch_size
                
                for task in ["cleanliness", "integrity"]:
                    running_task_losses[task] += task_losses[task].item() * batch_size
                    
                    # Calculate accuracy
                    _, preds = torch.max(outputs[task], 1)
                    running_corrects[task] += torch.sum(preds == targets[task]).item()
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Clean_Acc': f'{running_corrects["cleanliness"] / total_samples:.3f}',
                    'Intact_Acc': f'{running_corrects["integrity"] / total_samples:.3f}'
                })
        
        # Calculate epoch metrics
        epoch_loss = running_loss / total_samples
        epoch_metrics = {
            "loss": epoch_loss,
            "cleanliness_loss": running_task_losses["cleanliness"] / total_samples,
            "integrity_loss": running_task_losses["integrity"] / total_samples,
            "cleanliness_acc": running_corrects["cleanliness"] / total_samples,
            "integrity_acc": running_corrects["integrity"] / total_samples
        }
        
        return epoch_metrics
    
    def log_metrics(self, epoch: int, train_metrics: Dict, val_metrics: Dict):
        """Log metrics to various platforms."""
        # TensorBoard
        for metric_name, value in train_metrics.items():
            self.writer.add_scalar(f"Train/{metric_name}", value, epoch)
        
        for metric_name, value in val_metrics.items():
            self.writer.add_scalar(f"Val/{metric_name}", value, epoch)
        
        # Learning rate
        current_lr = self.optimizer.param_groups[0]['lr']
        self.writer.add_scalar("Learning_Rate", current_lr, epoch)
        
        # WandB
        if self.use_wandb:
            log_dict = {
                "epoch": epoch,
                "learning_rate": current_lr
            }
            
            for metric_name, value in train_metrics.items():
                log_dict[f"train_{metric_name}"] = value
            
            for metric_name, value in val_metrics.items():
                log_dict[f"val_{metric_name}"] = value
            
            wandb.log(log_dict)
        
        # Console logging
        logger.info(
            f"Epoch {epoch+1:3d} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['cleanliness_acc']:.3f}/{train_metrics['integrity_acc']:.3f} | "
            f"Val Acc: {val_metrics['cleanliness_acc']:.3f}/{val_metrics['integrity_acc']:.3f} | "
            f"LR: {current_lr:.6f}"
        )
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint_path = self.run_dir / f"checkpoint_epoch_{epoch+1}.pt"
        
        ModelUtils.save_model(
            model=self.model,
            save_path=str(checkpoint_path),
            epoch=epoch,
            optimizer_state=self.optimizer.state_dict(),
            scheduler_state=self.scheduler.state_dict() if self.scheduler else None,
            metrics={
                "train": self.metrics_tracker.get_latest("train"),
                "val": self.metrics_tracker.get_latest("val")
            }
        )
        
        if is_best:
            best_path = self.run_dir / "best_model.pt"
            # Copy checkpoint to best model
            import shutil
            shutil.copy2(checkpoint_path, best_path)
            
            # Also save to artifacts directory
            artifacts_path = ARTIFACTS_DIR / f"{self.experiment_name}_best.pt"
            shutil.copy2(checkpoint_path, artifacts_path)
            
            logger.info(f"New best model saved (epoch {epoch+1})")
    
    def train(self, num_epochs: int):
        """Main training loop."""
        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Device: {self.device}")
        logger.info(f"Model: {self.model.__class__.__name__}")
        
        for epoch in range(num_epochs):
            # Training phase
            train_metrics = self.train_epoch(epoch)
            self.metrics_tracker.update("train", train_metrics)
            
            # Validation phase
            val_metrics = self.validate_epoch(epoch)
            self.metrics_tracker.update("val", val_metrics)
            
            # Update scheduler (if epoch-based)
            if isinstance(self.scheduler, CosineAnnealingLR):
                self.scheduler.step()
            
            # Log metrics
            self.log_metrics(epoch, train_metrics, val_metrics)
            
            # Check for best model
            is_best = val_metrics["loss"] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics["loss"]
                self.best_epoch = epoch
            
            # Save checkpoint
            if (epoch + 1) % 5 == 0 or is_best:  # Save every 5 epochs or if best
                self.save_checkpoint(epoch, is_best)
            
            # Early stopping
            if self.early_stopping(val_metrics["loss"]):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        # Save final metrics
        metrics_path = self.run_dir / "training_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics_tracker.metrics, f, indent=2)
        
        logger.info(f"Training completed. Best epoch: {self.best_epoch+1}")
        logger.info(f"Best validation loss: {self.best_val_loss:.4f}")
        
        # Close logging
        self.writer.close()
        if self.use_wandb:
            wandb.finish()


def setup_training(
    model_type: str = "baseline",
    experiment_name: Optional[str] = None
) -> Tuple[nn.Module, dict, dict, dict]:
    """Setup training components."""
    # Set random seeds
    torch.manual_seed(SEEDS["torch"])
    np.random.seed(SEEDS["numpy"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEEDS["cuda"])
        torch.backends.cudnn.deterministic = DEVICE_CONFIG["cuda_deterministic"]
        torch.backends.cudnn.benchmark = DEVICE_CONFIG["cuda_benchmark"]
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() and DEVICE_CONFIG["use_cuda"] else "cpu")
    logger.info(f"Using device: {device}")
    
    # Data
    preprocessor = DataPreprocessor()
    image_paths, labels = preprocessor.load_local_data()
    
    if not image_paths:
        raise ValueError("No data found. Please prepare data first.")
    
    splits, split_labels = preprocessor.create_data_splits(image_paths, labels)
    datasets = preprocessor.create_datasets(splits, split_labels, model_type)
    dataloaders = preprocessor.create_dataloaders(datasets, TRAIN_CONFIG["batch_size"])
    
    # Model
    model = ModelFactory.create_model(model_type).to(device)
    logger.info(ModelUtils.get_model_summary(model))
    
    # Loss function
    # Calculate class weights if needed
    class_weights = None
    if any(w != 1.0 for weights in TRAIN_CONFIG["class_weights"].values() for w in weights):
        class_weights = {
            task: torch.tensor(weights, dtype=torch.float32).to(device)
            for task, weights in TRAIN_CONFIG["class_weights"].items()
        }
    
    criterion = ModelFactory.create_loss(
        task_weights=TRAIN_CONFIG["loss_weights"],
        class_weights=class_weights
    )
    
    # Optimizer
    if TRAIN_CONFIG["optimizer"].lower() == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=TRAIN_CONFIG["learning_rate"],
            weight_decay=TRAIN_CONFIG["weight_decay"]
        )
    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=TRAIN_CONFIG["learning_rate"],
            weight_decay=TRAIN_CONFIG["weight_decay"]
        )
    
    # Scheduler
    steps_per_epoch = max(1, len(dataloaders["train"]))  # Ensure at least 1 step
    if TRAIN_CONFIG["scheduler"].lower() == "onecycle":
        scheduler = OneCycleLR(
            optimizer,
            max_lr=TRAIN_CONFIG["learning_rate"],
            epochs=TRAIN_CONFIG["num_epochs"],
            steps_per_epoch=steps_per_epoch
        )
    elif TRAIN_CONFIG["scheduler"].lower() == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=TRAIN_CONFIG["num_epochs"]
        )
    else:
        scheduler = None
    
    return model, dataloaders, criterion, optimizer, scheduler, device


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train AiCAR model")
    parser.add_argument("--model", type=str, default="baseline", 
                       choices=["baseline", "improved"], help="Model type")
    parser.add_argument("--experiment", type=str, default=None, 
                       help="Experiment name")
    parser.add_argument("--epochs", type=int, default=None, 
                       help="Number of epochs")
    
    args = parser.parse_args()
    
    # Setup experiment name
    experiment_name = args.experiment or f"{args.model}_experiment"
    
    # Setup training
    model, dataloaders, criterion, optimizer, scheduler, device = setup_training(
        model_type=args.model,
        experiment_name=experiment_name
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=TRAIN_CONFIG,
        experiment_name=experiment_name
    )
    
    # Train
    num_epochs = args.epochs or TRAIN_CONFIG["num_epochs"]
    trainer.train(num_epochs)
    
    # Copy best model to standard location
    best_model_path = trainer.run_dir / "best_model.pt"
    if best_model_path.exists():
        import shutil
        if args.model == "baseline":
            shutil.copy2(best_model_path, MODEL_PATHS["baseline"])
        elif args.model == "improved":
            shutil.copy2(best_model_path, MODEL_PATHS["improved"])
        
        # Always copy to best.pt
        shutil.copy2(best_model_path, MODEL_PATHS["best"])
        
        logger.info(f"Best model copied to {MODEL_PATHS['best']}")


if __name__ == "__main__":
    main()