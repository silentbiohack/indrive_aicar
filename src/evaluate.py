"""Evaluation module for AiCAR project.

Provides comprehensive model evaluation with metrics, visualizations, and error analysis.
"""

import os
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve
)
from sklearn.preprocessing import label_binarize
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from tqdm import tqdm
import cv2
from PIL import Image

# Grad-CAM imports
try:
    from pytorch_grad_cam import GradCAM, ScoreCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False
    logging.warning("pytorch-grad-cam not available. Grad-CAM visualizations will be skipped.")

from config import (
    EVAL_CONFIG, DEVICE_CONFIG, CLASS_LABELS, REPORTS_DIR, ARTIFACTS_DIR
)
from data_prep import DataPreprocessor
from model import ModelFactory, ModelUtils

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class ModelEvaluator:
    """Comprehensive model evaluation class."""
    
    def __init__(self, model: nn.Module, device: torch.device, class_labels: Dict[str, List[str]]):
        self.model = model
        self.device = device
        self.class_labels = class_labels
        self.model.eval()
        
        # Initialize Grad-CAM if available
        self.grad_cam = None
        if GRADCAM_AVAILABLE:
            self._setup_gradcam()
    
    def _setup_gradcam(self):
        """Setup Grad-CAM for model interpretability."""
        try:
            # Find the last convolutional layer
            target_layers = []
            for name, module in self.model.named_modules():
                if isinstance(module, (nn.Conv2d, nn.AdaptiveAvgPool2d)):
                    target_layers = [module]
            
            if target_layers:
                self.grad_cam = GradCAM(model=self.model, target_layers=target_layers)
                logger.info("Grad-CAM initialized successfully")
            else:
                logger.warning("No suitable layers found for Grad-CAM")
        except Exception as e:
            logger.warning(f"Failed to setup Grad-CAM: {e}")
    
    def predict_batch(self, dataloader) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Get predictions for entire dataset."""
        all_predictions = {task: [] for task in self.class_labels.keys()}
        all_targets = {task: [] for task in self.class_labels.keys()}
        all_probabilities = {task: [] for task in self.class_labels.keys()}
        
        with torch.no_grad():
            for inputs, targets in tqdm(dataloader, desc="Evaluating"):
                inputs = inputs.to(self.device)
                
                # Forward pass
                outputs = self.model(inputs)
                
                for task in self.class_labels.keys():
                    # Get probabilities
                    probs = F.softmax(outputs[task], dim=1)
                    all_probabilities[task].append(probs.cpu().numpy())
                    
                    # Get predictions
                    _, preds = torch.max(outputs[task], 1)
                    all_predictions[task].append(preds.cpu().numpy())
                    
                    # Get targets
                    all_targets[task].append(targets[task].cpu().numpy())
        
        # Concatenate all batches
        predictions = {task: np.concatenate(all_predictions[task]) for task in self.class_labels.keys()}
        targets = {task: np.concatenate(all_targets[task]) for task in self.class_labels.keys()}
        probabilities = {task: np.concatenate(all_probabilities[task]) for task in self.class_labels.keys()}
        
        return predictions, targets, probabilities
    
    def calculate_metrics(self, predictions: Dict, targets: Dict, probabilities: Dict) -> Dict:
        """Calculate comprehensive metrics for all tasks."""
        metrics = {}
        
        for task in self.class_labels.keys():
            task_metrics = {}
            
            y_true = targets[task]
            y_pred = predictions[task]
            y_prob = probabilities[task]
            
            # Basic metrics
            task_metrics['accuracy'] = accuracy_score(y_true, y_pred)
            task_metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            task_metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            task_metrics['f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            
            # Per-class metrics
            num_classes = len(self.class_labels[task])
            if num_classes == 2:
                # Binary classification
                task_metrics['roc_auc'] = roc_auc_score(y_true, y_prob[:, 1])
                task_metrics['pr_auc'] = average_precision_score(y_true, y_prob[:, 1])
            else:
                # Multi-class classification
                try:
                    y_true_bin = label_binarize(y_true, classes=range(num_classes))
                    task_metrics['roc_auc'] = roc_auc_score(y_true_bin, y_prob, average='weighted', multi_class='ovr')
                    task_metrics['pr_auc'] = average_precision_score(y_true_bin, y_prob, average='weighted')
                except ValueError:
                    task_metrics['roc_auc'] = 0.0
                    task_metrics['pr_auc'] = 0.0
            
            # Per-class detailed metrics
            class_report = classification_report(
                y_true, y_pred, 
                target_names=self.class_labels[task],
                output_dict=True,
                zero_division=0
            )
            task_metrics['per_class'] = class_report
            
            # Confusion matrix
            task_metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
            
            metrics[task] = task_metrics
        
        # Overall metrics (average across tasks)
        metrics['overall'] = {
            'accuracy': np.mean([metrics[task]['accuracy'] for task in self.class_labels.keys()]),
            'precision': np.mean([metrics[task]['precision'] for task in self.class_labels.keys()]),
            'recall': np.mean([metrics[task]['recall'] for task in self.class_labels.keys()]),
            'f1': np.mean([metrics[task]['f1'] for task in self.class_labels.keys()]),
            'roc_auc': np.mean([metrics[task]['roc_auc'] for task in self.class_labels.keys()]),
            'pr_auc': np.mean([metrics[task]['pr_auc'] for task in self.class_labels.keys()])
        }
        
        return metrics
    
    def plot_confusion_matrices(self, metrics: Dict, save_dir: Path):
        """Plot confusion matrices for all tasks."""
        fig, axes = plt.subplots(1, len(self.class_labels), figsize=(12, 5))
        if len(self.class_labels) == 1:
            axes = [axes]
        
        for idx, (task, labels) in enumerate(self.class_labels.items()):
            cm = metrics[task]['confusion_matrix']
            
            # Normalize confusion matrix
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            # Plot
            sns.heatmap(
                cm_normalized, 
                annot=True, 
                fmt='.2f', 
                cmap='Blues',
                xticklabels=labels,
                yticklabels=labels,
                ax=axes[idx]
            )
            axes[idx].set_title(f'{task.title()} Confusion Matrix')
            axes[idx].set_ylabel('True Label')
            axes[idx].set_xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig(save_dir / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Also save individual matrices
        for task in self.class_labels.keys():
            plt.figure(figsize=(8, 6))
            cm = metrics[task]['confusion_matrix']
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            sns.heatmap(
                cm_normalized,
                annot=True,
                fmt='.2f',
                cmap='Blues',
                xticklabels=self.class_labels[task],
                yticklabels=self.class_labels[task]
            )
            plt.title(f'{task.title()} Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            plt.savefig(save_dir / f'{task}_confusion_matrix.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def plot_roc_curves(self, targets: Dict, probabilities: Dict, save_dir: Path):
        """Plot ROC curves for all tasks."""
        fig, axes = plt.subplots(1, len(self.class_labels), figsize=(12, 5))
        if len(self.class_labels) == 1:
            axes = [axes]
        
        for idx, (task, labels) in enumerate(self.class_labels.items()):
            y_true = targets[task]
            y_prob = probabilities[task]
            
            if len(labels) == 2:
                # Binary classification
                fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
                auc = roc_auc_score(y_true, y_prob[:, 1])
                
                axes[idx].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
            else:
                # Multi-class classification
                y_true_bin = label_binarize(y_true, classes=range(len(labels)))
                
                for i, label in enumerate(labels):
                    try:
                        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
                        auc = roc_auc_score(y_true_bin[:, i], y_prob[:, i])
                        axes[idx].plot(fpr, tpr, label=f'{label} (AUC = {auc:.3f})')
                    except ValueError:
                        continue
            
            axes[idx].plot([0, 1], [0, 1], 'k--', alpha=0.5)
            axes[idx].set_xlabel('False Positive Rate')
            axes[idx].set_ylabel('True Positive Rate')
            axes[idx].set_title(f'{task.title()} ROC Curves')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_dir / 'roc_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_precision_recall_curves(self, targets: Dict, probabilities: Dict, save_dir: Path):
        """Plot Precision-Recall curves for all tasks."""
        fig, axes = plt.subplots(1, len(self.class_labels), figsize=(12, 5))
        if len(self.class_labels) == 1:
            axes = [axes]
        
        for idx, (task, labels) in enumerate(self.class_labels.items()):
            y_true = targets[task]
            y_prob = probabilities[task]
            
            if len(labels) == 2:
                # Binary classification
                precision, recall, _ = precision_recall_curve(y_true, y_prob[:, 1])
                ap = average_precision_score(y_true, y_prob[:, 1])
                
                axes[idx].plot(recall, precision, label=f'PR Curve (AP = {ap:.3f})')
            else:
                # Multi-class classification
                y_true_bin = label_binarize(y_true, classes=range(len(labels)))
                
                for i, label in enumerate(labels):
                    try:
                        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_prob[:, i])
                        ap = average_precision_score(y_true_bin[:, i], y_prob[:, i])
                        axes[idx].plot(recall, precision, label=f'{label} (AP = {ap:.3f})')
                    except ValueError:
                        continue
            
            axes[idx].set_xlabel('Recall')
            axes[idx].set_ylabel('Precision')
            axes[idx].set_title(f'{task.title()} Precision-Recall Curves')
            axes[idx].legend()
            axes[idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_dir / 'precision_recall_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_metrics_table(self, metrics: Dict, save_dir: Path):
        """Create and save comprehensive metrics table."""
        # Prepare data for table
        table_data = []
        
        for task in self.class_labels.keys():
            task_metrics = metrics[task]
            table_data.append({
                'Task': task.title(),
                'Accuracy': f"{task_metrics['accuracy']:.3f}",
                'Precision': f"{task_metrics['precision']:.3f}",
                'Recall': f"{task_metrics['recall']:.3f}",
                'F1-Score': f"{task_metrics['f1']:.3f}",
                'ROC-AUC': f"{task_metrics['roc_auc']:.3f}",
                'PR-AUC': f"{task_metrics['pr_auc']:.3f}"
            })
        
        # Add overall metrics
        overall = metrics['overall']
        table_data.append({
            'Task': 'Overall',
            'Accuracy': f"{overall['accuracy']:.3f}",
            'Precision': f"{overall['precision']:.3f}",
            'Recall': f"{overall['recall']:.3f}",
            'F1-Score': f"{overall['f1']:.3f}",
            'ROC-AUC': f"{overall['roc_auc']:.3f}",
            'PR-AUC': f"{overall['pr_auc']:.3f}"
        })
        
        # Create DataFrame and save
        df = pd.DataFrame(table_data)
        
        # Save as CSV
        df.to_csv(save_dir / 'metrics_summary.csv', index=False)
        
        # Create a nice visualization
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.axis('tight')
        ax.axis('off')
        
        table = ax.table(
            cellText=df.values,
            colLabels=df.columns,
            cellLoc='center',
            loc='center'
        )
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        
        # Style the table
        for i in range(len(df.columns)):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Highlight overall row
        for i in range(len(df.columns)):
            table[(len(df), i)].set_facecolor('#FFC107')
            table[(len(df), i)].set_text_props(weight='bold')
        
        plt.title('Model Performance Metrics', fontsize=16, fontweight='bold', pad=20)
        plt.savefig(save_dir / 'metrics_table.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return df
    
    def analyze_errors(self, predictions: Dict, targets: Dict, probabilities: Dict, 
                      dataloader, save_dir: Path, num_examples: int = 10):
        """Analyze model errors and save examples."""
        error_analysis = {}
        
        # Get image paths from dataloader
        image_paths = []
        if hasattr(dataloader.dataset, 'image_paths'):
            image_paths = dataloader.dataset.image_paths
        
        for task in self.class_labels.keys():
            y_true = targets[task]
            y_pred = predictions[task]
            y_prob = probabilities[task]
            
            # Find misclassified examples
            errors = y_true != y_pred
            error_indices = np.where(errors)[0]
            
            if len(error_indices) == 0:
                continue
            
            # Get confidence scores for errors
            error_confidences = np.max(y_prob[error_indices], axis=1)
            
            # Sort by confidence (most confident errors first)
            sorted_indices = error_indices[np.argsort(-error_confidences)]
            
            task_errors = []
            for idx in sorted_indices[:num_examples]:
                error_info = {
                    'index': int(idx),
                    'true_label': self.class_labels[task][y_true[idx]],
                    'predicted_label': self.class_labels[task][y_pred[idx]],
                    'confidence': float(error_confidences[np.where(error_indices == idx)[0][0]]),
                    'probabilities': {label: float(prob) for label, prob in 
                                   zip(self.class_labels[task], y_prob[idx])}
                }
                
                if image_paths and idx < len(image_paths):
                    error_info['image_path'] = str(image_paths[idx])
                
                task_errors.append(error_info)
            
            error_analysis[task] = {
                'total_errors': int(np.sum(errors)),
                'error_rate': float(np.mean(errors)),
                'examples': task_errors
            }
        
        # Save error analysis
        with open(save_dir / 'error_analysis.json', 'w') as f:
            json.dump(error_analysis, f, indent=2)
        
        return error_analysis
    
    def generate_gradcam_visualizations(self, dataloader, save_dir: Path, 
                                      num_examples: int = 5):
        """Generate Grad-CAM visualizations for sample images."""
        if not GRADCAM_AVAILABLE or self.grad_cam is None:
            logger.warning("Grad-CAM not available, skipping visualizations")
            return
        
        gradcam_dir = save_dir / 'gradcam'
        gradcam_dir.mkdir(exist_ok=True)
        
        # Get a few sample images
        sample_count = 0
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            if sample_count >= num_examples:
                break
            
            inputs = inputs.to(self.device)
            
            for img_idx in range(min(inputs.size(0), num_examples - sample_count)):
                img_tensor = inputs[img_idx:img_idx+1]
                
                # Generate Grad-CAM for each task
                for task in self.class_labels.keys():
                    try:
                        # Get model prediction
                        with torch.no_grad():
                            outputs = self.model(img_tensor)
                            _, pred_class = torch.max(outputs[task], 1)
                        
                        # Generate Grad-CAM
                        target = [ClassifierOutputTarget(pred_class.item())]
                        grayscale_cam = self.grad_cam(input_tensor=img_tensor, targets=target)
                        grayscale_cam = grayscale_cam[0, :]
                        
                        # Convert input tensor to numpy
                        img_np = img_tensor[0].cpu().numpy().transpose(1, 2, 0)
                        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
                        
                        # Create visualization
                        visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
                        
                        # Save visualization
                        filename = f'sample_{sample_count}_{task}_gradcam.png'
                        Image.fromarray(visualization).save(gradcam_dir / filename)
                        
                    except Exception as e:
                        logger.warning(f"Failed to generate Grad-CAM for sample {sample_count}, task {task}: {e}")
                
                sample_count += 1
                if sample_count >= num_examples:
                    break
        
        logger.info(f"Generated Grad-CAM visualizations for {sample_count} samples")
    
    def create_interactive_dashboard(self, metrics: Dict, save_dir: Path):
        """Create interactive Plotly dashboard."""
        # Prepare data for interactive plots
        tasks = list(self.class_labels.keys())
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'PR-AUC']
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Performance Metrics', 'Task Comparison', 
                          'Per-Class Performance', 'Model Summary'),
            specs=[[{"type": "bar"}, {"type": "radar"}],
                   [{"type": "bar"}, {"type": "table"}]]
        )
        
        # 1. Performance metrics bar chart
        for task in tasks:
            task_metrics = metrics[task]
            values = [task_metrics[metric.lower().replace('-', '_')] for metric in metric_names]
            
            fig.add_trace(
                go.Bar(name=task.title(), x=metric_names, y=values),
                row=1, col=1
            )
        
        # 2. Radar chart for task comparison
        for task in tasks:
            task_metrics = metrics[task]
            values = [task_metrics[metric.lower().replace('-', '_')] for metric in metric_names]
            
            fig.add_trace(
                go.Scatterpolar(
                    r=values,
                    theta=metric_names,
                    fill='toself',
                    name=task.title()
                ),
                row=1, col=2
            )
        
        # 3. Per-class performance (using F1 scores)
        all_classes = []
        all_f1_scores = []
        all_tasks = []
        
        for task in tasks:
            per_class = metrics[task]['per_class']
            for class_name in self.class_labels[task]:
                if class_name in per_class:
                    all_classes.append(f"{task}_{class_name}")
                    all_f1_scores.append(per_class[class_name]['f1-score'])
                    all_tasks.append(task)
        
        fig.add_trace(
            go.Bar(x=all_classes, y=all_f1_scores, name='F1-Score'),
            row=2, col=1
        )
        
        # 4. Summary table
        table_data = []
        for task in tasks:
            task_metrics = metrics[task]
            table_data.append([
                task.title(),
                f"{task_metrics['accuracy']:.3f}",
                f"{task_metrics['f1']:.3f}",
                f"{task_metrics['roc_auc']:.3f}"
            ])
        
        fig.add_trace(
            go.Table(
                header=dict(values=['Task', 'Accuracy', 'F1-Score', 'ROC-AUC']),
                cells=dict(values=list(zip(*table_data)))
            ),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            title_text="AiCAR Model Evaluation Dashboard",
            showlegend=True,
            height=800
        )
        
        # Save interactive dashboard
        fig.write_html(save_dir / 'evaluation_dashboard.html')
        logger.info("Interactive dashboard saved as evaluation_dashboard.html")


def evaluate_model(
    model_path: str,
    model_type: str = "baseline",
    data_split: str = "test",
    save_dir: Optional[str] = None
) -> Dict:
    """Main evaluation function."""
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() and DEVICE_CONFIG["use_cuda"] else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create save directory
    if save_dir is None:
        save_dir = REPORTS_DIR / f"evaluation_{model_type}"
    else:
        save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    model = ModelFactory.create_model(model_type)
    checkpoint = torch.load(model_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    logger.info(f"Model loaded from {model_path}")
    
    # Load data
    preprocessor = DataPreprocessor()
    image_paths, labels = preprocessor.load_local_data()
    
    if not image_paths:
        raise ValueError("No data found. Please prepare data first.")
    
    splits, split_labels = preprocessor.create_data_splits(image_paths, labels)
    datasets = preprocessor.create_datasets(splits, split_labels, model_type)
    dataloaders = preprocessor.create_dataloaders(datasets, batch_size=32)
    
    # Get the specified data split
    if data_split not in dataloaders:
        raise ValueError(f"Data split '{data_split}' not found. Available: {list(dataloaders.keys())}")
    
    dataloader = dataloaders[data_split]
    logger.info(f"Evaluating on {data_split} set with {len(dataloader.dataset)} samples")
    
    # Initialize evaluator
    evaluator = ModelEvaluator(model, device, CLASS_LABELS)
    
    # Get predictions
    logger.info("Getting model predictions...")
    predictions, targets, probabilities = evaluator.predict_batch(dataloader)
    
    # Calculate metrics
    logger.info("Calculating metrics...")
    metrics = evaluator.calculate_metrics(predictions, targets, probabilities)
    
    # Save metrics
    with open(save_dir / 'metrics.json', 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        metrics_json = {}
        for task, task_metrics in metrics.items():
            metrics_json[task] = {}
            for key, value in task_metrics.items():
                if isinstance(value, np.ndarray):
                    metrics_json[task][key] = value.tolist()
                elif isinstance(value, dict):
                    metrics_json[task][key] = value
                else:
                    metrics_json[task][key] = float(value) if isinstance(value, (np.float32, np.float64)) else value
        
        json.dump(metrics_json, f, indent=2)
    
    # Generate visualizations
    logger.info("Generating visualizations...")
    evaluator.plot_confusion_matrices(metrics, save_dir)
    evaluator.plot_roc_curves(targets, probabilities, save_dir)
    evaluator.plot_precision_recall_curves(targets, probabilities, save_dir)
    
    # Create metrics table
    metrics_df = evaluator.create_metrics_table(metrics, save_dir)
    
    # Error analysis
    logger.info("Analyzing errors...")
    error_analysis = evaluator.analyze_errors(
        predictions, targets, probabilities, dataloader, save_dir
    )
    
    # Generate Grad-CAM visualizations
    logger.info("Generating Grad-CAM visualizations...")
    evaluator.generate_gradcam_visualizations(dataloader, save_dir)
    
    # Create interactive dashboard
    logger.info("Creating interactive dashboard...")
    evaluator.create_interactive_dashboard(metrics, save_dir)
    
    # Print summary
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    print(metrics_df.to_string(index=False))
    print("\n" + "="*50)
    
    logger.info(f"Evaluation complete. Results saved to {save_dir}")
    
    return metrics


def main():
    """Main evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate AiCAR model")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--model_type", type=str, default="baseline",
                       choices=["baseline", "improved"], help="Model type")
    parser.add_argument("--data_split", type=str, default="test",
                       choices=["train", "val", "test"], help="Data split to evaluate")
    parser.add_argument("--save_dir", type=str, default=None,
                       help="Directory to save results")
    
    args = parser.parse_args()
    
    # Run evaluation
    evaluate_model(
        model_path=args.model_path,
        model_type=args.model_type,
        data_split=args.data_split,
        save_dir=args.save_dir
    )


if __name__ == "__main__":
    main()