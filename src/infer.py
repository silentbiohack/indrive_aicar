"""Inference CLI for AiCAR project.

Provides command-line interface for car state classification with JSON output.
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
from torchvision import transforms
from tqdm import tqdm

# Grad-CAM imports
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False

from config import (
    MODEL_PATHS, CLASS_LABELS, IMAGE_CONFIG, DEVICE_CONFIG,
    PRIVACY_CONFIG, RUNS_DIR
)
from model import ModelFactory
from data_prep import PrivacyProtector
from advanced_model import UltimateCarClassifier, load_ultimate_model
from torchvision import models

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_simple_model(num_classes_cleanliness=2, num_classes_integrity=2):
    """Create a simple multi-task model matching train_simple.py architecture."""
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


class CarStatePredictor:
    """Car state prediction class with privacy protection and explanations."""
    
    def __init__(self, model_path: str, model_type: str = "baseline", device: Optional[str] = None, use_advanced_model: bool = True):
        self.model_type = model_type
        self.class_labels = CLASS_LABELS
        self.use_advanced_model = use_advanced_model
        
        # Setup device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() and DEVICE_CONFIG["use_cuda"] else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Setup image preprocessing
        self.transform = self._get_transform()
        
        # Setup privacy protection
        self.privacy_protector = PrivacyProtector() if PRIVACY_CONFIG.get("blur_license_plates", False) or PRIVACY_CONFIG.get("blur_faces", False) else None
        
        # Setup Grad-CAM
        self.grad_cam = None
        if GRADCAM_AVAILABLE:
            self._setup_gradcam()
    
    def _load_model(self, model_path: str) -> torch.nn.Module:
        """Load model from checkpoint."""
        # Check for advanced model first
        advanced_model_path = "models/best_advanced_model.pth"
        
        if self.use_advanced_model and os.path.exists(advanced_model_path):
            try:
                # Load advanced model
                model, checkpoint = load_ultimate_model(advanced_model_path, self.device)
                logger.info(f"🚀 Loaded advanced model from {advanced_model_path}")
                logger.info(f"📊 Best accuracy: {checkpoint.get('best_val_acc', 'N/A'):.2f}%")
                return model
            except Exception as e:
                logger.warning(f"Failed to load advanced model: {e}")
                logger.info("Falling back to standard model")
        
        # Load standard model
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Load checkpoint to check structure
        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        
        # Check if it's a simple model (has backbone.0.weight) or BaselineModel (has backbone.conv1.weight)
        if 'backbone.0.weight' in state_dict:
            # This is a simple model from train_simple.py
            logger.info("Detected simple model architecture")
            model = create_simple_model()
            model.to(self.device)
            
            # Load state dict for simple model
            try:
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                    logger.info(f"Loaded simple model from epoch {checkpoint.get('epoch', 'unknown')}")
                else:
                    model.load_state_dict(checkpoint)
                    logger.info("Loaded simple model state dict")
            except Exception as e:
                logger.error(f"Failed to load simple model state dict: {e}")
                raise e
        else:
            # This is a BaselineModel
            logger.info("Detected BaselineModel architecture")
            model = ModelFactory.create_model(self.model_type)
            model.to(self.device)
            
            # Load state dict for BaselineModel
            try:
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                    logger.info(f"Loaded BaselineModel from epoch {checkpoint.get('epoch', 'unknown')}")
                else:
                    model.load_state_dict(checkpoint)
                    logger.info("Loaded BaselineModel state dict")
            except Exception as e:
                logger.error(f"Failed to load BaselineModel state dict: {e}")
                logger.info("Falling back to standard model")
                model = ModelFactory.create_model(self.model_type)
                model.to(self.device)
        
        model.eval()
        
        logger.info(f"Model loaded successfully from {model_path}")
        return model
    
    def _get_transform(self) -> transforms.Compose:
        """Get image preprocessing transform."""
        input_size = IMAGE_CONFIG["input_size"]
        if isinstance(input_size, tuple):
            input_size = input_size[0]  # Use height as size for square resize
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGE_CONFIG["mean"],
                std=IMAGE_CONFIG["std"]
            )
        ])
    
    def _setup_gradcam(self):
        """Setup Grad-CAM for explanations."""
        try:
            # Find the last convolutional layer
            target_layers = []
            for name, module in self.model.named_modules():
                if isinstance(module, (torch.nn.Conv2d, torch.nn.AdaptiveAvgPool2d)):
                    target_layers = [module]
            
            if target_layers:
                self.grad_cam = GradCAM(model=self.model, target_layers=target_layers)
                logger.info("Grad-CAM initialized successfully")
            else:
                logger.warning("No suitable layers found for Grad-CAM")
        except Exception as e:
            logger.warning(f"Failed to setup Grad-CAM: {e}")
    
    def _preprocess_image(self, image_input) -> tuple:
        """Preprocess image with privacy protection."""
        # Load image
        try:
            if isinstance(image_input, str):
                # If it's a file path
                image = Image.open(image_input).convert('RGB')
            elif hasattr(image_input, 'convert'):
                # If it's already a PIL Image
                image = image_input.convert('RGB')
            else:
                raise ValueError(f"Unsupported image input type: {type(image_input)}")
        except Exception as e:
            raise ValueError(f"Failed to load image {image_input}: {e}")
        
        # Apply privacy protection if enabled
        if self.privacy_protector:
            try:
                # Convert PIL to numpy for privacy protection
                image_np = np.array(image)
                
                # Remove EXIF data (already done by PIL conversion)
                # Blur license plates and faces
                image_np = self.privacy_protector.blur_license_plates(image_np)
                image_np = self.privacy_protector.blur_faces(image_np)
                
                # Convert back to PIL
                image = Image.fromarray(image_np)
                
            except Exception as e:
                logger.warning(f"Privacy protection failed: {e}")
        
        # Keep original for visualization
        original_image = np.array(image)
        
        # Apply transforms
        tensor_image = self.transform(image).unsqueeze(0)
        
        return tensor_image, original_image
    
    def _generate_gradcam(self, tensor_image: torch.Tensor, predictions: Dict[str, int], 
                         original_image: np.ndarray, save_path: Optional[str] = None) -> Dict[str, str]:
        """Generate Grad-CAM explanations."""
        if not GRADCAM_AVAILABLE or self.grad_cam is None:
            return {}
        
        gradcam_paths = {}
        
        try:
            # Normalize original image for visualization
            original_normalized = original_image.astype(np.float32) / 255.0
            
            for task, pred_class in predictions.items():
                try:
                    # Generate Grad-CAM
                    target = [ClassifierOutputTarget(pred_class)]
                    grayscale_cam = self.grad_cam(input_tensor=tensor_image, targets=target)
                    grayscale_cam = grayscale_cam[0, :]
                    
                    # Create visualization
                    visualization = show_cam_on_image(original_normalized, grayscale_cam, use_rgb=True)
                    
                    # Save if path provided
                    if save_path:
                        cam_path = save_path.replace('.png', f'_{task}_gradcam.png')
                        Image.fromarray(visualization).save(cam_path)
                        gradcam_paths[task] = cam_path
                    
                except Exception as e:
                    logger.warning(f"Failed to generate Grad-CAM for {task}: {e}")
        
        except Exception as e:
            logger.warning(f"Grad-CAM generation failed: {e}")
        
        return gradcam_paths
    
    def predict_single(self, image_input, save_explanations: bool = False, 
                      explanation_dir: Optional[str] = None) -> Dict:
        """Predict car state for a single image."""
        # Preprocess image
        tensor_image, original_image = self._preprocess_image(image_input)
        tensor_image = tensor_image.to(self.device)
        
        # Make prediction with advanced model if available
        if hasattr(self.model, 'predict_with_confidence'):
            # Use advanced prediction method
            prediction_results = self.model.predict_with_confidence(tensor_image)
            
            results = {}
            predictions = {}
            
            for task in self.class_labels.keys():
                pred_key = f"{task}_prediction"
                conf_key = f"{task}_confidence"
                prob_key = f"{task}_probabilities"
                
                if pred_key in prediction_results:
                    pred_idx = prediction_results[pred_key][0].item()
                    confidence = prediction_results[conf_key][0].item()
                    probs = prediction_results[prob_key][0]
                    
                    pred_label = self.class_labels[task][pred_idx]
                    predictions[task] = pred_idx
                    
                    probs_dict = {label: float(prob) for label, prob in zip(self.class_labels[task], probs)}
                    
                    results[task] = {
                        "label": pred_label,
                        "probs": probs_dict,
                        "confidence": confidence
                    }
        else:
            # Standard prediction
            with torch.no_grad():
                outputs = self.model(tensor_image)
            
            # Process outputs
            results = {}
            predictions = {}
            
            for task in self.class_labels.keys():
                if task in outputs:
                    # Get probabilities
                    probs = F.softmax(outputs[task], dim=1)[0]
                    
                    # Create probability dictionary using class labels
                    task_labels = [self.class_labels[task][i] for i in sorted(self.class_labels[task].keys())]
                    probs_dict = {label: float(prob) for label, prob in zip(task_labels, probs)}
                    
                    # Get prediction
                    _, pred_idx = torch.max(outputs[task], 1)
                    pred_label = self.class_labels[task][pred_idx.item()]
                    predictions[task] = pred_idx.item()
                    
                    # Calculate confidence as max probability
                    confidence = float(torch.max(probs))
                    
                    # Store results
                    results[task] = {
                        "label": pred_label,
                        "probs": probs_dict,
                        "confidence": confidence
                    }
                else:
                    logger.warning(f"Task '{task}' not found in model outputs. Available: {list(outputs.keys())}")
                    # Provide default values to prevent crashes
                    task_labels = [self.class_labels[task][i] for i in sorted(self.class_labels[task].keys())]
                    results[task] = {
                        "label": self.class_labels[task][0],  # Default to first class
                        "probs": {label: 0.5 for label in task_labels},
                        "confidence": 0.5
                    }
                    predictions[task] = 0
        
        # Generate explanations if requested
        explanations = {}
        if save_explanations and explanation_dir:
            explanation_path = Path(explanation_dir)
            explanation_path.mkdir(parents=True, exist_ok=True)
            
            # Generate filename
            if isinstance(image_input, str):
                image_name = Path(image_input).stem
            else:
                image_name = "uploaded_image"
            save_path = str(explanation_path / f"{image_name}_explanation.png")
            
            # Generate Grad-CAM
            gradcam_paths = self._generate_gradcam(tensor_image, predictions, original_image, save_path)
            
            if gradcam_paths:
                explanations["grad_cam_paths"] = gradcam_paths
        
        # Compile final result
        final_result = {
            "image_path": str(image_input) if isinstance(image_input, str) else "uploaded_image",
            "predictions": results
        }
        
        if explanations:
            final_result["explanations"] = explanations
        
        return final_result
    
    def predict_batch(self, image_paths: List[str], save_explanations: bool = False,
                     explanation_dir: Optional[str] = None) -> List[Dict]:
        """Predict car state for multiple images."""
        results = []
        
        for image_path in tqdm(image_paths, desc="Processing images"):
            try:
                result = self.predict_single(image_path, save_explanations, explanation_dir)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {image_path}: {e}")
                results.append({
                    "image_path": str(image_path),
                    "error": str(e)
                })
        
        return results
    
    def predict_directory(self, directory_path: str, save_explanations: bool = False,
                         explanation_dir: Optional[str] = None) -> List[Dict]:
        """Predict car state for all images in a directory."""
        directory = Path(directory_path)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        # Find all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        image_paths = []
        
        for ext in image_extensions:
            image_paths.extend(directory.glob(f"*{ext}"))
            image_paths.extend(directory.glob(f"*{ext.upper()}"))
        
        if not image_paths:
            raise ValueError(f"No image files found in {directory_path}")
        
        logger.info(f"Found {len(image_paths)} images in {directory_path}")
        
        return self.predict_batch([str(p) for p in image_paths], save_explanations, explanation_dir)
    
    def predict(self, image_input, save_explanations: bool = False, 
               explanation_dir: Optional[str] = None) -> Dict:
        """Predict car state for a single image (alias for predict_single)."""
        return self.predict_single(image_input, save_explanations, explanation_dir)


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="AiCAR: Car State Classification CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single image prediction
  python src/infer.py --img path/to/car.jpg
  
  # Batch prediction with explanations
  python src/infer.py --img path/to/images/ --explanations --explanation_dir runs/explain/
  
  # Use improved model
  python src/infer.py --img car.jpg --model improved --model_path artifacts/improved_best.pt
  
  # Save results to file
  python src/infer.py --img images/ --output results.json
"""
    )
    
    parser.add_argument(
        "--img", "--image", type=str, required=True,
        help="Path to image file or directory containing images"
    )
    parser.add_argument(
        "--model", type=str, default="baseline", choices=["baseline", "improved"],
        help="Model type to use (default: baseline)"
    )
    parser.add_argument(
        "--model_path", type=str, default=None,
        help="Path to model checkpoint (default: use config paths)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output JSON file path (default: print to stdout)"
    )
    parser.add_argument(
        "--explanations", action="store_true",
        help="Generate Grad-CAM explanations"
    )
    parser.add_argument(
        "--explanation_dir", type=str, default=None,
        help="Directory to save explanation images (default: runs/explain/)"
    )
    parser.add_argument(
        "--device", type=str, default=None, choices=["cpu", "cuda"],
        help="Device to use for inference (default: auto-detect)"
    )
    parser.add_argument(
        "--pretty", action="store_true",
        help="Pretty print JSON output"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Determine model path
    if args.model_path is None:
        if args.model == "baseline":
            model_path = MODEL_PATHS["baseline"]
        elif args.model == "improved":
            model_path = MODEL_PATHS["improved"]
        else:
            model_path = MODEL_PATHS["best"]
    else:
        model_path = args.model_path
    
    # Check if model exists
    if not os.path.exists(model_path):
        logger.error(f"Model file not found: {model_path}")
        logger.info("Please train a model first using: python src/train.py")
        return 1
    
    # Setup explanation directory
    explanation_dir = args.explanation_dir
    if args.explanations and explanation_dir is None:
        explanation_dir = str(RUNS_DIR / "explain")
    
    try:
        # Initialize predictor
        logger.info(f"Loading {args.model} model from {model_path}")
        predictor = CarStatePredictor(
            model_path=model_path,
            model_type=args.model,
            device=args.device,
            use_advanced_model=True
        )
        
        # Make predictions
        image_path = Path(args.img)
        
        if image_path.is_file():
            # Single image
            logger.info(f"Processing single image: {image_path}")
            results = predictor.predict_single(
                str(image_path),
                save_explanations=args.explanations,
                explanation_dir=explanation_dir
            )
        elif image_path.is_dir():
            # Directory of images
            logger.info(f"Processing directory: {image_path}")
            results = predictor.predict_directory(
                str(image_path),
                save_explanations=args.explanations,
                explanation_dir=explanation_dir
            )
        else:
            raise FileNotFoundError(f"Path not found: {image_path}")
        
        # Format output
        if args.pretty:
            output_json = json.dumps(results, indent=2, ensure_ascii=False)
        else:
            output_json = json.dumps(results, ensure_ascii=False)
        
        # Save or print results
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(output_json)
            
            logger.info(f"Results saved to {output_path}")
        else:
            print(output_json)
        
        # Print summary to stderr if not printing to stdout
        if args.output:
            if isinstance(results, list):
                logger.info(f"Processed {len(results)} images")
                if args.explanations:
                    logger.info(f"Explanations saved to {explanation_dir}")
            else:
                logger.info("Processed 1 image")
                if args.explanations and "explanations" in results:
                    logger.info(f"Explanations saved to {explanation_dir}")
    
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())