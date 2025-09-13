"""Model architectures for AiCAR project.

Implements baseline ResNet-18 and improved EfficientNet-B0/ConvNeXt models
for multi-task car condition classification.
"""

import logging
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm

from config import MODEL_CONFIG, IMAGE_CONFIG

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultiTaskHead(nn.Module):
    """Multi-task classification head for cleanliness and integrity tasks."""
    
    def __init__(
        self, 
        in_features: int, 
        num_classes: Dict[str, int], 
        dropout: float = 0.2
    ):
        super().__init__()
        self.num_classes = num_classes
        
        # Shared feature layer
        self.shared_fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, in_features // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2)
        )
        
        # Task-specific heads
        self.cleanliness_head = nn.Linear(in_features // 2, num_classes["cleanliness"])
        self.integrity_head = nn.Linear(in_features // 2, num_classes["integrity"])
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through multi-task head."""
        shared_features = self.shared_fc(x)
        
        outputs = {
            "cleanliness": self.cleanliness_head(shared_features),
            "integrity": self.integrity_head(shared_features)
        }
        
        return outputs


class BaselineModel(nn.Module):
    """Baseline ResNet-18 model for multi-task classification."""
    
    def __init__(
        self, 
        num_classes: Dict[str, int], 
        pretrained: bool = True,
        dropout: float = 0.2
    ):
        super().__init__()
        self.num_classes = num_classes
        
        # Load pretrained ResNet-18
        self.backbone = models.resnet18(pretrained=pretrained)
        
        # Get number of features from the last layer
        in_features = self.backbone.fc.in_features
        
        # Replace the classifier with our multi-task head
        self.backbone.fc = MultiTaskHead(in_features, num_classes, dropout)
        
        logger.info(f"Initialized BaselineModel with {sum(p.numel() for p in self.parameters())} parameters")
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through the model."""
        return self.backbone(x)
    
    def get_feature_extractor(self) -> nn.Module:
        """Get feature extractor (backbone without classifier)."""
        return nn.Sequential(*list(self.backbone.children())[:-1])


class ImprovedModel(nn.Module):
    """Improved model using EfficientNet-B0 or ConvNeXt-Tiny."""
    
    def __init__(
        self, 
        num_classes: Dict[str, int],
        model_name: str = "efficientnet_b0",
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = model_name
        
        # Load pretrained model from timm
        self.backbone = timm.create_model(
            model_name, 
            pretrained=pretrained,
            num_classes=0,  # Remove classifier
            global_pool="avg"  # Use global average pooling
        )
        
        # Get number of features
        in_features = self.backbone.num_features
        
        # Add our multi-task head
        self.classifier = MultiTaskHead(in_features, num_classes, dropout)
        
        logger.info(f"Initialized ImprovedModel ({model_name}) with {sum(p.numel() for p in self.parameters())} parameters")
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass through the model."""
        features = self.backbone(x)
        return self.classifier(features)
    
    def get_feature_extractor(self) -> nn.Module:
        """Get feature extractor (backbone without classifier)."""
        return self.backbone


class MultiTaskLoss(nn.Module):
    """Multi-task loss combining losses from both tasks."""
    
    def __init__(
        self, 
        task_weights: Dict[str, float],
        class_weights: Optional[Dict[str, torch.Tensor]] = None,
        loss_type: str = "cross_entropy"
    ):
        super().__init__()
        self.task_weights = task_weights
        self.class_weights = class_weights or {}
        self.loss_type = loss_type
        
        # Initialize loss functions
        self.loss_functions = {}
        for task in ["cleanliness", "integrity"]:
            if loss_type == "cross_entropy":
                weight = self.class_weights.get(task, None)
                self.loss_functions[task] = nn.CrossEntropyLoss(weight=weight)
            elif loss_type == "focal":
                self.loss_functions[task] = FocalLoss(
                    alpha=self.class_weights.get(task, None)
                )
            else:
                raise ValueError(f"Unsupported loss type: {loss_type}")
    
    def forward(
        self, 
        predictions: Dict[str, torch.Tensor], 
        targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute multi-task loss."""
        task_losses = {}
        total_loss = 0
        
        for task in ["cleanliness", "integrity"]:
            task_loss = self.loss_functions[task](predictions[task], targets[task])
            task_losses[task] = task_loss
            total_loss += self.task_weights[task] * task_loss
        
        return total_loss, task_losses


class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance."""
    
    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss."""
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            if self.alpha.device != targets.device:
                self.alpha = self.alpha.to(targets.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        return focal_loss.mean()


class ModelFactory:
    """Factory class for creating models."""
    
    @staticmethod
    def create_model(
        model_type: str = "baseline",
        num_classes: Optional[Dict[str, int]] = None,
        **kwargs
    ) -> nn.Module:
        """Create model based on type."""
        if num_classes is None:
            num_classes = {
                "cleanliness": MODEL_CONFIG["baseline"]["num_classes"]["cleanliness"],
                "integrity": MODEL_CONFIG["baseline"]["num_classes"]["integrity"]
            }
        
        if model_type == "baseline":
            config = MODEL_CONFIG["baseline"]
            return BaselineModel(
                num_classes=num_classes,
                pretrained=config["pretrained"],
                dropout=config["dropout"],
                **kwargs
            )
        
        elif model_type == "improved":
            config = MODEL_CONFIG["improved"]
            return ImprovedModel(
                num_classes=num_classes,
                model_name=config["name"],
                pretrained=config["pretrained"],
                dropout=config["dropout"],
                **kwargs
            )
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    @staticmethod
    def create_loss(
        task_weights: Optional[Dict[str, float]] = None,
        class_weights: Optional[Dict[str, torch.Tensor]] = None,
        loss_type: str = "cross_entropy"
    ) -> MultiTaskLoss:
        """Create multi-task loss function."""
        if task_weights is None:
            task_weights = {
                "cleanliness": 1.0,
                "integrity": 1.0
            }
        
        return MultiTaskLoss(
            task_weights=task_weights,
            class_weights=class_weights,
            loss_type=loss_type
        )


class ModelUtils:
    """Utility functions for model operations."""
    
    @staticmethod
    def count_parameters(model: nn.Module) -> Tuple[int, int]:
        """Count total and trainable parameters."""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return total_params, trainable_params
    
    @staticmethod
    def freeze_backbone(model: Union[BaselineModel, ImprovedModel], freeze: bool = True):
        """Freeze or unfreeze backbone parameters."""
        if isinstance(model, BaselineModel):
            backbone_params = list(model.backbone.parameters())[:-2]  # Exclude classifier
        elif isinstance(model, ImprovedModel):
            backbone_params = model.backbone.parameters()
        else:
            raise ValueError("Unsupported model type")
        
        for param in backbone_params:
            param.requires_grad = not freeze
        
        logger.info(f"Backbone parameters {'frozen' if freeze else 'unfrozen'}")
    
    @staticmethod
    def get_model_summary(model: nn.Module) -> str:
        """Get model summary string."""
        total_params, trainable_params = ModelUtils.count_parameters(model)
        
        summary = f"""
Model Summary:
=============
Total parameters: {total_params:,}
Trainable parameters: {trainable_params:,}
Non-trainable parameters: {total_params - trainable_params:,}

Model architecture:
{model}
"""
        return summary
    
    @staticmethod
    def save_model(
        model: nn.Module, 
        save_path: str, 
        epoch: int,
        optimizer_state: Optional[dict] = None,
        scheduler_state: Optional[dict] = None,
        metrics: Optional[dict] = None
    ):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'model_class': model.__class__.__name__,
            'model_config': {
                'num_classes': getattr(model, 'num_classes', None)
            }
        }
        
        if optimizer_state:
            checkpoint['optimizer_state_dict'] = optimizer_state
        
        if scheduler_state:
            checkpoint['scheduler_state_dict'] = scheduler_state
        
        if metrics:
            checkpoint['metrics'] = metrics
        
        torch.save(checkpoint, save_path)
        logger.info(f"Model saved to {save_path}")
    
    @staticmethod
    def load_model(
        model_path: str, 
        model_type: str = "baseline",
        device: str = "cpu"
    ) -> nn.Module:
        """Load model from checkpoint."""
        checkpoint = torch.load(model_path, map_location=device)
        
        # Get model config from checkpoint or use default
        model_config = checkpoint.get('model_config', {})
        num_classes = model_config.get('num_classes')
        
        # Create model
        model = ModelFactory.create_model(model_type, num_classes)
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        
        logger.info(f"Model loaded from {model_path}")
        return model


def test_models():
    """Test model creation and forward pass."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Test input
    batch_size = 4
    input_tensor = torch.randn(batch_size, 3, *IMAGE_CONFIG["input_size"]).to(device)
    
    # Test baseline model
    logger.info("Testing baseline model...")
    baseline_model = ModelFactory.create_model("baseline").to(device)
    baseline_output = baseline_model(input_tensor)
    
    print("Baseline model output shapes:")
    for task, output in baseline_output.items():
        print(f"  {task}: {output.shape}")
    
    # Test improved model
    logger.info("Testing improved model...")
    improved_model = ModelFactory.create_model("improved").to(device)
    improved_output = improved_model(input_tensor)
    
    print("Improved model output shapes:")
    for task, output in improved_output.items():
        print(f"  {task}: {output.shape}")
    
    # Test loss function
    logger.info("Testing loss function...")
    loss_fn = ModelFactory.create_loss()
    
    # Create dummy targets
    targets = {
        "cleanliness": torch.randint(0, 2, (batch_size,)).to(device),
        "integrity": torch.randint(0, 2, (batch_size,)).to(device)
    }
    
    total_loss, task_losses = loss_fn(baseline_output, targets)
    print(f"Total loss: {total_loss.item():.4f}")
    for task, loss in task_losses.items():
        print(f"  {task} loss: {loss.item():.4f}")
    
    # Print model summaries
    print("\n" + ModelUtils.get_model_summary(baseline_model))
    print("\n" + ModelUtils.get_model_summary(improved_model))


if __name__ == "__main__":
    test_models()