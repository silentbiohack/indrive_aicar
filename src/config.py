"""Configuration file for AiCAR project.

Contains all hyperparameters, paths, and settings.
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RUNS_DIR = PROJECT_ROOT / "runs"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Create directories if they don't exist
for dir_path in [DATA_DIR, ARTIFACTS_DIR, RUNS_DIR, REPORTS_DIR]:
    dir_path.mkdir(exist_ok=True)

# Data configuration
DATA_CONFIG = {
    "roboflow_datasets": {
        "rust_scratch": {
            "workspace": "seva-at1qy",
            "project": "rust-and-scrach",
            "version": 1,
            "format": "yolov8"
        },
        "car_scratch_dent": {
            "workspace": "carpro",
            "project": "car-scratch-and-dent",
            "version": 1,
            "format": "yolov8"
        },
        "car_scratch": {
            "workspace": "project-kmnth",
            "project": "car-scratch-xgxzs",
            "version": 1,
            "format": "yolov8"
        }
    },
    "local_data_structure": {
        "cleanliness": ["clean", "dirty"],
        "integrity": ["intact", "damaged"]
    }
}

# Image processing
IMAGE_CONFIG = {
    "input_size": (224, 224),  # (height, width)
    "input_size_large": (384, 384),  # For improved model
    "channels": 3,
    "mean": [0.485, 0.456, 0.406],  # ImageNet normalization
    "std": [0.229, 0.224, 0.225],
    "max_pixel_value": 255.0
}

# Model configuration
MODEL_CONFIG = {
    "baseline": {
        "name": "resnet18",
        "pretrained": True,
        "num_classes": {
            "cleanliness": 2,  # clean, dirty
            "integrity": 2     # intact, damaged
        },
        "dropout": 0.2
    },
    "improved": {
        "name": "efficientnet_b0",  # or "convnext_tiny"
        "pretrained": True,
        "num_classes": {
            "cleanliness": 2,
            "integrity": 2
        },
        "dropout": 0.3
    }
}

# Training configuration
TRAIN_CONFIG = {
    "batch_size": 32,
    "num_epochs": 50,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "optimizer": "adamw",
    "scheduler": "onecycle",  # or "cosine"
    "early_stopping_patience": 10,
    "mixed_precision": True,
    "gradient_clip_norm": 1.0,
    
    # Loss weights for multi-task learning
    "loss_weights": {
        "cleanliness": 1.0,
        "integrity": 1.0
    },
    
    # Class weights for imbalanced data
    "class_weights": {
        "cleanliness": [1.0, 1.0],  # [clean, dirty]
        "integrity": [1.0, 1.0]     # [intact, damaged]
    }
}

# Data split configuration
SPLIT_CONFIG = {
    "train_ratio": 0.7,
    "val_ratio": 0.15,
    "test_ratio": 0.15,
    "stratify": True,
    "random_state": 42
}

# Augmentation configuration
AUGMENTATION_CONFIG = {
    "baseline": {
        "horizontal_flip": 0.5,
        "vertical_flip": 0.1,
        "rotation": 15,
        "brightness": 0.2,
        "contrast": 0.2,
        "saturation": 0.2,
        "hue": 0.1
    },
    "improved": {
        "horizontal_flip": 0.5,
        "vertical_flip": 0.2,
        "rotation": 20,
        "brightness": 0.3,
        "contrast": 0.3,
        "saturation": 0.3,
        "hue": 0.15,
        "gaussian_blur": 0.1,
        "gaussian_noise": 0.1,
        "random_crop": 0.8,
        "cutout": 0.2
    }
}

# Evaluation configuration
EVAL_CONFIG = {
    "metrics": [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc"
    ],
    "threshold": 0.5,
    "save_predictions": True,
    "save_confusion_matrix": True,
    "save_pr_curves": True,
    "save_roc_curves": True,
    "grad_cam_samples": 10
}

# Privacy configuration
PRIVACY_CONFIG = {
    "blur_license_plates": True,
    "blur_faces": True,
    "remove_exif": True,
    "blur_kernel_size": (15, 15)
}

# Logging configuration
LOGGING_CONFIG = {
    "log_level": "INFO",
    "log_format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "save_logs": True,
    "wandb_project": "aicar",
    "tensorboard_log_dir": str(RUNS_DIR / "tensorboard")
}

# Random seeds for reproducibility
SEEDS = {
    "python": 42,
    "numpy": 42,
    "torch": 42,
    "cuda": 42
}

# Device configuration
DEVICE_CONFIG = {
    "use_cuda": True,
    "cuda_deterministic": True,
    "cuda_benchmark": False
}

# Class labels
CLASS_LABELS = {
    "cleanliness": {
        0: "clean",
        1: "dirty"
    },
    "integrity": {
        0: "intact",
        1: "damaged"
    }
}

# Reverse mapping for labels
LABEL_TO_CLASS = {
    "cleanliness": {v: k for k, v in CLASS_LABELS["cleanliness"].items()},
    "integrity": {v: k for k, v in CLASS_LABELS["integrity"].items()}
}

# Model paths
MODEL_PATHS = {
    "baseline": ARTIFACTS_DIR / "baseline_best.pt",
    "improved": ARTIFACTS_DIR / "improved_best.pt",
    "best": ARTIFACTS_DIR / "best.pt"
}

# Demo configuration
DEMO_CONFIG = {
    "title": "AiCAR - Анализ состояния автомобилей",
    "max_file_size": 10 * 1024 * 1024,  # 10MB
    "allowed_extensions": ["jpg", "jpeg", "png", "bmp"],
    "confidence_threshold": 0.5,
    "show_grad_cam": True
}

# API configuration
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "workers": 4,
    "timeout": 30
}

# Docker configuration
DOCKER_CONFIG = {
    "base_image": "python:3.10-slim",
    "working_dir": "/app",
    "expose_port": 8000
}