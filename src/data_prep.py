"""Data preparation module for AiCAR project.

Handles data loading, preprocessing, augmentation, and privacy protection.
"""

import os
import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ExifTags
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

try:
    from roboflow import Roboflow
except ImportError:
    Roboflow = None
    logging.warning("Roboflow not installed. Local data loading only.")

try:
    import easyocr
except ImportError:
    easyocr = None
    logging.warning("EasyOCR not installed. License plate detection disabled.")

from config import (
    DATA_CONFIG, IMAGE_CONFIG, AUGMENTATION_CONFIG, SPLIT_CONFIG,
    PRIVACY_CONFIG, SEEDS, DATA_DIR, CLASS_LABELS, LABEL_TO_CLASS
)

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PrivacyProtector:
    """Handles privacy protection by blurring license plates and faces."""
    
    def __init__(self):
        self.ocr_reader = None
        if easyocr:
            try:
                self.ocr_reader = easyocr.Reader(['en', 'ru'])
            except Exception as e:
                logger.warning(f"Failed to initialize OCR reader: {e}")
    
    def remove_exif(self, image_path: Path) -> None:
        """Remove EXIF data from image."""
        try:
            image = Image.open(image_path)
            data = list(image.getdata())
            image_without_exif = Image.new(image.mode, image.size)
            image_without_exif.putdata(data)
            image_without_exif.save(image_path)
        except Exception as e:
            logger.warning(f"Failed to remove EXIF from {image_path}: {e}")
    
    def detect_and_blur_license_plates(self, image: np.ndarray) -> np.ndarray:
        """Detect and blur license plates using OCR."""
        if not self.ocr_reader:
            return image
        
        try:
            results = self.ocr_reader.readtext(image)
            
            for (bbox, text, confidence) in results:
                # Simple heuristic for license plates
                if (confidence > 0.5 and 
                    len(text) >= 4 and 
                    any(char.isdigit() for char in text) and
                    any(char.isalpha() for char in text)):
                    
                    # Convert bbox to integer coordinates
                    bbox = np.array(bbox, dtype=np.int32)
                    x_min = min(bbox[:, 0])
                    y_min = min(bbox[:, 1])
                    x_max = max(bbox[:, 0])
                    y_max = max(bbox[:, 1])
                    
                    # Blur the region
                    roi = image[y_min:y_max, x_min:x_max]
                    blurred_roi = cv2.GaussianBlur(roi, PRIVACY_CONFIG["blur_kernel_size"], 0)
                    image[y_min:y_max, x_min:x_max] = blurred_roi
        
        except Exception as e:
            logger.warning(f"License plate detection failed: {e}")
        
        return image
    
    def blur_license_plates(self, image: np.ndarray) -> np.ndarray:
        """Alias for detect_and_blur_license_plates for compatibility."""
        return self.detect_and_blur_license_plates(image)
    
    def blur_faces(self, image: np.ndarray) -> np.ndarray:
        """Detect and blur faces in the image."""
        try:
            import face_recognition
            
            # Find face locations
            face_locations = face_recognition.face_locations(image)
            
            for (top, right, bottom, left) in face_locations:
                # Blur the face region
                roi = image[top:bottom, left:right]
                blurred_roi = cv2.GaussianBlur(roi, PRIVACY_CONFIG["blur_kernel_size"], 0)
                image[top:bottom, left:right] = blurred_roi
                
        except ImportError:
            logger.warning("face_recognition library not available for face blurring")
        except Exception as e:
            logger.warning(f"Face detection failed: {e}")
        
        return image
    
    def process_image(self, image_path: Path) -> np.ndarray:
        """Apply all privacy protection measures."""
        # Remove EXIF data
        if PRIVACY_CONFIG["remove_exif"]:
            self.remove_exif(image_path)
        
        # Load image
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Blur license plates
        if PRIVACY_CONFIG["blur_license_plates"]:
            image = self.detect_and_blur_license_plates(image)
        
        return image


class RoboflowDataLoader:
    """Handles data loading from Roboflow datasets."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("ROBOFLOW_API_KEY")
        self.rf = None
        
        if Roboflow and self.api_key:
            try:
                self.rf = Roboflow(api_key=self.api_key)
            except Exception as e:
                logger.error(f"Failed to initialize Roboflow: {e}")
    
    def download_dataset(self, dataset_config: Dict, target_dir: Path) -> bool:
        """Download dataset from Roboflow."""
        if not self.rf:
            logger.error("Roboflow not initialized")
            return False
        
        try:
            project = self.rf.workspace(dataset_config["workspace"]).project(dataset_config["project"])
            dataset = project.version(dataset_config["version"]).download(
                dataset_config["format"],
                location=str(target_dir)
            )
            logger.info(f"Downloaded dataset to {target_dir}")
            return True
        except Exception as e:
            logger.error(f"Failed to download dataset: {e}")
            return False
    
    def download_all_datasets(self) -> bool:
        """Download all configured datasets."""
        success = True
        for name, config in DATA_CONFIG["roboflow_datasets"].items():
            target_dir = DATA_DIR / "roboflow" / name
            target_dir.mkdir(parents=True, exist_ok=True)
            
            if not self.download_dataset(config, target_dir):
                success = False
        
        return success


class DatasetMapper:
    """Maps dataset labels to our classification tasks."""
    
    def __init__(self):
        self.label_mappings = {
            "rust_scratch": {
                "integrity": {
                    "rust": "damaged",
                    "scratch": "damaged",
                    "normal": "intact"
                }
            },
            "car_scratch_dent": {
                "integrity": {
                    "scratch": "damaged",
                    "dent": "damaged",
                    "normal": "intact"
                }
            },
            "car_scratch": {
                "integrity": {
                    "scratch": "damaged",
                    "normal": "intact"
                }
            }
        }
    
    def map_labels(self, dataset_name: str, original_labels: List[str]) -> Dict[str, List[str]]:
        """Map original labels to our task labels."""
        mapped = {"cleanliness": [], "integrity": []}
        
        if dataset_name in self.label_mappings:
            mapping = self.label_mappings[dataset_name]
            
            for label in original_labels:
                # Map integrity labels
                if "integrity" in mapping and label in mapping["integrity"]:
                    mapped["integrity"].append(mapping["integrity"][label])
                else:
                    mapped["integrity"].append("intact")  # default
                
                # For cleanliness, we'll need to infer or use default
                mapped["cleanliness"].append("clean")  # default, can be improved with heuristics
        
        return mapped


class CarDataset(Dataset):
    """PyTorch dataset for car condition classification."""
    
    def __init__(
        self,
        image_paths: List[Path],
        labels: Dict[str, List[int]],
        transform: Optional[A.Compose] = None,
        privacy_protector: Optional[PrivacyProtector] = None
    ):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.privacy_protector = privacy_protector
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        image_path = self.image_paths[idx]
        
        # Load and process image
        if self.privacy_protector:
            image = self.privacy_protector.process_image(image_path)
        else:
            image = cv2.imread(str(image_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]
        else:
            # Default transform
            image = cv2.resize(image, IMAGE_CONFIG["input_size"])
            image = image.astype(np.float32) / 255.0
            image = torch.from_numpy(image).permute(2, 0, 1)
        
        # Get labels
        labels_dict = {}
        for task in ["cleanliness", "integrity"]:
            labels_dict[task] = torch.tensor(self.labels[task][idx], dtype=torch.long)
        
        return image, labels_dict


class DataPreprocessor:
    """Main class for data preprocessing and loading."""
    
    def __init__(self, use_privacy_protection: bool = True):
        self.privacy_protector = PrivacyProtector() if use_privacy_protection else None
        self.roboflow_loader = RoboflowDataLoader()
        self.dataset_mapper = DatasetMapper()
        
        # Set random seeds
        self._set_seeds()
    
    def _set_seeds(self):
        """Set random seeds for reproducibility."""
        random.seed(SEEDS["python"])
        np.random.seed(SEEDS["numpy"])
        torch.manual_seed(SEEDS["torch"])
    
    def create_transforms(self, mode: str = "baseline", phase: str = "train") -> A.Compose:
        """Create augmentation transforms."""
        config = AUGMENTATION_CONFIG[mode]
        
        if phase == "train":
            transforms_list = [
                A.Resize(*IMAGE_CONFIG["input_size"]),
                A.HorizontalFlip(p=config["horizontal_flip"]),
                A.VerticalFlip(p=config["vertical_flip"]),
                A.Rotate(limit=config["rotation"], p=0.5),
                A.ColorJitter(
                    brightness=config["brightness"],
                    contrast=config["contrast"],
                    saturation=config["saturation"],
                    hue=config["hue"],
                    p=0.5
                ),
            ]
            
            if mode == "improved":
                transforms_list.extend([
                    A.GaussianBlur(blur_limit=3, p=config["gaussian_blur"]),
                    A.GaussNoise(var_limit=(10.0, 50.0), p=config["gaussian_noise"]),
                    A.RandomResizedCrop(*IMAGE_CONFIG["input_size"], scale=(0.8, 1.0), p=config["random_crop"]),
                    A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=config["cutout"])
                ])
        else:
            transforms_list = [
                A.Resize(*IMAGE_CONFIG["input_size"]),
            ]
        
        transforms_list.extend([
            A.Normalize(
                mean=IMAGE_CONFIG["mean"],
                std=IMAGE_CONFIG["std"],
                max_pixel_value=IMAGE_CONFIG["max_pixel_value"]
            ),
            ToTensorV2()
        ])
        
        return A.Compose(transforms_list)
    
    def load_local_data(self) -> Tuple[List[Path], Dict[str, List[int]]]:
        """Load data from local directory structure."""
        image_paths = []
        labels = {"cleanliness": [], "integrity": []}
        
        # Load all images and create labels for both tasks
        all_images = {}
        
        for task, classes in DATA_CONFIG["local_data_structure"].items():
            task_dir = DATA_DIR / task
            if not task_dir.exists():
                logger.warning(f"Task directory {task_dir} does not exist")
                continue
            
            for class_name in classes:
                class_dir = task_dir / class_name
                if not class_dir.exists():
                    continue
                
                class_images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpeg"))
                
                for img_path in class_images:
                    if img_path not in all_images:
                        all_images[img_path] = {"cleanliness": 0, "integrity": 0}  # default labels
                    
                    # Set label for current task
                    all_images[img_path][task] = LABEL_TO_CLASS[task][class_name]
        
        # Convert to lists
        for img_path, img_labels in all_images.items():
            image_paths.append(img_path)
            labels["cleanliness"].append(img_labels["cleanliness"])
            labels["integrity"].append(img_labels["integrity"])
        
        logger.info(f"Loaded {len(image_paths)} images")
        logger.info(f"Cleanliness labels: {labels['cleanliness']}")
        logger.info(f"Integrity labels: {labels['integrity']}")
        
        return image_paths, labels
    
    def create_data_splits(
        self, 
        image_paths: List[Path], 
        labels: Dict[str, List[int]]
    ) -> Tuple[Dict[str, List[Path]], Dict[str, Dict[str, List[int]]]]:
        """Create train/val/test splits."""
        # Create stratification labels (combine both tasks)
        stratify_labels = [f"{labels['cleanliness'][i]}_{labels['integrity'][i]}" 
                          for i in range(len(image_paths))]
        
        # First split: train + val, test
        train_val_paths, test_paths, train_val_stratify, test_stratify = train_test_split(
            image_paths,
            stratify_labels,
            test_size=SPLIT_CONFIG["test_ratio"],
            stratify=stratify_labels if SPLIT_CONFIG["stratify"] else None,
            random_state=SPLIT_CONFIG["random_state"]
        )
        
        # Split labels accordingly
        train_val_labels = {task: [labels[task][i] for i, path in enumerate(image_paths) if path in train_val_paths] for task in labels}
        test_labels = {task: [labels[task][i] for i, path in enumerate(image_paths) if path in test_paths] for task in labels}
        
        # Second split: train, val
        val_ratio_adjusted = SPLIT_CONFIG["val_ratio"] / (1 - SPLIT_CONFIG["test_ratio"])
        train_val_stratify_labels = [f"{train_val_labels['cleanliness'][i]}_{train_val_labels['integrity'][i]}" 
                                    for i in range(len(train_val_paths))]
        
        train_paths, val_paths, train_stratify, val_stratify = train_test_split(
            train_val_paths,
            train_val_stratify_labels,
            test_size=val_ratio_adjusted,
            stratify=train_val_stratify_labels if SPLIT_CONFIG["stratify"] else None,
            random_state=SPLIT_CONFIG["random_state"]
        )
        
        # Split labels accordingly
        train_labels = {task: [train_val_labels[task][i] for i, path in enumerate(train_val_paths) if path in train_paths] for task in labels}
        val_labels = {task: [train_val_labels[task][i] for i, path in enumerate(train_val_paths) if path in val_paths] for task in labels}
        
        splits = {
            "train": train_paths,
            "val": val_paths,
            "test": test_paths
        }
        
        split_labels = {
            "train": train_labels,
            "val": val_labels,
            "test": test_labels
        }
        
        return splits, split_labels
    
    def create_datasets(
        self, 
        splits: Dict[str, List[Path]], 
        split_labels: Dict[str, Dict[str, List[int]]],
        model_type: str = "baseline"
    ) -> Dict[str, CarDataset]:
        """Create PyTorch datasets for each split."""
        datasets = {}
        
        for split_name in ["train", "val", "test"]:
            transform = self.create_transforms(
                mode=model_type, 
                phase="train" if split_name == "train" else "val"
            )
            
            datasets[split_name] = CarDataset(
                image_paths=splits[split_name],
                labels=split_labels[split_name],
                transform=transform,
                privacy_protector=self.privacy_protector
            )
        
        return datasets
    
    def create_dataloaders(
        self, 
        datasets: Dict[str, CarDataset], 
        batch_size: int = 32
    ) -> Dict[str, DataLoader]:
        """Create PyTorch dataloaders."""
        dataloaders = {}
        
        for split_name, dataset in datasets.items():
            shuffle = split_name == "train"
            
            dataloaders[split_name] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=4,
                pin_memory=torch.cuda.is_available(),
                drop_last=shuffle
            )
        
        return dataloaders
    
    def save_data_info(self, splits: Dict, split_labels: Dict, save_path: Path):
        """Save data split information."""
        info = {
            "splits": {k: [str(p) for p in v] for k, v in splits.items()},
            "labels": split_labels,
            "class_distribution": {}
        }
        
        # Calculate class distributions
        for split_name in splits.keys():
            info["class_distribution"][split_name] = {}
            for task in ["cleanliness", "integrity"]:
                task_labels = split_labels[split_name][task]
                unique, counts = np.unique(task_labels, return_counts=True)
                info["class_distribution"][split_name][task] = dict(zip(unique.tolist(), counts.tolist()))
        
        with open(save_path, 'w') as f:
            json.dump(info, f, indent=2)
        
        logger.info(f"Data info saved to {save_path}")


def main():
    """Main function for data preparation."""
    preprocessor = DataPreprocessor()
    
    # Try to download Roboflow datasets
    logger.info("Attempting to download Roboflow datasets...")
    preprocessor.roboflow_loader.download_all_datasets()
    
    # Load local data
    logger.info("Loading local data...")
    image_paths, labels = preprocessor.load_local_data()
    
    if not image_paths:
        logger.error("No data found. Please check data directory structure.")
        return
    
    logger.info(f"Found {len(image_paths)} images")
    
    # Create splits
    logger.info("Creating data splits...")
    splits, split_labels = preprocessor.create_data_splits(image_paths, labels)
    
    # Save data info
    preprocessor.save_data_info(splits, split_labels, DATA_DIR / "data_info.json")
    
    # Create datasets and dataloaders
    logger.info("Creating datasets...")
    datasets = preprocessor.create_datasets(splits, split_labels)
    dataloaders = preprocessor.create_dataloaders(datasets)
    
    # Print statistics
    for split_name, dataloader in dataloaders.items():
        logger.info(f"{split_name}: {len(dataloader.dataset)} samples, {len(dataloader)} batches")
    
    logger.info("Data preparation completed!")


if __name__ == "__main__":
    main()