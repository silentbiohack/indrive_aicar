#!/usr/bin/env python3
"""
Script to organize manually downloaded datasets into classification structure.
"""

import os
import shutil
from pathlib import Path
import logging
from PIL import Image
import random

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def organize_datasets():
    """Organize downloaded datasets for classification."""
    
    # Create target directory structure
    base_dir = Path('data')
    
    # Classification directories
    clean_dir = base_dir / 'cleanliness' / 'clean'
    dirty_dir = base_dir / 'cleanliness' / 'dirty'
    intact_dir = base_dir / 'integrity' / 'intact' 
    damaged_dir = base_dir / 'integrity' / 'damaged'
    
    for dir_path in [clean_dir, dirty_dir, intact_dir, damaged_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {dir_path}")
    
    # Process raw datasets
    raw_dir = base_dir / 'raw_datasets'
    
    if not raw_dir.exists():
        logger.error(f"Raw datasets directory not found: {raw_dir}")
        logger.info("Please download datasets manually and place them in data/raw_datasets/")
        return
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    
    # Process each dataset
    for dataset_dir in raw_dir.iterdir():
        if not dataset_dir.is_dir():
            continue
            
        logger.info(f"Processing dataset: {dataset_dir.name}")
        
        # Find all images in dataset
        images = []
        for ext in image_extensions:
            images.extend(dataset_dir.rglob(f'*{ext}'))
            images.extend(dataset_dir.rglob(f'*{ext.upper()}'))
        
        logger.info(f"Found {len(images)} images in {dataset_dir.name}")
        
        # Categorize images based on dataset name and content
        for img_path in images:
            try:
                # Verify image can be opened
                with Image.open(img_path) as img:
                    # Convert to RGB if needed
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    
                    # Create unique filename
                    new_name = f"{dataset_dir.name}_{img_path.stem}_{random.randint(1000,9999)}.jpg"
                    
                    # Categorize based on dataset name
                    if any(keyword in dataset_dir.name.lower() for keyword in ['rust', 'scratch', 'dent', 'damage']):
                        # These are damaged/dirty images
                        damaged_path = damaged_dir / new_name
                        dirty_path = dirty_dir / new_name
                        
                        img.save(damaged_path, 'JPEG', quality=95)
                        img.save(dirty_path, 'JPEG', quality=95)
                        
                    else:
                        # Assume clean/intact for other images
                        intact_path = intact_dir / new_name
                        clean_path = clean_dir / new_name
                        
                        img.save(intact_path, 'JPEG', quality=95)
                        img.save(clean_path, 'JPEG', quality=95)
                        
            except Exception as e:
                logger.warning(f"Failed to process {img_path}: {e}")
                continue
    
    # Print summary
    for category_dir in [clean_dir, dirty_dir, intact_dir, damaged_dir]:
        count = len(list(category_dir.glob('*.jpg')))
        logger.info(f"{category_dir.parent.name}/{category_dir.name}: {count} images")
    
    logger.info("Dataset organization complete!")

if __name__ == "__main__":
    organize_datasets()
