#!/usr/bin/env python3
"""
Script to download real datasets from Roboflow for car damage detection.
Provides instructions for manual download when API key is not available.
"""

import os
import requests
import zipfile
import shutil
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def print_download_instructions():
    """Print instructions for manually downloading datasets."""
    print("\n" + "="*60)
    print("ИНСТРУКЦИИ ПО ЗАГРУЗКЕ ДАТАСЕТОВ")
    print("="*60)
    
    datasets = [
        {
            'name': 'Rust and Scratch Dataset',
            'url': 'https://universe.roboflow.com/seva-at1qy/rust-and-scrach',
            'description': 'Датасет с изображениями ржавчины и царапин на автомобилях'
        },
        {
            'name': 'Car Scratch and Dent Dataset', 
            'url': 'https://universe.roboflow.com/carpro/car-scratch-and-dent',
            'description': 'Датасет с царапинами и вмятинами на автомобилях'
        },
        {
            'name': 'Car Scratch Dataset',
            'url': 'https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs', 
            'description': 'Датасет с царапинами на автомобилях'
        }
    ]
    
    print("\nДля загрузки датасетов выполните следующие шаги:")
    print("\n1. Зарегистрируйтесь на Roboflow: https://roboflow.com/")
    print("2. Получите API ключ в настройках аккаунта")
    print("3. Загрузите каждый датасет:")
    
    for i, dataset in enumerate(datasets, 1):
        print(f"\n   {i}. {dataset['name']}")
        print(f"      URL: {dataset['url']}")
        print(f"      Описание: {dataset['description']}")
        print(f"      Формат: YOLOv8 или COCO")
    
    print("\n4. Распакуйте загруженные архивы в папку 'data/raw_datasets/'")
    print("5. Запустите: python organize_downloaded_data.py")
    
    print("\n" + "="*60)

def create_sample_roboflow_script():
    """Create a script template for downloading with API key."""
    script_content = '''#!/usr/bin/env python3
"""
Script to download datasets from Roboflow with API key.
Replace YOUR_API_KEY with your actual Roboflow API key.
"""

from roboflow import Roboflow
import os

# Replace with your actual API key
API_KEY = "YOUR_API_KEY_HERE"

def download_with_api_key():
    """Download datasets using Roboflow API."""
    rf = Roboflow(api_key=API_KEY)
    
    datasets = [
        {"workspace": "seva-at1qy", "project": "rust-and-scrach", "version": 1},
        {"workspace": "carpro", "project": "car-scratch-and-dent", "version": 1},
        {"workspace": "project-kmnth", "project": "car-scratch-xgxzs", "version": 1}
    ]
    
    for dataset in datasets:
        try:
            project = rf.workspace(dataset["workspace"]).project(dataset["project"])
            version = project.version(dataset["version"])
            
            # Download in YOLOv8 format
            version.download("yolov8", location=f"data/raw_datasets/{dataset['project']}")
            print(f"Successfully downloaded {dataset['project']}")
            
        except Exception as e:
            print(f"Failed to download {dataset['project']}: {e}")

if __name__ == "__main__":
    if API_KEY == "YOUR_API_KEY_HERE":
        print("Please replace YOUR_API_KEY_HERE with your actual Roboflow API key")
    else:
        download_with_api_key()
'''
    
    with open('download_with_api_key.py', 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    logger.info("Created download_with_api_key.py template")

def create_data_organizer():
    """Create script to organize manually downloaded data."""
    organizer_content = '''#!/usr/bin/env python3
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
'''
    
    with open('organize_downloaded_data.py', 'w', encoding='utf-8') as f:
        f.write(organizer_content)
    
    logger.info("Created organize_downloaded_data.py")

def create_sample_data_fallback():
    """Create sample data as fallback if real datasets are not available."""
    logger.info("Creating sample data as fallback...")
    
    # Create directory structure
    base_dir = Path('data')
    
    clean_dir = base_dir / 'cleanliness' / 'clean'
    dirty_dir = base_dir / 'cleanliness' / 'dirty'
    intact_dir = base_dir / 'integrity' / 'intact'
    damaged_dir = base_dir / 'integrity' / 'damaged'
    
    for dir_path in [clean_dir, dirty_dir, intact_dir, damaged_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Create simple colored images as placeholders
    from PIL import Image, ImageDraw, ImageFont
    import random
    
    def create_sample_image(category, index):
        # Create 224x224 image
        img = Image.new('RGB', (224, 224), color=(random.randint(100, 255), random.randint(100, 255), random.randint(100, 255)))
        draw = ImageDraw.Draw(img)
        
        # Add some simple patterns
        for _ in range(10):
            x1, y1 = random.randint(0, 200), random.randint(0, 200)
            x2, y2 = x1 + random.randint(10, 50), y1 + random.randint(10, 50)
            color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            draw.rectangle([x1, y1, x2, y2], fill=color)
        
        # Add text label
        try:
            draw.text((10, 10), f"{category}_{index}", fill=(0, 0, 0))
        except:
            pass  # Font might not be available
        
        return img
    
    # Create sample images for each category
    categories = {
        'clean': clean_dir,
        'dirty': dirty_dir, 
        'intact': intact_dir,
        'damaged': damaged_dir
    }
    
    for category, dir_path in categories.items():
        for i in range(10):  # 10 images per category
            img = create_sample_image(category, i)
            img_path = dir_path / f"sample_{category}_{i:03d}.jpg"
            img.save(img_path, 'JPEG', quality=95)
        
        logger.info(f"Created 10 sample images in {category}")
    
    logger.info("Sample data creation complete!")

def main():
    """Main function."""
    logger.info("Dataset download script started")
    
    # Print download instructions
    print_download_instructions()
    
    # Create helper scripts
    create_sample_roboflow_script()
    create_data_organizer()
    
    # Create sample data as fallback
    create_sample_data_fallback()
    
    print("\n" + "="*60)
    print("ГОТОВО!")
    print("="*60)
    print("1. Созданы образцы данных для тестирования")
    print("2. Создан скрипт download_with_api_key.py для загрузки с API ключом")
    print("3. Создан скрипт organize_downloaded_data.py для организации данных")
    print("\nМожете начать обучение модели с образцами данных или")
    print("загрузить реальные датасеты следуя инструкциям выше.")
    print("="*60)

if __name__ == "__main__":
    main()