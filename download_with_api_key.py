#!/usr/bin/env python3
"""
Скрипт для загрузки реальных датасетов автомобилей с Roboflow.
Решает проблему с синтетическими обучающими данными.
"""

import os
import requests
import zipfile
from pathlib import Path
import shutil

def setup_roboflow_datasets():
    """Настройка для загрузки датасетов с Roboflow."""
    
    print("🚗 AiCAR - Загрузка реальных датасетов")
    print("="*50)
    
    # Информация о датасетах
    datasets_info = {
        "car-damage-detection": {
            "name": "Car Damage Detection",
            "description": "Датасет для обнаружения повреждений автомобилей",
            "classes": ["damage", "no-damage"],
            "url": "https://universe.roboflow.com/car-damage-detection"
        },
        "car-scratch-and-dent": {
            "name": "Car Scratch and Dent Dataset", 
            "description": "Датасет царапин и вмятин на автомобилях",
            "classes": ["scratch", "dent", "intact"],
            "url": "https://universe.roboflow.com/car-scratch-and-dent"
        },
        "rust-and-scratch": {
            "name": "Rust and Scratch Dataset",
            "description": "Датасет ржавчины и царапин",
            "classes": ["rust", "scratch", "clean"],
            "url": "https://universe.roboflow.com/rust-and-scratch"
        }
    }
    
    print("📋 Доступные датасеты:")
    for key, info in datasets_info.items():
        print(f"\n• {info['name']}")
        print(f"  Классы: {', '.join(info['classes'])}")
        print(f"  URL: {info['url']}")
    
    return datasets_info

def download_datasets():
    """
    Download car damage datasets from Roboflow.
    You need to get an API key from https://roboflow.com
    """
    
    # Get API key from environment or user input
    api_key = os.getenv('ROBOFLOW_API_KEY')
    
    if not api_key:
        print("\n🔑 API ключ не найден")
        print("Получите API ключ на https://roboflow.com")
        api_key = input("Введите ваш Roboflow API ключ: ")
    
    if not api_key:
        print("❌ API ключ не предоставлен.")
        print("\n📋 Альтернатива - ручная загрузка:")
        print("1. https://universe.roboflow.com/university-of-bradford/rust-and-scratch-dataset")
        print("2. https://universe.roboflow.com/roboflow-jvuqo/car-scratch-and-dent-dataset")
        print("3. https://universe.roboflow.com/roboflow-jvuqo/car-scratch-dataset")
        return
    
    try:
        from roboflow import Roboflow
        rf = Roboflow(api_key=api_key)
        
        # Dataset 1: Rust and Scratch Dataset
        print("\n📥 Загрузка Rust and Scratch Dataset...")
        project1 = rf.workspace("university-of-bradford").project("rust-and-scratch-dataset")
        dataset1 = project1.version(2).download("yolov8")
        
        # Dataset 2: Car Scratch and Dent Dataset  
        print("📥 Загрузка Car Scratch and Dent Dataset...")
        project2 = rf.workspace("roboflow-jvuqo").project("car-scratch-and-dent-dataset")
        dataset2 = project2.version(1).download("yolov8")
        
        # Dataset 3: Car Scratch Dataset
        print("📥 Загрузка Car Scratch Dataset...")
        project3 = rf.workspace("roboflow-jvuqo").project("car-scratch-dataset")
        dataset3 = project3.version(1).download("yolov8")
        
        print("\n✅ Все датасеты загружены успешно!")
        print("\n🚀 Следующий шаг: python train_on_real_data.py")
        
    except ImportError:
        print("❌ Библиотека roboflow не установлена")
        print("Установите: pip install roboflow")
    except Exception as e:
        print(f"❌ Ошибка загрузки датасетов: {e}")
        print("Проверьте API ключ и интернет соединение.")
        print("\n📋 Альтернатива - ручная загрузка:")
        print("1. https://universe.roboflow.com/university-of-bradford/rust-and-scratch-dataset")
        print("2. https://universe.roboflow.com/roboflow-jvuqo/car-scratch-and-dent-dataset")
        print("3. https://universe.roboflow.com/roboflow-jvuqo/car-scratch-dataset")

def create_manual_download_instructions():
    """Создает инструкции для ручной загрузки."""
    
    instructions = """
# 🚗 Инструкции по загрузке реальных датасетов

## ❌ Проблема
Текущая модель обучена на синтетических данных (цветные прямоугольники), поэтому не может правильно классифицировать реальные автомобили.

## ✅ Решение: Загрузка реальных датасетов

### Шаг 1: Регистрация на Roboflow
1. Перейдите на https://roboflow.com
2. Создайте бесплатный аккаунт
3. Получите API ключ в настройках профиля

### Шаг 2: Автоматическая загрузка
```bash
# Установите roboflow
pip install roboflow

# Запустите скрипт
python download_with_api_key.py
```

### Шаг 3: Ручная загрузка (если API не работает)
1. **Rust and Scratch Dataset**
   - URL: https://universe.roboflow.com/university-of-bradford/rust-and-scratch-dataset
   - Скачайте в формате YOLO
   - Распакуйте в папку `data/real_datasets/rust_scratch/`

2. **Car Scratch and Dent Dataset**
   - URL: https://universe.roboflow.com/roboflow-jvuqo/car-scratch-and-dent-dataset
   - Скачайте в формате YOLO
   - Распакуйте в папку `data/real_datasets/scratch_dent/`

3. **Car Scratch Dataset**
   - URL: https://universe.roboflow.com/roboflow-jvuqo/car-scratch-dataset
   - Скачайте в формате YOLO
   - Распакуйте в папку `data/real_datasets/car_scratch/`

### Шаг 4: Переобучение модели
```bash
# Запустите переобучение на реальных данных
python train_on_real_data.py
```

## 📊 Сравнение данных

### Текущие (синтетические) данные:
- ❌ 20 изображений (цветные прямоугольники)
- ❌ Классификация по цвету
- ❌ Размер файлов: ~2KB
- ❌ Нет реальных автомобилей

### Реальные данные:
- ✅ 1000+ изображений реальных автомобилей
- ✅ Классификация по признакам повреждений
- ✅ Высокое разрешение
- ✅ Разнообразие типов повреждений

## 🎯 Ожидаемые результаты
После переобучения на реальных данных:
- Модель будет правильно определять поврежденные автомобили
- Улучшится точность классификации с ~50% до 85%+
- Появится возможность детекции различных типов повреждений
"""
    
    with open("DATASET_DOWNLOAD_INSTRUCTIONS.md", "w", encoding="utf-8") as f:
        f.write(instructions)
    
    print("\n📄 Создан файл: DATASET_DOWNLOAD_INSTRUCTIONS.md")

def main():
    """Основная функция."""
    
    # Показываем информацию о датасетах
    datasets_info = setup_roboflow_datasets()
    
    print("\n" + "="*50)
    print("📋 ПЛАН ДЕЙСТВИЙ")
    print("="*50)
    
    print("\n1. ✅ Проблема диагностирована")
    print("   Модель обучена на синтетических данных")
    
    print("\n2. 🔄 Следующие шаги:")
    print("   a) Загрузите реальные датасеты")
    print("   b) Переобучите модель на реальных данных")
    print("   c) Протестируйте на реальных изображениях")
    
    # Создаем инструкции
    create_manual_download_instructions()
    
    # Пытаемся загрузить датасеты
    choice = input("\n🤔 Хотите попробовать загрузить датасеты сейчас? (y/n): ")
    if choice.lower() in ['y', 'yes', 'да', 'д']:
        download_datasets()
    else:
        print("\n📋 Следуйте инструкциям в DATASET_DOWNLOAD_INSTRUCTIONS.md")
    
    print("\n" + "="*50)
    print("✅ ГОТОВО! Следуйте инструкциям для решения проблемы.")
    print("="*50)

if __name__ == "__main__":
    main()
