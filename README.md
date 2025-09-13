# 🚗 AiCAR - Система анализа состояния автомобилей

Интеллектуальная система компьютерного зрения для определения состояния автомобилей по фотографиям с интегрированными дашбордами и enhanced AI моделями. Решает две независимые задачи:
- **Чистота** (cleanliness): чистый/грязный
- **Целостность** (integrity): целый/битый

## 🎯 Контекст продукта

Проект разработан для inDrive с целью повышения доверия и качества сервиса:
- Safety-сигналы в UI
- Напоминания водителю
- Предупреждения пассажиру
- Сигналы в систему качества
- Интегрированная аналитика и мониторинг

## ✨ Новые возможности

- 🎨 **Интегрированный дашборд** с дизайном в стиле inDrive
- 🧠 **Enhanced AI модели** с продвинутыми техниками обучения
- 📊 **Real-time аналитика** и мониторинг системы
- 🖼️ **Анализ изображений** с визуализацией результатов
- 📈 **Статистика** использования и точности моделей

## 🚀 Быстрый старт

### Установка

```bash
# Создание виртуального окружения
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate     # Windows

# Установка основных зависимостей
pip install -r requirements.txt

# Установка зависимостей для дашбордов
pip install -r requirements_dashboard.txt
```

### 🎮 Запуск дашбордов

```bash
# Интегрированный дашборд (рекомендуется)
streamlit run app/integrated_dashboard.py --server.port 8503

# Основной дашборд
streamlit run app/dashboard.py --server.port 8502

# Простое демо
streamlit run app/demo.py
```

### 🔧 Использование через командную строку

```bash
# Обучение модели
make train

# Оценка модели
make eval

# Инференс на одном изображении
python src/infer.py --img path/to/image.jpg

# Обучение enhanced модели
python train_ultimate_enhanced.py
```

## 📁 Структура проекта

```
AiCAR/
├── README.md
├── INTEGRATED_DASHBOARD_README.md  # Документация дашборда
├── DATASET_DOWNLOAD_INSTRUCTIONS.md
├── requirements.txt
├── requirements_dashboard.txt      # Зависимости для дашбордов
├── Makefile
├── src/
│   ├── config.py                  # Конфигурация
│   ├── data_prep.py              # Подготовка данных
│   ├── model.py                  # Базовые архитектуры
│   ├── advanced_model.py         # Продвинутые модели
│   ├── ultimate_model.py         # Enhanced модели
│   ├── train.py                  # Базовое обучение
│   ├── evaluate.py               # Оценка и метрики
│   ├── infer.py                  # Инференс
│   └── statistics_manager.py     # Управление статистикой
├── app/
│   ├── demo.py                   # Простое демо
│   ├── dashboard.py              # Основной дашборд
│   └── integrated_dashboard.py   # Интегрированный дашборд
├── config/
│   └── training_config.json      # Конфигурация обучения
├── data/                         # Данные
│   ├── cleanliness/
│   ├── integrity/
│   └── statistics.db             # База данных статистики
├── models/
│   └── best_advanced_model.pth   # Обученные модели
├── test_images/                  # Тестовые изображения
│   ├── clean_car_real.jpg
│   ├── damaged_car_real.jpg
│   └── dirty_car_real.jpg
├── runs/                         # Логи обучения
├── tests/
│   └── test_smoke.py            # Тесты
├── presentation/
│   └── outline.md               # Презентация
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── nginx.conf
├── train_simple.py              # Простое обучение
├── train_advanced_model.py      # Продвинутое обучение
├── train_ultimate_enhanced.py   # Enhanced обучение
├── download_datasets.py         # Скачивание данных
├── download_with_api_key.py     # Скачивание с API ключом
├── organize_downloaded_data.py  # Организация данных
└── LICENSE_DATA.md
```

## Источники данных

Используются открытые датасеты с Roboflow Universe:
- [Rust and Scratch Dataset](https://universe.roboflow.com/seva-at1qy/rust-and-scrach)
- [Car Scratch and Dent Dataset](https://universe.roboflow.com/carpro/car-scratch-and-dent)
- [Car Scratch Dataset](https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs)

## 🏗️ Архитектура

### Baseline модель
- ResNet-18 с предобученными весами ImageNet
- Multi-task архитектура с двумя выходами

### Продвинутая модель
- EfficientNet-B0 или ConvNeXt-Tiny
- Расширенные аугментации
- Балансировка классов

### Enhanced модели (Ultimate)
- **EfficientNet-B0** - быстрый и эффективный
- **ConvNeXt Base** - современная архитектура
- **ConvNeXt Large** - высокая точность
- **Swin Transformer** - максимальная точность

### 🚀 Продвинутые техники обучения
- **SSL Pre-training** - самообучение без учителя
- **Knowledge Distillation** - передача знаний
- **Test Time Augmentation** - аугментации во время инференса
- **Progressive Resizing** - постепенное увеличение размера
- **Mixup/CutMix** - продвинутые аугментации
- **Focal Loss** - для несбалансированных классов

## Метрики

Для каждой задачи:
- Accuracy, Precision, Recall, F1
- ROC-AUC, PR-AUC
- Матрицы ошибок
- Grad-CAM визуализации

## Ограничения

- Работает лучше всего при хорошем освещении
- Может испытывать трудности с сильно засвеченными изображениями
- Ночные снимки требуют дополнительной предобработки
- Автоматически блюрит номерные знаки для защиты приватности

## Лицензия

См. LICENSE_DATA.md для информации о лицензиях используемых данных.

## Разработка

```bash
# Запуск тестов
python -m pytest tests/

# Линтинг
flake8 src/ app/ tests/

# Форматирование
black src/ app/ tests/
```

## 💻 Требования к системе

- Python 3.10+
- CUDA (опционально, для GPU ускорения)
- 8GB RAM минимум (16GB рекомендуется для enhanced моделей)
- 2GB свободного места на диске
- Современный веб-браузер для дашбордов

## 🌐 Доступ к дашбордам

После запуска дашбордов они будут доступны по адресам:
- **Интегрированный дашборд**: http://localhost:8503
- **Основной дашборд**: http://localhost:8502
- **Простое демо**: http://localhost:8501

## 📊 Возможности дашбордов

- 🖼️ **Анализ изображений** - загрузка и анализ фотографий автомобилей
- 📈 **Статистика** - просмотр статистики использования и точности
- 🎨 **Визуализация** - интерактивные графики и диаграммы
- ⚙️ **Настройки модели** - выбор архитектуры и параметров
- 📱 **Адаптивный дизайн** - работа на всех устройствах