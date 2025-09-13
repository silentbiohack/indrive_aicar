# 🚗 AiCAR Enhanced Integrated Dashboard

## Описание

Интегрированный дашборд AiCAR с enhanced training и дизайном в стиле inDrive. Объединяет в себе:

- 🧠 **Enhanced Model Training** - тренировка с продвинутыми техниками
- 📊 **Real-time Analytics** - аналитика в реальном времени
- 💻 **System Monitoring** - мониторинг системных ресурсов
- 🎨 **inDrive Design System** - современный дизайн

## Особенности

### 🚀 Продвинутые техники тренировки

- **SSL Pre-training** - самообучение без учителя
- **Knowledge Distillation** - передача знаний от teacher к student модели
- **Test Time Augmentation** - аугментации во время инференса
- **Progressive Resizing** - постепенное увеличение размера изображений
- **Mixup/CutMix** - продвинутые аугментации
- **Focal Loss** - для работы с несбалансированными классами

### 🏗️ Поддерживаемые архитектуры

- **EfficientNet-B0** - быстрый и эффективный
- **ConvNeXt Base** - современная архитектура
- **ConvNeXt Large** - высокая точность
- **Swin Transformer** - максимальная точность

### 🎨 Дизайн в стиле inDrive

- **Цветовая схема**: неон-зеленый акцент (#00E36A)
- **Типографика**: Inter с крупными заголовками
- **Анимации**: плавные переходы 150-250ms
- **Компоненты**: карточки с градиентами и тенями

## Установка

### 1. Установка зависимостей

```bash
pip install -r requirements_dashboard.txt
```

### 2. Проверка системы

```bash
# Проверка CUDA (опционально)
python -c "import torch; print(f'CUDA доступна: {torch.cuda.is_available()}')"

# Проверка GPU мониторинга
python -c "import GPUtil; print(f'GPU найдено: {len(GPUtil.getGPUs())}')"
```

## Запуск

### Интегрированный дашборд

```bash
streamlit run app/integrated_dashboard.py --server.port 8503
```

Дашборд будет доступен по адресу: http://localhost:8503

### Отдельные компоненты

```bash
# Обычный дашборд аналитики
streamlit run app/dashboard.py --server.port 8502

# Демо приложение
streamlit run app/demo.py --server.port 8501
```

## Использование

### 🧠 Тренировка модели

1. **Выберите архитектуру** из выпадающего списка
2. **Настройте параметры**:
   - Количество эпох
   - Размер батча (автоматически рекомендуется)
   - Learning rate
3. **Включите продвинутые техники**:
   - SSL Pre-training
   - Knowledge Distillation
   - Test Time Augmentation
   - Progressive Resizing
   - Mixup/CutMix
   - Focal Loss
4. **Укажите путь к данным**
5. **Нажмите "🚀 Запустить тренировку"**

### 📊 Мониторинг

- **Системные ресурсы**: CPU, RAM, GPU, VRAM
- **Прогресс тренировки**: в реальном времени
- **Логи**: последние 20 строк
- **Метрики**: точность, время обработки

### 🎛️ Настройки

- **Автообновление**: каждые 5-60 секунд
- **Период анализа**: 7, 14, 30, 90 дней
- **Экспорт данных**: CSV, Excel

## Конфигурация

### config/training_config.json

Файл содержит настройки для:

- **Архитектуры моделей** с рекомендациями
- **Техники тренировки** с параметрами
- **Функции потерь** с настройками
- **Аугментации данных**
- **Мониторинг и чекпоинты**

### Пример конфигурации

```json
{
  "model": {
    "backbone_options": {
      "efficientnet": {
        "name": "EfficientNet-B0",
        "description": "Быстрый и эффективный для базовых задач",
        "recommended_batch_size": 16,
        "memory_usage": "low"
      }
    }
  }
}
```

## Архитектура

```
app/
├── integrated_dashboard.py    # Главный интегрированный дашборд
├── dashboard.py              # Обычный дашборд аналитики
└── demo.py                   # Демо приложение

config/
└── training_config.json      # Конфигурация тренировки

src/
├── ultimate_model.py         # Enhanced модель с продвинутыми техниками
├── statistics_manager.py     # Менеджер статистики
└── ...

train_ultimate_enhanced.py    # Скрипт enhanced тренировки
```

## Техническая информация

### Системные требования

- **Python**: 3.8+
- **RAM**: минимум 8GB, рекомендуется 16GB+
- **GPU**: опционально, для ускорения тренировки
- **Диск**: минимум 5GB свободного места

### Производительность

- **EfficientNet**: ~100-200 изображений/сек
- **ConvNeXt**: ~50-100 изображений/сек
- **Swin Transformer**: ~30-60 изображений/сек

### Мониторинг ресурсов

- **CPU**: через psutil
- **RAM**: через psutil
- **GPU**: через GPUtil (NVIDIA)
- **Процессы**: автоматическое отслеживание

## Troubleshooting

### Проблемы с GPU

```bash
# Проверка CUDA
nvidia-smi

# Переустановка PyTorch с CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Проблемы с зависимостями

```bash
# Обновление pip
pip install --upgrade pip

# Переустановка зависимостей
pip install -r requirements_dashboard.txt --force-reinstall
```

### Проблемы с памятью

- Уменьшите batch_size
- Используйте EfficientNet вместо больших моделей
- Закройте другие приложения

## Поддержка

Для получения помощи:

1. Проверьте логи в дашборде
2. Убедитесь в корректности путей к данным
3. Проверьте системные требования
4. Обратитесь к документации PyTorch/Streamlit

---

🚗 **AiCAR Enhanced Dashboard** | Powered by inDrive Design System