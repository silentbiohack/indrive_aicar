#!/usr/bin/env python3
"""
Продвинутый скрипт обучения модели для максимальной точности.
Включает улучшенную архитектуру, аугментацию данных и оптимизацию.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, datasets, models
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from collections import Counter
import time
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler

# Импорт из существующих модулей
from src.config import *

class AdvancedMultiTaskResNet(nn.Module):
    """Улучшенная архитектура модели для максимальной точности."""
    
    def __init__(self, num_cleanliness_classes=2, num_integrity_classes=2, dropout_rate=0.5):
        super(AdvancedMultiTaskResNet, self).__init__()
        
        # Используем предобученную ResNet50 для лучшей точности
        self.backbone = models.resnet50(pretrained=True)
        
        # Заморозим первые слои для стабильности
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False
            
        # Получаем размер признаков
        num_features = self.backbone.fc.in_features
        
        # Убираем последний слой
        self.backbone.fc = nn.Identity()
        
        # Добавляем дополнительные слои для лучшего извлечения признаков
        self.feature_extractor = nn.Sequential(
            nn.Linear(num_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate/2)
        )
        
        # Головы для классификации с attention механизмом
        self.cleanliness_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate/2),
            nn.Linear(256, num_cleanliness_classes)
        )
        
        self.integrity_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate/2),
            nn.Linear(256, num_integrity_classes)
        )
        
        # Инициализация весов
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Инициализация весов для лучшей сходимости."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Извлечение признаков через backbone
        features = self.backbone(x)
        
        # Дополнительная обработка признаков
        enhanced_features = self.feature_extractor(features)
        
        # Классификация
        cleanliness_output = self.cleanliness_head(enhanced_features)
        integrity_output = self.integrity_head(enhanced_features)
        
        return cleanliness_output, integrity_output

class AdvancedDataAugmentation:
    """Продвинутая аугментация данных для улучшения обобщения."""
    
    @staticmethod
    def get_train_transforms():
        """Трансформации для обучающего набора."""
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.3,
                hue=0.1
            ),
            transforms.RandomGrayscale(p=0.1),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.33))
        ])
    
    @staticmethod
    def get_val_transforms():
        """Трансформации для валидационного набора."""
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

class FocalLoss(nn.Module):
    """Focal Loss для работы с несбалансированными данными."""
    
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class AdvancedTrainer:
    """Продвинутый тренер модели с множеством оптимизаций."""
    
    def __init__(self, model, device, train_loader, val_loader, 
                 num_epochs=100, patience=15):
        self.model = model
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        self.patience = patience
        
        # Оптимизатор с весовым затуханием
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=0.001,
            weight_decay=0.01,
            betas=(0.9, 0.999)
        )
        
        # Планировщик обучения
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=7,
            min_lr=1e-7
        )
        
        # Функции потерь
        self.cleanliness_criterion = FocalLoss(alpha=1, gamma=2)
        self.integrity_criterion = FocalLoss(alpha=1, gamma=2)
        
        # Mixed precision training
        self.scaler = GradScaler()
        
        # Метрики
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        
        self.best_val_acc = 0.0
        self.epochs_without_improvement = 0
    
    def train_epoch(self):
        """Обучение одной эпохи."""
        self.model.train()
        total_loss = 0.0
        correct_cleanliness = 0
        correct_integrity = 0
        total_samples = 0
        
        for batch_idx, (data, targets) in enumerate(self.train_loader):
            data = data.to(self.device)
            
            # Предполагаем, что у нас есть метки для обеих задач
            if isinstance(targets, tuple):
                cleanliness_targets, integrity_targets = targets
            else:
                # Если только одна метка, используем её для обеих задач
                cleanliness_targets = targets
                integrity_targets = targets
            
            cleanliness_targets = cleanliness_targets.to(self.device)
            integrity_targets = integrity_targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass с mixed precision
            with autocast():
                cleanliness_out, integrity_out = self.model(data)
                
                cleanliness_loss = self.cleanliness_criterion(
                    cleanliness_out, cleanliness_targets
                )
                integrity_loss = self.integrity_criterion(
                    integrity_out, integrity_targets
                )
                
                # Взвешенная сумма потерь
                total_batch_loss = 0.4 * cleanliness_loss + 0.6 * integrity_loss
            
            # Backward pass с gradient scaling
            self.scaler.scale(total_batch_loss).backward()
            
            # Gradient clipping для стабильности
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Статистика
            total_loss += total_batch_loss.item()
            
            _, pred_cleanliness = torch.max(cleanliness_out, 1)
            _, pred_integrity = torch.max(integrity_out, 1)
            
            correct_cleanliness += (pred_cleanliness == cleanliness_targets).sum().item()
            correct_integrity += (pred_integrity == integrity_targets).sum().item()
            total_samples += data.size(0)
            
            if batch_idx % 10 == 0:
                print(f'Батч {batch_idx}/{len(self.train_loader)}, '
                      f'Потери: {total_batch_loss.item():.4f}')
        
        avg_loss = total_loss / len(self.train_loader)
        cleanliness_acc = 100. * correct_cleanliness / total_samples
        integrity_acc = 100. * correct_integrity / total_samples
        
        return avg_loss, cleanliness_acc, integrity_acc
    
    def validate(self):
        """Валидация модели."""
        self.model.eval()
        total_loss = 0.0
        correct_cleanliness = 0
        correct_integrity = 0
        total_samples = 0
        
        all_cleanliness_preds = []
        all_integrity_preds = []
        all_cleanliness_targets = []
        all_integrity_targets = []
        
        with torch.no_grad():
            for data, targets in self.val_loader:
                data = data.to(self.device)
                
                if isinstance(targets, tuple):
                    cleanliness_targets, integrity_targets = targets
                else:
                    cleanliness_targets = targets
                    integrity_targets = targets
                
                cleanliness_targets = cleanliness_targets.to(self.device)
                integrity_targets = integrity_targets.to(self.device)
                
                cleanliness_out, integrity_out = self.model(data)
                
                cleanliness_loss = self.cleanliness_criterion(
                    cleanliness_out, cleanliness_targets
                )
                integrity_loss = self.integrity_criterion(
                    integrity_out, integrity_targets
                )
                
                total_batch_loss = 0.4 * cleanliness_loss + 0.6 * integrity_loss
                total_loss += total_batch_loss.item()
                
                _, pred_cleanliness = torch.max(cleanliness_out, 1)
                _, pred_integrity = torch.max(integrity_out, 1)
                
                correct_cleanliness += (pred_cleanliness == cleanliness_targets).sum().item()
                correct_integrity += (pred_integrity == integrity_targets).sum().item()
                total_samples += data.size(0)
                
                # Сохраняем предсказания для детального анализа
                all_cleanliness_preds.extend(pred_cleanliness.cpu().numpy())
                all_integrity_preds.extend(pred_integrity.cpu().numpy())
                all_cleanliness_targets.extend(cleanliness_targets.cpu().numpy())
                all_integrity_targets.extend(integrity_targets.cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        cleanliness_acc = 100. * correct_cleanliness / total_samples
        integrity_acc = 100. * correct_integrity / total_samples
        overall_acc = (cleanliness_acc + integrity_acc) / 2
        
        return (avg_loss, cleanliness_acc, integrity_acc, overall_acc,
                all_cleanliness_preds, all_integrity_preds,
                all_cleanliness_targets, all_integrity_targets)
    
    def train(self):
        """Основной цикл обучения."""
        print("🚀 Начинаем продвинутое обучение модели")
        print("="*60)
        
        for epoch in range(self.num_epochs):
            start_time = time.time()
            
            print(f"\nЭпоха {epoch+1}/{self.num_epochs}")
            print("-" * 40)
            
            # Обучение
            train_loss, train_clean_acc, train_int_acc = self.train_epoch()
            
            # Валидация
            (val_loss, val_clean_acc, val_int_acc, val_overall_acc,
             _, _, _, _) = self.validate()
            
            # Обновление планировщика
            self.scheduler.step(val_overall_acc)
            
            # Сохранение метрик
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_overall_acc)
            
            epoch_time = time.time() - start_time
            
            print(f"Время эпохи: {epoch_time:.2f}с")
            print(f"Потери - Обучение: {train_loss:.4f}, Валидация: {val_loss:.4f}")
            print(f"Точность чистоты - Обучение: {train_clean_acc:.2f}%, Валидация: {val_clean_acc:.2f}%")
            print(f"Точность целостности - Обучение: {train_int_acc:.2f}%, Валидация: {val_int_acc:.2f}%")
            print(f"Общая точность: {val_overall_acc:.2f}%")
            
            # Early stopping и сохранение лучшей модели
            if val_overall_acc > self.best_val_acc:
                self.best_val_acc = val_overall_acc
                self.epochs_without_improvement = 0
                
                # Сохраняем лучшую модель
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'best_val_acc': self.best_val_acc,
                    'train_losses': self.train_losses,
                    'val_losses': self.val_losses,
                    'val_accuracies': self.val_accuracies
                }, 'models/best_advanced_model.pth')
                
                print(f"✅ Сохранена лучшая модель (точность: {val_overall_acc:.2f}%)")
            else:
                self.epochs_without_improvement += 1
            
            # Early stopping
            if self.epochs_without_improvement >= self.patience:
                print(f"\n⏹️ Early stopping после {epoch+1} эпох")
                print(f"Лучшая точность: {self.best_val_acc:.2f}%")
                break
        
        print(f"\n🎉 Обучение завершено!")
        print(f"Лучшая общая точность: {self.best_val_acc:.2f}%")
        
        return self.best_val_acc

def setup_advanced_data_loaders():
    """Настройка продвинутых загрузчиков данных."""
    
    # Проверяем наличие реальных данных
    real_data_path = Path("data/real_datasets")
    if real_data_path.exists():
        train_path = real_data_path / "train"
        val_path = real_data_path / "valid"
        print("✅ Используем реальные данные")
    else:
        # Используем синтетические данные как fallback
        train_path = Path("data")
        val_path = Path("data")
        print("⚠️ Используем синтетические данные (рекомендуется загрузить реальные)")
    
    # Трансформации
    train_transform = AdvancedDataAugmentation.get_train_transforms()
    val_transform = AdvancedDataAugmentation.get_val_transforms()
    
    # Датасеты
    if real_data_path.exists():
        train_dataset = datasets.ImageFolder(train_path, transform=train_transform)
        val_dataset = datasets.ImageFolder(val_path, transform=val_transform)
    else:
        # Для синтетических данных используем все данные
        full_dataset = datasets.ImageFolder(train_path, transform=train_transform)
        
        # Разделяем на train/val
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
        # Применяем валидационные трансформации к валидационному набору
        val_dataset.dataset.transform = val_transform
    
    # Взвешенная выборка для балансировки классов
    if hasattr(train_dataset, 'targets'):
        class_counts = Counter(train_dataset.targets)
        class_weights = {cls: 1.0/count for cls, count in class_counts.items()}
        sample_weights = [class_weights[target] for target in train_dataset.targets]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights))
        shuffle = False
    else:
        sampler = None
        shuffle = True
    
    # Загрузчики данных
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(32, len(train_dataset)),  # Адаптивный размер батча
        shuffle=shuffle,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=min(32, len(val_dataset)),
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, val_loader

def main():
    """Основная функция для запуска продвинутого обучения."""
    
    print("🚗 AiCAR - Продвинутое обучение для максимальной точности")
    print("="*70)
    
    # Настройка устройства
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Устройство: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Память GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Создаем папку для моделей
    Path("models").mkdir(exist_ok=True)
    
    # Загрузка данных
    print("\n📊 Настройка данных...")
    train_loader, val_loader = setup_advanced_data_loaders()
    
    print(f"Размер обучающего набора: {len(train_loader.dataset)}")
    print(f"Размер валидационного набора: {len(val_loader.dataset)}")
    print(f"Количество батчей - Обучение: {len(train_loader)}, Валидация: {len(val_loader)}")
    
    # Создание продвинутой модели
    print("\n🧠 Создание продвинутой модели...")
    model = AdvancedMultiTaskResNet(
        num_cleanliness_classes=2,
        num_integrity_classes=2,
        dropout_rate=0.3
    ).to(device)
    
    # Подсчет параметров
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Общее количество параметров: {total_params:,}")
    print(f"Обучаемые параметры: {trainable_params:,}")
    
    # Создание тренера
    trainer = AdvancedTrainer(
        model=model,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=100,
        patience=20
    )
    
    # Запуск обучения
    print("\n🚀 Запуск обучения...")
    best_accuracy = trainer.train()
    
    print(f"\n🎯 РЕЗУЛЬТАТЫ:")
    print(f"Лучшая достигнутая точность: {best_accuracy:.2f}%")
    print(f"Модель сохранена в: models/best_advanced_model.pth")
    
    # Рекомендации
    print(f"\n💡 РЕКОМЕНДАЦИИ:")
    if best_accuracy < 70:
        print("⚠️ Низкая точность. Рекомендации:")
        print("  • Загрузите больше реальных данных")
        print("  • Увеличьте количество эпох")
        print("  • Попробуйте другую архитектуру")
    elif best_accuracy < 85:
        print("📈 Хорошая точность. Для улучшения:")
        print("  • Добавьте больше аугментации")
        print("  • Настройте гиперпараметры")
        print("  • Используйте ансамбль моделей")
    else:
        print("🎉 Отличная точность! Модель готова к использованию.")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    main()