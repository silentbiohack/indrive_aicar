#!/usr/bin/env python3
"""
Улучшенный тренировочный скрипт для ультимативной модели определения состояния автомобиля
Использует все современные техники: SSL, Knowledge Distillation, TTA, Progressive Resizing,
Focal Loss, Mixup/CutMix и различные backbone архитектуры
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from tqdm import tqdm
import wandb
import argparse
from PIL import Image
import json
from datetime import datetime

# Импорт нашей модели
from src.ultimate_model import (
    UltimateCarStateModel, 
    create_ultimate_model,
    FocalLoss,
    LabelSmoothingLoss,
    ProgressiveResizing,
    MixupCutmixAugmentation,
    TestTimeAugmentation,
    TeacherStudentWrapper
)

class CarStateDataset(Dataset):
    """Датасет для загрузки изображений автомобилей"""
    def __init__(self, data_dir, transform=None, cleanliness_labels=None, integrity_labels=None):
        self.data_dir = data_dir
        self.transform = transform
        self.images = []
        self.cleanliness_labels = []
        self.integrity_labels = []
        
        # Загрузка данных (предполагается структура папок)
        for class_name in os.listdir(data_dir):
            class_path = os.path.join(data_dir, class_name)
            if os.path.isdir(class_path):
                for img_name in os.listdir(class_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.images.append(os.path.join(class_path, img_name))
                        # Простая логика для меток (нужно адаптировать под ваши данные)
                        clean_label = 1 if 'clean' in class_name.lower() else 0
                        intact_label = 1 if 'intact' in class_name.lower() else 0
                        self.cleanliness_labels.append(clean_label)
                        self.integrity_labels.append(intact_label)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, self.cleanliness_labels[idx], self.integrity_labels[idx]

class EnhancedTrainer:
    """Улучшенный тренер с поддержкой всех современных техник"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Инициализация модели
        self.model = create_ultimate_model(
            num_cleanliness_classes=config['num_cleanliness_classes'],
            num_integrity_classes=config['num_integrity_classes'],
            backbone=config['backbone']
        ).to(self.device)
        
        # Progressive Resizing
        self.progressive_resize = ProgressiveResizing(
            start_size=config['start_size'],
            end_size=config['end_size'],
            num_epochs=config['num_epochs']
        )
        
        # Mixup/CutMix аугментации
        self.mixup_cutmix = MixupCutmixAugmentation(
            mixup_alpha=config['mixup_alpha'],
            cutmix_alpha=config['cutmix_alpha'],
            prob=config['augment_prob']
        )
        
        # Test-Time Augmentation
        self.tta = TestTimeAugmentation(num_augmentations=config['tta_num_aug'])
        
        # Loss функции
        if config['loss_type'] == 'focal':
            self.criterion_clean = FocalLoss(alpha=config['focal_alpha'], gamma=config['focal_gamma'])
            self.criterion_intact = FocalLoss(alpha=config['focal_alpha'], gamma=config['focal_gamma'])
        elif config['loss_type'] == 'label_smoothing':
            self.criterion_clean = LabelSmoothingLoss(config['num_cleanliness_classes'], config['smoothing'])
            self.criterion_intact = LabelSmoothingLoss(config['num_integrity_classes'], config['smoothing'])
        else:
            self.criterion_clean = nn.CrossEntropyLoss()
            self.criterion_intact = nn.CrossEntropyLoss()
        
        # Оптимизатор
        if config['optimizer'] == 'adamw':
            self.optimizer = optim.AdamW(self.model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
        elif config['optimizer'] == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=config['lr'], momentum=0.9, weight_decay=config['weight_decay'])
        else:
            self.optimizer = optim.Adam(self.model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
        
        # Планировщик обучения
        if config['scheduler'] == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config['num_epochs'])
        elif config['scheduler'] == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=config['step_size'], gamma=0.1)
        else:
            self.scheduler = None
        
        # Метрики
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
        # Wandb логирование
        if config['use_wandb']:
            wandb.init(project="car-state-ultimate", config=config)
    
    def train_epoch(self, train_loader, epoch):
        """Тренировка одной эпохи"""
        self.model.train()
        total_loss = 0
        correct_clean = 0
        correct_intact = 0
        total_samples = 0
        
        # Обновляем трансформации для Progressive Resizing
        current_transform = self.progressive_resize.create_transform(epoch, is_training=True)
        train_loader.dataset.transform = current_transform
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.config["num_epochs"]}')
        
        for batch_idx, (data, clean_targets, intact_targets) in enumerate(pbar):
            data = data.to(self.device)
            clean_targets = clean_targets.to(self.device)
            intact_targets = intact_targets.to(self.device)
            
            # Применяем Mixup/CutMix
            if self.config['use_mixup_cutmix']:
                data, clean_a, clean_b, lam_clean = self.mixup_cutmix(data, clean_targets)
                data, intact_a, intact_b, lam_intact = self.mixup_cutmix(data, intact_targets)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            if self.config['use_ssl'] and epoch < self.config['ssl_epochs']:
                outputs = self.model(data, ssl_mode=True)
                ssl_loss = outputs['ssl_loss']
                clean_pred = outputs['cleanliness_pred']
                intact_pred = outputs['integrity_pred']
            else:
                outputs = self.model(data)
                ssl_loss = 0
                clean_pred = outputs['cleanliness_pred']
                intact_pred = outputs['integrity_pred']
            
            # Вычисляем loss
            if self.config['use_mixup_cutmix']:
                clean_loss = self.mixup_cutmix.mixup_criterion(
                    self.criterion_clean, clean_pred, clean_a, clean_b, lam_clean
                )
                intact_loss = self.mixup_cutmix.mixup_criterion(
                    self.criterion_intact, intact_pred, intact_a, intact_b, lam_intact
                )
            else:
                clean_loss = self.criterion_clean(clean_pred, clean_targets)
                intact_loss = self.criterion_intact(intact_pred, intact_targets)
            
            total_loss_batch = clean_loss + intact_loss + ssl_loss * self.config['ssl_weight']
            
            # Backward pass
            total_loss_batch.backward()
            
            # Gradient clipping
            if self.config['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
            
            self.optimizer.step()
            
            # Статистика
            total_loss += total_loss_batch.item()
            
            if not self.config['use_mixup_cutmix']:
                _, clean_predicted = torch.max(clean_pred.data, 1)
                _, intact_predicted = torch.max(intact_pred.data, 1)
                correct_clean += (clean_predicted == clean_targets).sum().item()
                correct_intact += (intact_predicted == intact_targets).sum().item()
            
            total_samples += clean_targets.size(0)
            
            # Обновляем прогресс-бар
            pbar.set_postfix({
                'Loss': f'{total_loss_batch.item():.4f}',
                'Clean Acc': f'{100.*correct_clean/total_samples:.2f}%' if not self.config['use_mixup_cutmix'] else 'N/A',
                'Intact Acc': f'{100.*correct_intact/total_samples:.2f}%' if not self.config['use_mixup_cutmix'] else 'N/A'
            })
        
        avg_loss = total_loss / len(train_loader)
        clean_acc = 100. * correct_clean / total_samples if not self.config['use_mixup_cutmix'] else 0
        intact_acc = 100. * correct_intact / total_samples if not self.config['use_mixup_cutmix'] else 0
        
        return avg_loss, clean_acc, intact_acc
    
    def validate(self, val_loader, epoch):
        """Валидация модели"""
        self.model.eval()
        total_loss = 0
        correct_clean = 0
        correct_intact = 0
        total_samples = 0
        
        # Обновляем трансформации для валидации
        current_transform = self.progressive_resize.create_transform(epoch, is_training=False)
        val_loader.dataset.transform = current_transform
        
        with torch.no_grad():
            for data, clean_targets, intact_targets in tqdm(val_loader, desc='Validation'):
                data = data.to(self.device)
                clean_targets = clean_targets.to(self.device)
                intact_targets = intact_targets.to(self.device)
                
                # Forward pass с TTA если включено
                if self.config['use_tta']:
                    outputs = self.tta(self.model, data)
                else:
                    outputs = self.model(data)
                
                clean_pred = outputs['cleanliness_pred']
                intact_pred = outputs['integrity_pred']
                
                # Loss
                clean_loss = self.criterion_clean(clean_pred, clean_targets)
                intact_loss = self.criterion_intact(intact_pred, intact_targets)
                total_loss += (clean_loss + intact_loss).item()
                
                # Accuracy
                _, clean_predicted = torch.max(clean_pred.data, 1)
                _, intact_predicted = torch.max(intact_pred.data, 1)
                correct_clean += (clean_predicted == clean_targets).sum().item()
                correct_intact += (intact_predicted == intact_targets).sum().item()
                total_samples += clean_targets.size(0)
        
        avg_loss = total_loss / len(val_loader)
        clean_acc = 100. * correct_clean / total_samples
        intact_acc = 100. * correct_intact / total_samples
        
        return avg_loss, clean_acc, intact_acc
    
    def train(self, train_loader, val_loader):
        """Основной цикл обучения"""
        best_val_acc = 0
        
        for epoch in range(self.config['num_epochs']):
            # Тренировка
            train_loss, train_clean_acc, train_intact_acc = self.train_epoch(train_loader, epoch)
            
            # Валидация
            val_loss, val_clean_acc, val_intact_acc = self.validate(val_loader, epoch)
            
            # Обновляем планировщик
            if self.scheduler:
                self.scheduler.step()
            
            # Сохраняем метрики
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            avg_train_acc = (train_clean_acc + train_intact_acc) / 2
            avg_val_acc = (val_clean_acc + val_intact_acc) / 2
            self.train_accuracies.append(avg_train_acc)
            self.val_accuracies.append(avg_val_acc)
            
            # Логирование в wandb
            if self.config['use_wandb']:
                wandb.log({
                    'epoch': epoch,
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'train_clean_acc': train_clean_acc,
                    'train_intact_acc': train_intact_acc,
                    'val_clean_acc': val_clean_acc,
                    'val_intact_acc': val_intact_acc,
                    'learning_rate': self.optimizer.param_groups[0]['lr'],
                    'image_size': self.progressive_resize.get_size_for_epoch(epoch)
                })
            
            # Сохраняем лучшую модель
            if avg_val_acc > best_val_acc:
                best_val_acc = avg_val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_val_acc': best_val_acc,
                    'config': self.config
                }, f'best_ultimate_model_{self.config["backbone"]}.pth')
            
            print(f'Epoch {epoch+1}/{self.config["num_epochs"]}:')
            print(f'Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
            print(f'Train Clean Acc: {train_clean_acc:.2f}%, Train Intact Acc: {train_intact_acc:.2f}%')
            print(f'Val Clean Acc: {val_clean_acc:.2f}%, Val Intact Acc: {val_intact_acc:.2f}%')
            print(f'Current Image Size: {self.progressive_resize.get_size_for_epoch(epoch)}')
            print('-' * 60)
    
    def plot_training_history(self):
        """Построить графики обучения"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.val_losses, label='Val Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy
        ax2.plot(self.train_accuracies, label='Train Accuracy')
        ax2.plot(self.val_accuracies, label='Val Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        # Learning Rate
        if self.scheduler:
            lrs = [self.scheduler.get_last_lr()[0] for _ in range(len(self.train_losses))]
            ax3.plot(lrs)
            ax3.set_title('Learning Rate Schedule')
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Learning Rate')
            ax3.grid(True)
        
        # Image Size (Progressive Resizing)
        sizes = [self.progressive_resize.get_size_for_epoch(i) for i in range(len(self.train_losses))]
        ax4.plot(sizes)
        ax4.set_title('Progressive Image Size')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Image Size')
        ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig(f'training_history_{self.config["backbone"]}.png', dpi=300, bbox_inches='tight')
        plt.show()

def get_default_config():
    """Получить конфигурацию по умолчанию"""
    return {
        # Модель
        'backbone': 'efficientnet',  # 'efficientnet', 'convnext', 'convnext_large', 'swin'
        'num_cleanliness_classes': 2,
        'num_integrity_classes': 2,
        
        # Обучение
        'num_epochs': 100,
        'batch_size': 16,
        'lr': 1e-4,
        'weight_decay': 1e-4,
        'optimizer': 'adamw',  # 'adam', 'adamw', 'sgd'
        'scheduler': 'cosine',  # 'cosine', 'step', None
        'step_size': 30,
        'grad_clip': 1.0,
        
        # Progressive Resizing
        'start_size': 128,
        'end_size': 224,
        
        # Loss
        'loss_type': 'focal',  # 'focal', 'label_smoothing', 'ce'
        'focal_alpha': 1.0,
        'focal_gamma': 2.0,
        'smoothing': 0.1,
        
        # Аугментации
        'use_mixup_cutmix': True,
        'mixup_alpha': 0.2,
        'cutmix_alpha': 1.0,
        'augment_prob': 0.5,
        
        # SSL
        'use_ssl': True,
        'ssl_epochs': 20,
        'ssl_weight': 0.1,
        
        # TTA
        'use_tta': True,
        'tta_num_aug': 5,
        
        # Логирование
        'use_wandb': False,
        
        # Данные
        'data_dir': 'data/train',
        'val_data_dir': 'data/val',
        'num_workers': 4
    }

def main():
    parser = argparse.ArgumentParser(description='Тренировка ультимативной модели')
    parser.add_argument('--config', type=str, help='Путь к файлу конфигурации')
    parser.add_argument('--backbone', type=str, default='efficientnet', 
                       choices=['efficientnet', 'convnext', 'convnext_large', 'swin'],
                       help='Тип backbone архитектуры')
    parser.add_argument('--data_dir', type=str, default='data/train', help='Путь к данным для обучения')
    parser.add_argument('--val_data_dir', type=str, default='data/val', help='Путь к данным для валидации')
    parser.add_argument('--epochs', type=int, default=100, help='Количество эпох')
    parser.add_argument('--batch_size', type=int, default=16, help='Размер батча')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--use_wandb', action='store_true', help='Использовать wandb для логирования')
    
    args = parser.parse_args()
    
    # Загружаем конфигурацию
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = get_default_config()
    
    # Обновляем конфигурацию аргументами командной строки
    config.update({
        'backbone': args.backbone,
        'data_dir': args.data_dir,
        'val_data_dir': args.val_data_dir,
        'num_epochs': args.epochs,
        'batch_size': args.batch_size,
        'lr': args.lr,
        'use_wandb': args.use_wandb
    })
    
    print("Конфигурация обучения:")
    for key, value in config.items():
        print(f"{key}: {value}")
    print("-" * 50)
    
    # Создаем датасеты
    initial_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = CarStateDataset(config['data_dir'], transform=initial_transform)
    val_dataset = CarStateDataset(config['val_data_dir'], transform=initial_transform)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'], 
        shuffle=True, 
        num_workers=config['num_workers']
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['batch_size'], 
        shuffle=False, 
        num_workers=config['num_workers']
    )
    
    print(f"Размер тренировочного датасета: {len(train_dataset)}")
    print(f"Размер валидационного датасета: {len(val_dataset)}")
    print(f"Количество батчей для тренировки: {len(train_loader)}")
    print(f"Количество батчей для валидации: {len(val_loader)}")
    
    # Создаем тренер и запускаем обучение
    trainer = EnhancedTrainer(config)
    trainer.train(train_loader, val_loader)
    
    # Строим графики
    trainer.plot_training_history()
    
    print("Обучение завершено!")
    print(f"Лучшая модель сохранена как: best_ultimate_model_{config['backbone']}.pth")

if __name__ == '__main__':
    main()