#!/usr/bin/env python3
"""
Ультимативная модель для максимально точного распознавания состояния автомобилей.
Включает Vision Transformer, EfficientNet, attention механизмы и ensemble подходы.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm
import numpy as np
from typing import Tuple, Dict, List, Optional
import math
import random
from torchvision import transforms

class ContrastiveLearningHead(nn.Module):
    """Self-Supervised Learning головка для контрастивного обучения."""
    
    def __init__(self, input_dim, projection_dim=256, temperature=0.1):
        super(ContrastiveLearningHead, self).__init__()
        self.temperature = temperature
        
        # Projection head для контрастивного обучения
        self.projection = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(inplace=True),
            nn.Linear(input_dim, projection_dim)
        )
        
    def forward(self, features):
        """Применяет projection head к признакам."""
        return F.normalize(self.projection(features), dim=1)
    
    def contrastive_loss(self, z1, z2):
        """Вычисляет контрастивную потерю между двумя наборами признаков."""
        batch_size = z1.shape[0]
        
        # Объединяем признаки
        z = torch.cat([z1, z2], dim=0)  # [2*batch_size, projection_dim]
        
        # Вычисляем матрицу сходства
        sim_matrix = torch.mm(z, z.t()) / self.temperature  # [2*batch_size, 2*batch_size]
        
        # Создаем маски для позитивных пар
        mask = torch.eye(batch_size, dtype=torch.bool, device=z.device)
        positive_mask = torch.cat([torch.cat([mask, mask], dim=1),
                                  torch.cat([mask, mask], dim=1)], dim=0)
        
        # Исключаем диагональные элементы
        sim_matrix = sim_matrix.masked_fill(torch.eye(2*batch_size, dtype=torch.bool, device=z.device), float('-inf'))
        
        # Вычисляем потерю
        exp_sim = torch.exp(sim_matrix)
        sum_exp_sim = exp_sim.sum(dim=1, keepdim=True)
        
        # Позитивные пары
        pos_sim = exp_sim.masked_select(positive_mask).view(2*batch_size, -1)
        
        # Контрастивная потеря
        loss = -torch.log(pos_sim.sum(dim=1) / sum_exp_sim.squeeze())
        return loss.mean()

class KnowledgeDistillationLoss(nn.Module):
    """Knowledge Distillation потеря для передачи знаний от учителя к ученику."""
    
    def __init__(self, temperature=4.0, alpha=0.7):
        super(KnowledgeDistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
        self.ce_loss = nn.CrossEntropyLoss()
        
    def forward(self, student_logits, teacher_logits, targets):
        """Вычисляет KD потерю."""
        # Soft targets от учителя
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)
        student_log_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        
        # KL divergence потеря
        kd_loss = self.kl_div(student_log_probs, teacher_probs) * (self.temperature ** 2)
        
        # Hard targets потеря
        ce_loss = self.ce_loss(student_logits, targets)
        
        # Комбинированная потеря
        total_loss = self.alpha * kd_loss + (1 - self.alpha) * ce_loss
        
        return total_loss, kd_loss, ce_loss

class TeacherStudentWrapper(nn.Module):
    """Обертка для Knowledge Distillation между учителем и учеником."""
    
    def __init__(self, teacher_model, student_model, temperature=4.0, alpha=0.7):
        super(TeacherStudentWrapper, self).__init__()
        self.teacher = teacher_model
        self.student = student_model
        self.kd_loss = KnowledgeDistillationLoss(temperature, alpha)
        
        # Замораживаем учителя
        for param in self.teacher.parameters():
            param.requires_grad = False
        self.teacher.eval()
        
    def forward(self, x, targets=None, return_teacher_outputs=False):
        """Forward pass для KD обучения."""
        # Получаем предсказания ученика
        student_outputs = self.student(x)
        
        # Получаем предсказания учителя
        with torch.no_grad():
            teacher_outputs = self.teacher(x)
        
        if targets is not None:
            # Вычисляем KD потери для каждой задачи
            clean_loss, clean_kd, clean_ce = self.kd_loss(
                student_outputs['cleanliness'], 
                teacher_outputs['cleanliness'], 
                targets['cleanliness']
            )
            
            int_loss, int_kd, int_ce = self.kd_loss(
                student_outputs['integrity'], 
                teacher_outputs['integrity'], 
                targets['integrity']
            )
            
            total_loss = clean_loss + int_loss
            
            loss_dict = {
                'total_loss': total_loss,
                'cleanliness_loss': clean_loss,
                'integrity_loss': int_loss,
                'cleanliness_kd': clean_kd,
                'integrity_kd': int_kd,
                'cleanliness_ce': clean_ce,
                'integrity_ce': int_ce
            }
            
            if return_teacher_outputs:
                return student_outputs, teacher_outputs, loss_dict
            else:
                return student_outputs, loss_dict
        
        if return_teacher_outputs:
            return student_outputs, teacher_outputs
        else:
            return student_outputs

class TestTimeAugmentation(nn.Module):
    """Test-Time Augmentation для повышения точности инференса."""
    
    def __init__(self, model, num_augmentations=8, use_horizontal_flip=True, 
                 use_rotation=True, use_scale=True, use_crop=True):
        super(TestTimeAugmentation, self).__init__()
        self.model = model
        self.num_augmentations = num_augmentations
        self.use_horizontal_flip = use_horizontal_flip
        self.use_rotation = use_rotation
        self.use_scale = use_scale
        self.use_crop = use_crop
        
    def _apply_augmentation(self, x, aug_idx):
        """Применяет конкретную аугментацию к изображению."""
        batch_size, channels, height, width = x.shape
        
        # Горизонтальное отражение
        if self.use_horizontal_flip and aug_idx % 2 == 1:
            x = torch.flip(x, dims=[3])
        
        # Поворот
        if self.use_rotation and aug_idx >= 2:
            angle = (aug_idx - 2) * 15  # 0, 15, 30, 45, 60, 75 градусов
            if angle > 0:
                # Простая реализация поворота через affine transform
                theta = torch.tensor([[math.cos(math.radians(angle)), -math.sin(math.radians(angle)), 0],
                                    [math.sin(math.radians(angle)), math.cos(math.radians(angle)), 0]], 
                                   dtype=x.dtype, device=x.device)
                theta = theta.unsqueeze(0).repeat(batch_size, 1, 1)
                grid = F.affine_grid(theta, x.size(), align_corners=False)
                x = F.grid_sample(x, grid, align_corners=False)
        
        # Масштабирование
        if self.use_scale and aug_idx >= 4:
            scale_factor = 1.0 + (aug_idx - 4) * 0.05  # 1.0, 1.05, 1.1, 1.15
            if scale_factor != 1.0:
                new_size = int(height * scale_factor)
                x = F.interpolate(x, size=(new_size, new_size), mode='bilinear', align_corners=False)
                # Центральный crop обратно к исходному размеру
                if new_size > height:
                    start = (new_size - height) // 2
                    x = x[:, :, start:start+height, start:start+width]
                else:
                    # Padding если уменьшили
                    pad = (height - new_size) // 2
                    x = F.pad(x, (pad, pad, pad, pad))
        
        return x
    
    def _reverse_augmentation(self, predictions, aug_idx):
        """Обращает аугментацию для предсказаний (если необходимо)."""
        # Для классификации обычно не требуется обращение
        return predictions
    
    def forward(self, x):
        """Применяет TTA и усредняет результаты."""
        self.model.eval()
        
        all_predictions = []
        
        with torch.no_grad():
            for aug_idx in range(self.num_augmentations):
                # Применяем аугментацию
                augmented_x = self._apply_augmentation(x.clone(), aug_idx)
                
                # Получаем предсказания
                predictions = self.model(augmented_x)
                
                # Обращаем аугментацию (если нужно)
                predictions = self._reverse_augmentation(predictions, aug_idx)
                
                all_predictions.append(predictions)
        
        # Усредняем предсказания
        avg_predictions = {}
        for key in all_predictions[0].keys():
            if isinstance(all_predictions[0][key], torch.Tensor):
                stacked = torch.stack([pred[key] for pred in all_predictions])
                avg_predictions[key] = stacked.mean(dim=0)
            else:
                avg_predictions[key] = all_predictions[0][key]
        
        return avg_predictions
    
    def predict_with_tta(self, x, return_individual=False):
        """Предсказание с TTA и дополнительной статистикой."""
        self.model.eval()
        
        all_predictions = []
        
        with torch.no_grad():
            for aug_idx in range(self.num_augmentations):
                augmented_x = self._apply_augmentation(x.clone(), aug_idx)
                predictions = self.model(augmented_x)
                all_predictions.append(predictions)
        
        # Вычисляем статистики
        cleanliness_logits = torch.stack([pred['cleanliness'] for pred in all_predictions])
        integrity_logits = torch.stack([pred['integrity'] for pred in all_predictions])
        
        # Средние предсказания
        avg_clean_logits = cleanliness_logits.mean(dim=0)
        avg_int_logits = integrity_logits.mean(dim=0)
        
        # Стандартные отклонения (мера неопределенности)
        clean_std = cleanliness_logits.std(dim=0)
        int_std = integrity_logits.std(dim=0)
        
        # Вероятности
        clean_probs = F.softmax(avg_clean_logits, dim=1)
        int_probs = F.softmax(avg_int_logits, dim=1)
        
        # Предсказания
        clean_pred = torch.argmax(clean_probs, dim=1)
        int_pred = torch.argmax(int_probs, dim=1)
        
        # Уверенность
        clean_confidence = torch.max(clean_probs, dim=1)[0]
        int_confidence = torch.max(int_probs, dim=1)[0]
        
        result = {
            'cleanliness_prediction': clean_pred,
            'integrity_prediction': int_pred,
            'cleanliness_confidence': clean_confidence,
            'integrity_confidence': int_confidence,
            'cleanliness_probabilities': clean_probs,
            'integrity_probabilities': int_probs,
            'cleanliness_uncertainty': clean_std.mean(dim=1),
            'integrity_uncertainty': int_std.mean(dim=1)
        }
        
        if return_individual:
            result['individual_predictions'] = all_predictions
        
        return result

class FocalLoss(nn.Module):
    """Focal Loss для борьбы с дисбалансом классов"""
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class LabelSmoothingLoss(nn.Module):
    """Label Smoothing для регуляризации"""
    def __init__(self, num_classes, smoothing=0.1):
        super(LabelSmoothingLoss, self).__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        
    def forward(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=1)
        targets_one_hot = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1)
        targets_smooth = targets_one_hot * (1 - self.smoothing) + self.smoothing / self.num_classes
        loss = -(targets_smooth * log_probs).sum(dim=1).mean()
        return loss

class ProgressiveResizing:
    """Progressive Resizing для постепенного увеличения размера изображений"""
    def __init__(self, start_size=128, end_size=224, num_epochs=100):
        self.start_size = start_size
        self.end_size = end_size
        self.num_epochs = num_epochs
        
    def get_size_for_epoch(self, epoch):
        """Получить размер изображения для текущей эпохи"""
        if epoch >= self.num_epochs:
            return self.end_size
        
        progress = epoch / self.num_epochs
        # Экспоненциальное увеличение размера
        size_diff = self.end_size - self.start_size
        current_size = self.start_size + int(size_diff * (progress ** 0.5))
        
        # Убеждаемся, что размер кратен 32 для лучшей совместимости
        current_size = ((current_size + 31) // 32) * 32
        return min(current_size, self.end_size)
    
    def create_transform(self, epoch, is_training=True):
        """Создать трансформации для текущего размера"""
        size = self.get_size_for_epoch(epoch)
        
        if is_training:
            return transforms.Compose([
                transforms.Resize((size, size)),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            return transforms.Compose([
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

class MixupCutmixAugmentation:
    """Mixup и CutMix аугментации для улучшения генерализации"""
    def __init__(self, mixup_alpha=0.2, cutmix_alpha=1.0, prob=0.5):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        
    def mixup_data(self, x, y, alpha=1.0):
        """Применить Mixup аугментацию"""
        if alpha > 0:
            lam = torch.distributions.Beta(alpha, alpha).sample()
        else:
            lam = 1
            
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)
        
        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam
    
    def cutmix_data(self, x, y, alpha=1.0):
        """Применить CutMix аугментацию"""
        if alpha > 0:
            lam = torch.distributions.Beta(alpha, alpha).sample()
        else:
            lam = 1
            
        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)
        
        # Получить координаты для вырезания
        W = x.size(3)
        H = x.size(2)
        cut_rat = torch.sqrt(1. - lam)
        cut_w = (W * cut_rat).int()
        cut_h = (H * cut_rat).int()
        
        # Случайные координаты центра
        cx = torch.randint(W, (1,))
        cy = torch.randint(H, (1,))
        
        bbx1 = torch.clamp(cx - cut_w // 2, 0, W)
        bby1 = torch.clamp(cy - cut_h // 2, 0, H)
        bbx2 = torch.clamp(cx + cut_w // 2, 0, W)
        bby2 = torch.clamp(cy + cut_h // 2, 0, H)
        
        x[:, :, bby1:bby2, bbx1:bbx2] = x[index, :, bby1:bby2, bbx1:bbx2]
        
        # Пересчитать lambda
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        y_a, y_b = y, y[index]
        return x, y_a, y_b, lam
    
    def __call__(self, x, y):
        """Применить случайную аугментацию"""
        if torch.rand(1) < self.prob:
            if torch.rand(1) < 0.5:
                return self.mixup_data(x, y, self.mixup_alpha)
            else:
                return self.cutmix_data(x, y, self.cutmix_alpha)
        return x, y, y, 1.0
    
    def mixup_criterion(self, criterion, pred, y_a, y_b, lam):
        """Вычислить loss для смешанных данных"""
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

class SimCLRAugmentation(nn.Module):
    """Аугментации для SimCLR в пространстве признаков."""
    
    def __init__(self, feature_dim):
        super(SimCLRAugmentation, self).__init__()
        self.feature_dim = feature_dim
        
    def forward(self, features):
        """Применяет случайные аугментации к признакам."""
        if not self.training:
            return features
            
        batch_size = features.shape[0]
        
        # Случайное масштабирование
        scale = torch.rand(batch_size, 1, device=features.device) * 0.4 + 0.8  # [0.8, 1.2]
        features_scaled = features * scale
        
        # Случайный шум
        noise = torch.randn_like(features) * 0.1
        features_noisy = features_scaled + noise
        
        # Случайное обнуление части признаков (dropout)
        dropout_mask = torch.rand_like(features) > 0.1
        features_dropped = features_noisy * dropout_mask.float()
        
        return features_dropped

class MultiScaleAttention(nn.Module):
    """Мультимасштабный механизм внимания для анализа различных деталей."""
    
    def __init__(self, in_channels, scales=[1, 2, 4]):
        super(MultiScaleAttention, self).__init__()
        self.scales = scales
        self.attentions = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(scale),
                nn.Conv2d(in_channels, in_channels // 4, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels // 4, in_channels, 1),
                nn.Sigmoid()
            ) for scale in scales
        ])
        
    def forward(self, x):
        b, c, h, w = x.size()
        attention_maps = []
        
        for attention in self.attentions:
            att_map = attention(x)
            if att_map.size() != x.size():
                att_map = F.interpolate(att_map, size=(h, w), mode='bilinear', align_corners=False)
            attention_maps.append(att_map)
        
        # Комбинируем attention карты
        combined_attention = torch.stack(attention_maps, dim=0).mean(dim=0)
        return x * combined_attention

class DamageDetectionModule(nn.Module):
    """Специализированный модуль для детекции повреждений."""
    
    def __init__(self, in_channels):
        super(DamageDetectionModule, self).__init__()
        
        # Edge detection для выявления царапин и вмятин
        self.edge_conv = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels)
        
        # Texture analysis для анализа поверхности
        self.texture_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 2, 3, padding=1),
            nn.BatchNorm2d(in_channels * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels * 2, in_channels, 1)
        )
        
        # Attention для фокусировки на поврежденных областях
        self.damage_attention = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Edge detection
        edges = self.edge_conv(x)
        
        # Texture analysis
        texture = self.texture_conv(x)
        
        # Combine features
        combined = torch.cat([edges, texture], dim=1)
        
        # Generate attention map
        attention = self.damage_attention(combined)
        
        return x * attention, attention

class DirtDetectionModule(nn.Module):
    """Специализированный модуль для детекции загрязнений."""
    
    def __init__(self, in_channels):
        super(DirtDetectionModule, self).__init__()
        
        # Color analysis для анализа цветовых изменений
        self.color_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 5, padding=2),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # Pattern analysis для анализа паттернов грязи
        self.pattern_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 7, padding=3),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # Dirt attention
        self.dirt_attention = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # Color analysis
        color_features = self.color_conv(x)
        
        # Pattern analysis
        pattern_features = self.pattern_conv(x)
        
        # Combine features
        combined = torch.cat([color_features, pattern_features], dim=1)
        
        # Generate attention map
        attention = self.dirt_attention(combined)
        
        return x * attention, attention

class VisionTransformerBlock(nn.Module):
    """Vision Transformer блок для глобального понимания изображения."""
    
    def __init__(self, dim, num_heads=8, mlp_ratio=4., dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        # Self-attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # MLP
        x = x + self.mlp(self.norm2(x))
        return x

class UltimateCarStateModel(nn.Module):
    """Ультимативная модель для анализа состояния автомобилей."""
    
    def __init__(self, num_cleanliness_classes=2, num_integrity_classes=2, 
                 img_size=224, patch_size=16, embed_dim=768, depth=6, num_heads=12,
                 use_ssl=True, ssl_projection_dim=256, backbone='efficientnet'):
        super(UltimateCarStateModel, self).__init__()
        
        self.use_ssl = use_ssl
        self.backbone_type = backbone
        
        # Выбор backbone архитектуры
        if backbone == 'efficientnet':
            self.backbone = timm.create_model('efficientnet_b4', pretrained=True, features_only=True)
        elif backbone == 'convnext':
            self.backbone = timm.create_model('convnext_base', pretrained=True, features_only=True)
        elif backbone == 'convnext_large':
            self.backbone = timm.create_model('convnext_large', pretrained=True, features_only=True)
        elif backbone == 'swin':
            self.backbone = timm.create_model('swin_base_patch4_window7_224', pretrained=True, features_only=True)
        else:
            raise ValueError(f"Неподдерживаемый backbone: {backbone}")
        
        # Получаем размеры признаков из выбранного backbone
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, img_size, img_size)
            features = self.backbone(dummy_input)
            self.feature_sizes = [f.shape[1] for f in features]
        
        # Multi-scale attention для каждого уровня признаков
        self.multi_scale_attentions = nn.ModuleList([
            MultiScaleAttention(size) for size in self.feature_sizes
        ])
        
        # Специализированные модули детекции
        self.damage_detectors = nn.ModuleList([
            DamageDetectionModule(size) for size in self.feature_sizes[-3:]  # Последние 3 уровня
        ])
        
        self.dirt_detectors = nn.ModuleList([
            DirtDetectionModule(size) for size in self.feature_sizes[-3:]  # Последние 3 уровня
        ])
        
        # Feature fusion
        total_features = sum(self.feature_sizes[-3:])
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(total_features, embed_dim, 1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        
        # Vision Transformer для глобального понимания
        self.patch_embed = nn.Conv2d(embed_dim, embed_dim, patch_size, patch_size)
        num_patches = (img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        self.transformer_blocks = nn.ModuleList([
            VisionTransformerBlock(embed_dim, num_heads) for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        
        # Task-specific heads с улучшенной архитектурой
        self.cleanliness_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.LayerNorm(embed_dim // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(embed_dim // 4, num_cleanliness_classes)
        )
        
        self.integrity_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.LayerNorm(embed_dim // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(embed_dim // 4, num_integrity_classes)
        )
        
        # Ensemble heads для повышения точности
        self.ensemble_cleanliness = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 4),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(embed_dim // 4, num_cleanliness_classes)
            ) for _ in range(3)
        ])
        
        self.ensemble_integrity = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 4),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(embed_dim // 4, num_integrity_classes)
            ) for _ in range(3)
        ])
        
        # Self-Supervised Learning компоненты
        if self.use_ssl:
            self.ssl_head = ContrastiveLearningHead(embed_dim, ssl_projection_dim)
            self.ssl_augmentation = SimCLRAugmentation(embed_dim)
        
        # Инициализация
        self._init_weights()
        
    def _init_weights(self):
        """Инициализация весов."""
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
                
    def forward(self, x, return_attention_maps=False, ssl_mode=False):
        batch_size = x.shape[0]
        
        # Извлечение признаков через выбранный backbone
        features = self.backbone(x)
        
        # Применяем multi-scale attention
        attended_features = []
        for i, (feat, attention) in enumerate(zip(features, self.multi_scale_attentions)):
            attended_feat = attention(feat)
            attended_features.append(attended_feat)
        
        # Специализированная детекция на последних уровнях
        damage_features = []
        dirt_features = []
        attention_maps = {'damage': [], 'dirt': []}
        
        for i, (feat, damage_det, dirt_det) in enumerate(zip(attended_features[-3:], 
                                                              self.damage_detectors, 
                                                              self.dirt_detectors)):
            damage_feat, damage_att = damage_det(feat)
            dirt_feat, dirt_att = dirt_det(feat)
            
            damage_features.append(damage_feat)
            dirt_features.append(dirt_feat)
            
            if return_attention_maps:
                attention_maps['damage'].append(damage_att)
                attention_maps['dirt'].append(dirt_att)
        
        # Объединяем признаки
        combined_features = torch.cat(damage_features + dirt_features, dim=1)
        
        # Feature fusion
        fused_features = self.feature_fusion(combined_features)
        
        # Подготовка для Vision Transformer
        # Разбиваем на патчи
        patches = self.patch_embed(fused_features)  # [B, embed_dim, H/patch_size, W/patch_size]
        patches = patches.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        
        # Добавляем cls token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x_vit = torch.cat([cls_tokens, patches], dim=1)
        
        # Добавляем позиционное кодирование
        x_vit = x_vit + self.pos_embed
        
        # Применяем Transformer блоки
        for block in self.transformer_blocks:
            x_vit = block(x_vit)
        
        x_vit = self.norm(x_vit)
        
        # Используем cls token для классификации
        cls_features = x_vit[:, 0]
        
        # Self-Supervised Learning режим
        if ssl_mode and self.use_ssl:
            # Применяем аугментации к признакам
            augmented_features = self.ssl_augmentation(cls_features)
            
            # Получаем проекции для контрастивного обучения
            ssl_projection = self.ssl_head(cls_features)
            ssl_projection_aug = self.ssl_head(augmented_features)
            
            return {
                'ssl_projection': ssl_projection,
                'ssl_projection_aug': ssl_projection_aug,
                'features': cls_features
            }
        
        # Основные предсказания
        cleanliness_out = self.cleanliness_head(cls_features)
        integrity_out = self.integrity_head(cls_features)
        
        # Ensemble предсказания
        if self.training:
            ensemble_clean_outs = [head(cls_features) for head in self.ensemble_cleanliness]
            ensemble_int_outs = [head(cls_features) for head in self.ensemble_integrity]
            
            # Усредняем ensemble предсказания
            ensemble_clean_avg = torch.stack(ensemble_clean_outs).mean(dim=0)
            ensemble_int_avg = torch.stack(ensemble_int_outs).mean(dim=0)
            
            # Комбинируем с основными предсказаниями
            cleanliness_out = 0.7 * cleanliness_out + 0.3 * ensemble_clean_avg
            integrity_out = 0.7 * integrity_out + 0.3 * ensemble_int_avg
        
        if return_attention_maps:
            return {
                'cleanliness': cleanliness_out,
                'integrity': integrity_out,
                'attention_maps': attention_maps,
                'features': cls_features
            }
        
        return {'cleanliness': cleanliness_out, 'integrity': integrity_out}
    
    def predict_with_confidence(self, x):
        """Предсказание с оценкой уверенности."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            
            cleanliness_out = outputs['cleanliness']
            integrity_out = outputs['integrity']
            
            # Применяем softmax для получения вероятностей
            clean_probs = F.softmax(cleanliness_out, dim=1)
            int_probs = F.softmax(integrity_out, dim=1)
            
            # Вычисляем уверенность
            clean_confidence = torch.max(clean_probs, dim=1)[0]
            int_confidence = torch.max(int_probs, dim=1)[0]
            
            # Получаем предсказания
            clean_pred = torch.argmax(clean_probs, dim=1)
            int_pred = torch.argmax(int_probs, dim=1)
            
            return {
                'cleanliness_prediction': clean_pred,
                'integrity_prediction': int_pred,
                'cleanliness_confidence': clean_confidence,
                'integrity_confidence': int_confidence,
                'cleanliness_probabilities': clean_probs,
                'integrity_probabilities': int_probs
            }

def create_ultimate_model(num_cleanliness_classes=2, num_integrity_classes=2, backbone='efficientnet'):
    """
    Создает экземпляр улучшенной модели для определения состояния автомобиля
    
    Args:
        num_cleanliness_classes: количество классов чистоты
        num_integrity_classes: количество классов целостности  
        backbone: тип backbone ('efficientnet', 'convnext', 'convnext_large', 'swin')
    """
    return UltimateCarStateModel(
        num_cleanliness_classes=num_cleanliness_classes,
        num_integrity_classes=num_integrity_classes,
        backbone=backbone
    )

if __name__ == "__main__":
    # Тест модели
    model = create_ultimate_model()
    x = torch.randn(2, 3, 224, 224)
    
    print("Testing Ultimate Car State Model...")
    outputs = model(x)
    print(f"Cleanliness output shape: {outputs['cleanliness'].shape}")
    print(f"Integrity output shape: {outputs['integrity'].shape}")
    
    # Тест с attention maps
    outputs_with_att = model(x, return_attention_maps=True)
    print(f"Number of damage attention maps: {len(outputs_with_att['attention_maps']['damage'])}")
    print(f"Number of dirt attention maps: {len(outputs_with_att['attention_maps']['dirt'])}")
    
    print("Model test completed successfully!")