#!/usr/bin/env python3
"""
Улучшенная архитектура модели для максимальной точности определения.
Включает attention механизмы, feature pyramid и ensemble подходы.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
from typing import Tuple, Dict, List

class SpatialAttention(nn.Module):
    """Модуль пространственного внимания для фокусировки на важных областях."""
    
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avg_out, max_out], dim=1)
        attention = self.conv(attention)
        return x * self.sigmoid(attention)

class ChannelAttention(nn.Module):
    """Модуль канального внимания для выделения важных признаков."""
    
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        b, c, _, _ = x.size()
        
        # Average pooling
        avg_out = self.avg_pool(x).view(b, c)
        avg_out = self.fc(avg_out)
        
        # Max pooling
        max_out = self.max_pool(x).view(b, c)
        max_out = self.fc(max_out)
        
        attention = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attention.expand_as(x)

class CBAM(nn.Module):
    """Convolutional Block Attention Module."""
    
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x

class FeaturePyramidNetwork(nn.Module):
    """Feature Pyramid Network для мультимасштабного извлечения признаков."""
    
    def __init__(self, in_channels_list, out_channels=256):
        super(FeaturePyramidNetwork, self).__init__()
        
        # Lateral connections
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, 1)
            for in_channels in in_channels_list
        ])
        
        # Output convolutions
        self.output_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in in_channels_list
        ])
    
    def forward(self, features):
        # Start from the top level
        result = []
        prev_features = self.lateral_convs[-1](features[-1])
        result.append(self.output_convs[-1](prev_features))
        
        # Process remaining levels
        for i in range(len(features) - 2, -1, -1):
            lateral_features = self.lateral_convs[i](features[i])
            
            # Upsample previous features
            if prev_features.shape[2:] != lateral_features.shape[2:]:
                prev_features = F.interpolate(
                    prev_features, 
                    size=lateral_features.shape[2:], 
                    mode='nearest'
                )
            
            prev_features = lateral_features + prev_features
            result.insert(0, self.output_convs[i](prev_features))
        
        return result

class EnhancedResNetBackbone(nn.Module):
    """Улучшенный ResNet backbone с attention и FPN."""
    
    def __init__(self, pretrained=True):
        super(EnhancedResNetBackbone, self).__init__()
        
        # Загружаем предобученную ResNet50
        resnet = models.resnet50(pretrained=pretrained)
        
        # Извлекаем слои
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1  # 256 channels
        self.layer2 = resnet.layer2  # 512 channels
        self.layer3 = resnet.layer3  # 1024 channels
        self.layer4 = resnet.layer4  # 2048 channels
        
        # Добавляем CBAM к каждому слою
        self.cbam1 = CBAM(256)
        self.cbam2 = CBAM(512)
        self.cbam3 = CBAM(1024)
        self.cbam4 = CBAM(2048)
        
        # Feature Pyramid Network
        self.fpn = FeaturePyramidNetwork([256, 512, 1024, 2048], 256)
        
        # Global average pooling для каждого уровня FPN
        self.global_pools = nn.ModuleList([
            nn.AdaptiveAvgPool2d(1) for _ in range(4)
        ])
    
    def forward(self, x):
        # Начальные слои
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # ResNet слои с attention
        c1 = self.cbam1(self.layer1(x))
        c2 = self.cbam2(self.layer2(c1))
        c3 = self.cbam3(self.layer3(c2))
        c4 = self.cbam4(self.layer4(c3))
        
        # Feature Pyramid Network
        fpn_features = self.fpn([c1, c2, c3, c4])
        
        # Global pooling для каждого уровня
        pooled_features = []
        for i, features in enumerate(fpn_features):
            pooled = self.global_pools[i](features)
            pooled_features.append(pooled.flatten(1))
        
        # Конкатенируем все признаки
        combined_features = torch.cat(pooled_features, dim=1)
        
        return combined_features, fpn_features

class CrossTaskAttention(nn.Module):
    """Механизм внимания между задачами для улучшения взаимодействия."""
    
    def __init__(self, feature_dim):
        super(CrossTaskAttention, self).__init__()
        self.feature_dim = feature_dim
        
        # Query, Key, Value проекции
        self.query_proj = nn.Linear(feature_dim, feature_dim)
        self.key_proj = nn.Linear(feature_dim, feature_dim)
        self.value_proj = nn.Linear(feature_dim, feature_dim)
        
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, cleanliness_features, integrity_features):
        # Создаем queries, keys, values
        clean_q = self.query_proj(cleanliness_features)
        clean_k = self.key_proj(cleanliness_features)
        clean_v = self.value_proj(cleanliness_features)
        
        int_q = self.query_proj(integrity_features)
        int_k = self.key_proj(integrity_features)
        int_v = self.value_proj(integrity_features)
        
        # Cross attention: cleanliness attends to integrity
        clean_int_attention = torch.matmul(clean_q.unsqueeze(1), int_k.unsqueeze(2))
        clean_int_attention = self.softmax(clean_int_attention / np.sqrt(self.feature_dim))
        clean_enhanced = cleanliness_features + self.dropout(
            torch.matmul(clean_int_attention, int_v.unsqueeze(1)).squeeze(1)
        )
        
        # Cross attention: integrity attends to cleanliness
        int_clean_attention = torch.matmul(int_q.unsqueeze(1), clean_k.unsqueeze(2))
        int_clean_attention = self.softmax(int_clean_attention / np.sqrt(self.feature_dim))
        int_enhanced = integrity_features + self.dropout(
            torch.matmul(int_clean_attention, clean_v.unsqueeze(1)).squeeze(1)
        )
        
        return clean_enhanced, int_enhanced

class UltimateCarClassifier(nn.Module):
    """Максимально точная модель для классификации автомобилей."""
    
    def __init__(self, num_cleanliness_classes=2, num_integrity_classes=2, 
                 dropout_rate=0.3, use_ensemble=True):
        super(UltimateCarClassifier, self).__init__()
        
        self.use_ensemble = use_ensemble
        
        # Основной backbone
        self.backbone = EnhancedResNetBackbone(pretrained=True)
        
        # Размер объединенных признаков (256 * 4 уровня FPN)
        combined_feature_size = 256 * 4
        
        # Общий feature extractor
        self.shared_features = nn.Sequential(
            nn.Linear(combined_feature_size, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5)
        )
        
        # Специфичные для задач feature extractors
        self.cleanliness_features = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.3)
        )
        
        self.integrity_features = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.3)
        )
        
        # Cross-task attention
        self.cross_attention = CrossTaskAttention(256)
        
        # Классификационные головы
        self.cleanliness_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.2),
            nn.Linear(128, num_cleanliness_classes)
        )
        
        self.integrity_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.2),
            nn.Linear(128, num_integrity_classes)
        )
        
        # Ensemble компоненты (если используется)
        if self.use_ensemble:
            self.ensemble_cleanliness = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(256, 64),
                    nn.ReLU(inplace=True),
                    nn.Linear(64, num_cleanliness_classes)
                ) for _ in range(3)
            ])
            
            self.ensemble_integrity = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(256, 64),
                    nn.ReLU(inplace=True),
                    nn.Linear(64, num_integrity_classes)
                ) for _ in range(3)
            ])
        
        # Инициализация весов
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Инициализация весов для оптимальной сходимости."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x, return_features=False):
        # Извлечение признаков через backbone
        combined_features, fpn_features = self.backbone(x)
        
        # Общие признаки
        shared_feat = self.shared_features(combined_features)
        
        # Специфичные для задач признаки
        clean_feat = self.cleanliness_features(shared_feat)
        int_feat = self.integrity_features(shared_feat)
        
        # Cross-task attention
        clean_enhanced, int_enhanced = self.cross_attention(clean_feat, int_feat)
        
        # Основные предсказания
        cleanliness_out = self.cleanliness_classifier(clean_enhanced)
        integrity_out = self.integrity_classifier(int_enhanced)
        
        # Ensemble предсказания (если используется)
        if self.use_ensemble and self.training:
            ensemble_clean_outs = []
            ensemble_int_outs = []
            
            for ensemble_clean, ensemble_int in zip(self.ensemble_cleanliness, self.ensemble_integrity):
                ensemble_clean_outs.append(ensemble_clean(clean_enhanced))
                ensemble_int_outs.append(ensemble_int(int_enhanced))
            
            # Усредняем ensemble предсказания
            ensemble_clean_avg = torch.stack(ensemble_clean_outs).mean(dim=0)
            ensemble_int_avg = torch.stack(ensemble_int_outs).mean(dim=0)
            
            # Комбинируем основные и ensemble предсказания
            cleanliness_out = 0.7 * cleanliness_out + 0.3 * ensemble_clean_avg
            integrity_out = 0.7 * integrity_out + 0.3 * ensemble_int_avg
        
        if return_features:
            return cleanliness_out, integrity_out, {
                'shared_features': shared_feat,
                'cleanliness_features': clean_enhanced,
                'integrity_features': int_enhanced,
                'fpn_features': fpn_features
            }
        
        return cleanliness_out, integrity_out
    
    def get_attention_maps(self, x):
        """Получение карт внимания для визуализации."""
        with torch.no_grad():
            _, _, features = self.forward(x, return_features=True)
            return features['fpn_features']
    
    def predict_with_confidence(self, x):
        """Предсказание с оценкой уверенности."""
        self.eval()
        with torch.no_grad():
            cleanliness_out, integrity_out = self.forward(x)
            
            # Применяем softmax для получения вероятностей
            clean_probs = F.softmax(cleanliness_out, dim=1)
            int_probs = F.softmax(integrity_out, dim=1)
            
            # Вычисляем уверенность как максимальную вероятность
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

def create_ultimate_model(num_cleanliness_classes=2, num_integrity_classes=2, 
                         dropout_rate=0.3, use_ensemble=True):
    """Создание максимально точной модели."""
    model = UltimateCarClassifier(
        num_cleanliness_classes=num_cleanliness_classes,
        num_integrity_classes=num_integrity_classes,
        dropout_rate=dropout_rate,
        use_ensemble=use_ensemble
    )
    return model

def load_ultimate_model(checkpoint_path, device='cpu'):
    """Загрузка обученной модели."""
    model = create_ultimate_model()
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    return model, checkpoint

if __name__ == "__main__":
    # Тестирование модели
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_ultimate_model().to(device)
    
    # Тестовый вход
    x = torch.randn(2, 3, 224, 224).to(device)
    
    # Прямой проход
    cleanliness_out, integrity_out = model(x)
    
    print(f"Размер выхода чистоты: {cleanliness_out.shape}")
    print(f"Размер выхода целостности: {integrity_out.shape}")
    
    # Тест предсказания с уверенностью
    results = model.predict_with_confidence(x)
    print(f"Предсказания чистоты: {results['cleanliness_prediction']}")
    print(f"Уверенность чистоты: {results['cleanliness_confidence']}")
    print(f"Предсказания целостности: {results['integrity_prediction']}")
    print(f"Уверенность целостности: {results['integrity_confidence']}")
    
    # Подсчет параметров
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nОбщее количество параметров: {total_params:,}")
    print(f"Обучаемые параметры: {trainable_params:,}")