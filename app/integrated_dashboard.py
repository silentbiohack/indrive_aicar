#!/usr/bin/env python3
"""
Интегрированный дашборд AiCAR с enhanced training и дизайном в стиле inDrive.
Включает тренировку модели, мониторинг и аналитику в одном интерфейсе.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
import subprocess
import threading
import time
from datetime import datetime, timedelta
import io
import base64
import json
from pathlib import Path
import psutil
import GPUtil
from PIL import Image
import torch

# Добавляем путь к модулям
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from statistics_manager import StatisticsManager
from infer import CarStatePredictor
from model import ModelFactory

# Загружаем конфигурацию
def load_training_config():
    """Загрузка конфигурации тренировки."""
    config_path = Path(__file__).parent.parent / "config" / "training_config.json"
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

TRAINING_CONFIG = load_training_config()

# Конфигурация дизайна inDrive
INDRIVE_THEME = {
    'brand_green': '#00E36A',
    'ink': '#111318',
    'graphite': '#1E2329',
    'surface': '#0B0E12',
    'card': '#141922',
    'white': '#FFFFFF',
    'ok': '#15C47E',
    'warn': '#FFC74A',
    'error': '#FF4D4F',
    'info': '#4DA3FF'
}

def init_dashboard():
    """Инициализация дашборда с inDrive дизайном."""
    st.set_page_config(
        page_title="AiCAR Enhanced Dashboard",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Стили CSS в стиле inDrive
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    .stApp {{
        background: linear-gradient(135deg, {INDRIVE_THEME['surface']} 0%, {INDRIVE_THEME['graphite']} 100%);
        font-family: 'Inter', sans-serif;
    }}
    
    .main-header {{
        font-size: 3rem;
        font-weight: 700;
        color: {INDRIVE_THEME['white']};
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 0 0 20px {INDRIVE_THEME['brand_green']}40;
    }}
    
    .brand-accent {{
        color: {INDRIVE_THEME['brand_green']};
        font-weight: 600;
    }}
    
    .metric-card {{
        background: linear-gradient(145deg, {INDRIVE_THEME['card']} 0%, {INDRIVE_THEME['graphite']} 100%);
        padding: 1.5rem;
        border-radius: 16px;
        border: 1px solid {INDRIVE_THEME['graphite']};
        margin-bottom: 1rem;
        box-shadow: 0 8px 32px rgba(0, 227, 106, 0.1);
        transition: all 0.2s ease;
    }}
    
    .metric-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(0, 227, 106, 0.2);
    }}
    
    .metric-value {{
        font-size: 2.5rem;
        font-weight: 700;
        color: {INDRIVE_THEME['brand_green']};
        line-height: 1.2;
    }}
    
    .metric-label {{
        font-size: 0.9rem;
        color: {INDRIVE_THEME['white']};
        margin-top: 0.5rem;
        opacity: 0.8;
    }}
    
    .status-ok {{
        color: {INDRIVE_THEME['ok']};
        background: {INDRIVE_THEME['ok']}20;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-weight: 500;
    }}
    
    .status-warn {{
        color: {INDRIVE_THEME['warn']};
        background: {INDRIVE_THEME['warn']}20;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-weight: 500;
    }}
    
    .status-error {{
        color: {INDRIVE_THEME['error']};
        background: {INDRIVE_THEME['error']}20;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-weight: 500;
    }}
    
    .training-panel {{
        background: linear-gradient(145deg, {INDRIVE_THEME['card']} 0%, {INDRIVE_THEME['surface']} 100%);
        padding: 2rem;
        border-radius: 20px;
        border: 1px solid {INDRIVE_THEME['brand_green']}40;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0, 227, 106, 0.15);
    }}
    
    .section-header {{
        font-size: 1.5rem;
        font-weight: 600;
        color: {INDRIVE_THEME['white']};
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }}
    
    .icon-car {{
        color: {INDRIVE_THEME['brand_green']};
        font-size: 1.2em;
    }}
    
    .progress-bar {{
        background: {INDRIVE_THEME['graphite']};
        border-radius: 10px;
        overflow: hidden;
        height: 8px;
        margin: 0.5rem 0;
    }}
    
    .progress-fill {{
        background: linear-gradient(90deg, {INDRIVE_THEME['brand_green']} 0%, {INDRIVE_THEME['ok']} 100%);
        height: 100%;
        transition: width 0.3s ease;
    }}
    
    .sidebar .sidebar-content {{
        background: {INDRIVE_THEME['surface']};
    }}
    
    .stButton > button {{
        background: linear-gradient(135deg, {INDRIVE_THEME['brand_green']} 0%, {INDRIVE_THEME['ok']} 100%);
        color: {INDRIVE_THEME['ink']};
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        transition: all 0.2s ease;
        box-shadow: 0 4px 16px rgba(0, 227, 106, 0.3);
    }}
    
    .stButton > button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(0, 227, 106, 0.4);
    }}
    
    .stSelectbox > div > div {{
        background: {INDRIVE_THEME['card']};
        border: 1px solid {INDRIVE_THEME['graphite']};
        border-radius: 12px;
        color: {INDRIVE_THEME['white']};
    }}
    
    .stTextInput > div > div > input {{
        background: {INDRIVE_THEME['card']};
        border: 1px solid {INDRIVE_THEME['graphite']};
        border-radius: 12px;
        color: {INDRIVE_THEME['white']};
    }}
    
    .log-container {{
        background: {INDRIVE_THEME['ink']};
        border: 1px solid {INDRIVE_THEME['graphite']};
        border-radius: 12px;
        padding: 1rem;
        font-family: 'Courier New', monospace;
        color: {INDRIVE_THEME['brand_green']};
        max-height: 300px;
        overflow-y: auto;
        font-size: 0.85rem;
    }}
    
    .footer {{
        text-align: center;
        color: {INDRIVE_THEME['white']};
        opacity: 0.6;
        margin-top: 3rem;
        padding: 2rem;
        border-top: 1px solid {INDRIVE_THEME['graphite']};
    }}
    </style>
    """, unsafe_allow_html=True)

def display_header():
    """Отображение заголовка в стиле inDrive."""
    st.markdown("""
    <div class="main-header">
        🚗 Ai<span class="brand-accent">CAR</span> Enhanced Dashboard
    </div>
    """, unsafe_allow_html=True)

def display_system_monitoring():
    """Отображение системного мониторинга."""
    st.markdown("""
    <div class="section-header">
        <span class="icon-car">💻</span> Системный мониторинг
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    # CPU использование
    cpu_percent = psutil.cpu_percent(interval=1)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{cpu_percent:.1f}%</div>
            <div class="metric-label">🖥️ CPU</div>
        </div>
        """, unsafe_allow_html=True)
    
    # RAM использование
    memory = psutil.virtual_memory()
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{memory.percent:.1f}%</div>
            <div class="metric-label">🧠 RAM</div>
        </div>
        """, unsafe_allow_html=True)
    
    # GPU использование (если доступно)
    try:
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = gpus[0]
            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{gpu.load*100:.1f}%</div>
                    <div class="metric-label">🎮 GPU</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{gpu.memoryUtil*100:.1f}%</div>
                    <div class="metric-label">📊 VRAM</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            with col3:
                st.markdown("""
                <div class="metric-card">
                    <div class="metric-value">N/A</div>
                    <div class="metric-label">🎮 GPU</div>
                </div>
                """, unsafe_allow_html=True)
    except:
        with col3:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-value">N/A</div>
                <div class="metric-label">🎮 GPU</div>
            </div>
            """, unsafe_allow_html=True)

def display_training_panel():
    """Панель управления тренировкой модели."""
    st.markdown("""
    <div class="training-panel">
        <div class="section-header">
            <span class="icon-car">🧠</span> Enhanced Model Training
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("⚙️ Параметры тренировки")
        
        # Получаем опции из конфигурации
        backbone_options = TRAINING_CONFIG.get('model', {}).get('backbone_options', {})
        backbone_names = list(backbone_options.keys()) if backbone_options else ["efficientnet", "convnext", "convnext_large", "swin"]
        
        backbone = st.selectbox(
            "Архитектура backbone",
            backbone_names,
            help="Выберите архитектуру для feature extraction"
        )
        
        # Показываем информацию о выбранной архитектуре
        if backbone in backbone_options:
            backbone_info = backbone_options[backbone]
            st.info(f"📋 {backbone_info.get('description', '')}")
            st.caption(f"💾 Использование памяти: {backbone_info.get('memory_usage', 'unknown')}")
            recommended_batch = backbone_info.get('recommended_batch_size', 8)
        else:
            recommended_batch = 8
        
        col_params1, col_params2 = st.columns(2)
        with col_params1:
            default_epochs = TRAINING_CONFIG.get('training', {}).get('default_params', {}).get('epochs', 10)
            epochs = st.number_input("Количество эпох", min_value=1, max_value=100, value=default_epochs)
            batch_size = st.number_input("Размер батча", min_value=1, max_value=64, value=recommended_batch)
        
        with col_params2:
            default_lr = TRAINING_CONFIG.get('training', {}).get('default_params', {}).get('learning_rate', 0.001)
            learning_rate = st.number_input("Learning rate", min_value=0.0001, max_value=0.1, value=default_lr, format="%.4f")
            use_wandb = st.checkbox("Использовать W&B логирование")
        
        # Продвинутые техники тренировки
        st.subheader("🚀 Продвинутые техники")
        techniques = TRAINING_CONFIG.get('model', {}).get('training_techniques', {})
        
        col_tech1, col_tech2 = st.columns(2)
        with col_tech1:
            use_ssl = st.checkbox("SSL Pre-training", value=techniques.get('ssl_pretraining', {}).get('enabled', True))
            use_kd = st.checkbox("Knowledge Distillation", value=techniques.get('knowledge_distillation', {}).get('enabled', True))
            use_tta = st.checkbox("Test Time Augmentation", value=techniques.get('test_time_augmentation', {}).get('enabled', True))
        
        with col_tech2:
            use_progressive = st.checkbox("Progressive Resizing", value=techniques.get('progressive_resizing', {}).get('enabled', True))
            use_mixup = st.checkbox("Mixup/CutMix", value=techniques.get('mixup_cutmix', {}).get('enabled', True))
            use_focal = st.checkbox("Focal Loss", value=True)
        
        data_dir = st.text_input("Путь к данным", value="data")
        
    with col2:
        st.subheader("🎯 Статус тренировки")
        
        # Проверяем статус тренировки
        training_status = st.session_state.get('training_status', 'idle')
        
        if training_status == 'idle':
            status_html = '<span class="status-ok">🟢 Готов к запуску</span>'
        elif training_status == 'running':
            status_html = '<span class="status-warn">🟡 Тренировка в процессе</span>'
        elif training_status == 'completed':
            status_html = '<span class="status-ok">✅ Завершено успешно</span>'
        else:
            status_html = '<span class="status-error">❌ Ошибка</span>'
        
        st.markdown(status_html, unsafe_allow_html=True)
        
        # Прогресс бар
        progress = st.session_state.get('training_progress', 0)
        st.markdown(f"""
        <div class="progress-bar">
            <div class="progress-fill" style="width: {progress}%"></div>
        </div>
        <small>Прогресс: {progress}%</small>
        """, unsafe_allow_html=True)
        
        # Кнопки управления
        if st.button("🚀 Запустить тренировку", disabled=(training_status == 'running')):
            start_training(backbone, epochs, batch_size, learning_rate, data_dir, use_wandb)
        
        if st.button("⏹️ Остановить", disabled=(training_status != 'running')):
            stop_training()
    
    # Логи тренировки
    if st.session_state.get('show_logs', False):
        st.subheader("📋 Логи тренировки")
        logs = st.session_state.get('training_logs', [])
        log_text = "\n".join(logs[-20:])  # Показываем последние 20 строк
        st.markdown(f'<div class="log-container">{log_text}</div>', unsafe_allow_html=True)

def start_training(backbone, epochs, batch_size, lr, data_dir, use_wandb):
    """Запуск тренировки модели."""
    st.session_state['training_status'] = 'running'
    st.session_state['training_progress'] = 0
    st.session_state['show_logs'] = True
    st.session_state['training_logs'] = []
    
    # Формируем команду
    cmd = [
        "python", "train_ultimate_enhanced.py",
        "--backbone", backbone,
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--lr", str(lr),
        "--data_dir", data_dir
    ]
    
    if use_wandb:
        cmd.append("--use_wandb")
    
    # Запускаем в отдельном потоке
    def run_training():
        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            st.session_state['training_process'] = process
            
            for line in iter(process.stdout.readline, ''):
                if line:
                    st.session_state['training_logs'].append(line.strip())
                    # Обновляем прогресс на основе логов
                    if "Epoch" in line:
                        try:
                            epoch_info = line.split("Epoch")[1].split("/")
                            current_epoch = int(epoch_info[0].strip())
                            total_epochs = int(epoch_info[1].split()[0])
                            progress = int((current_epoch / total_epochs) * 100)
                            st.session_state['training_progress'] = progress
                        except:
                            pass
            
            process.wait()
            
            if process.returncode == 0:
                st.session_state['training_status'] = 'completed'
                st.session_state['training_progress'] = 100
            else:
                st.session_state['training_status'] = 'error'
                
        except Exception as e:
            st.session_state['training_status'] = 'error'
            st.session_state['training_logs'].append(f"Ошибка: {str(e)}")
    
    # Запускаем в фоне
    training_thread = threading.Thread(target=run_training)
    training_thread.daemon = True
    training_thread.start()
    
    st.success("🚀 Тренировка запущена!")
    st.rerun()

def stop_training():
    """Остановка тренировки."""
    if 'training_process' in st.session_state:
        try:
            st.session_state['training_process'].terminate()
            st.session_state['training_status'] = 'idle'
            st.session_state['training_progress'] = 0
            st.warning("⏹️ Тренировка остановлена")
        except:
            pass
    st.rerun()

def display_model_inference():
    """Отображение секции инференса модели."""
    st.markdown("""
    <div class="section-header">
        <span class="icon-car">🔍</span> Анализ изображений
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 📤 Загрузка изображения")
        uploaded_file = st.file_uploader(
            "Выберите изображение автомобиля",
            type=['jpg', 'jpeg', 'png'],
            help="Поддерживаемые форматы: JPG, JPEG, PNG"
        )
        
        if uploaded_file is not None:
            # Отображаем загруженное изображение
            image = Image.open(uploaded_file)
            st.image(image, caption="Загруженное изображение", use_container_width=True)
            
            # Кнопка анализа
            if st.button("🔍 Анализировать изображение", key="analyze_btn"):
                with st.spinner("Анализируем изображение..."):
                     try:
                         # Проверяем наличие модели
                         model_path = "models/best_advanced_model.pth"
                         if os.path.exists(model_path):
                             # Создаем инференс объект
                             inference = CarStatePredictor(model_path=model_path)
                             
                             # Получаем предсказания
                             predictions = inference.predict_single(image)
                             
                             # Сохраняем результаты в сессии
                             st.session_state['predictions'] = predictions
                             st.session_state['analyzed_image'] = image
                             
                             st.success("✅ Анализ завершен!")
                         else:
                             st.error("❌ Модель не найдена. Сначала обучите модель.")
                     except Exception as e:
                         st.error(f"❌ Ошибка анализа: {str(e)}")
    
    with col2:
        st.markdown("### 📊 Результаты анализа")
        
        if 'predictions' in st.session_state:
            predictions = st.session_state['predictions']
            
            # Отображаем результаты в красивых карточках
            st.markdown("#### 🧹 Чистота")
            cleanliness = predictions.get('cleanliness', {})
            if 'probs' in cleanliness:
                clean_prob = cleanliness['probs'].get('clean', 0) * 100
                dirty_prob = cleanliness['probs'].get('dirty', 0) * 100
            else:
                clean_prob = 0
                dirty_prob = 0
            
            col_clean, col_dirty = st.columns(2)
            with col_clean:
                st.markdown(f"""
                <div class="metric-card" style="background: {'#2E7D32' if clean_prob > dirty_prob else '#424242'}">
                    <div class="metric-value">{clean_prob:.1f}%</div>
                    <div class="metric-label">✨ Чистый</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_dirty:
                st.markdown(f"""
                <div class="metric-card" style="background: {'#D32F2F' if dirty_prob > clean_prob else '#424242'}">
                    <div class="metric-value">{dirty_prob:.1f}%</div>
                    <div class="metric-label">🧽 Грязный</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("#### 🔧 Целостность")
            integrity = predictions.get('integrity', {})
            if 'probs' in integrity:
                intact_prob = integrity['probs'].get('intact', 0) * 100
                damaged_prob = integrity['probs'].get('damaged', 0) * 100
            else:
                intact_prob = 0
                damaged_prob = 0
            
            col_intact, col_damaged = st.columns(2)
            with col_intact:
                st.markdown(f"""
                <div class="metric-card" style="background: {'#2E7D32' if intact_prob > damaged_prob else '#424242'}">
                    <div class="metric-value">{intact_prob:.1f}%</div>
                    <div class="metric-label">✅ Целый</div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_damaged:
                st.markdown(f"""
                <div class="metric-card" style="background: {'#D32F2F' if damaged_prob > intact_prob else '#424242'}">
                    <div class="metric-value">{damaged_prob:.1f}%</div>
                    <div class="metric-label">⚠️ Поврежден</div>
                </div>
                """, unsafe_allow_html=True)
            
            # Общая оценка
            st.markdown("#### 🎯 Общая оценка")
            overall_score = (clean_prob + intact_prob) / 2
            
            if overall_score >= 80:
                status_color = "#2E7D32"
                status_text = "Отличное состояние"
                status_icon = "🌟"
            elif overall_score >= 60:
                status_color = "#F57C00"
                status_text = "Хорошее состояние"
                status_icon = "👍"
            else:
                status_color = "#D32F2F"
                status_text = "Требует внимания"
                status_icon = "⚠️"
            
            st.markdown(f"""
            <div class="metric-card" style="background: {status_color}; text-align: center;">
                <div class="metric-value">{status_icon} {overall_score:.1f}%</div>
                <div class="metric-label">{status_text}</div>
            </div>
            """, unsafe_allow_html=True)
            
        else:
            st.info("📷 Загрузите изображение для анализа")

def display_enhanced_metrics(stats_manager):
    """Отображение расширенных метрик в стиле inDrive."""
    st.markdown("""
    <div class="section-header">
        <span class="icon-car">📊</span> Аналитика производительности
    </div>
    """, unsafe_allow_html=True)
    
    summary = stats_manager.get_summary_statistics()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{summary['total_analyses']}</div>
            <div class="metric-label">🔍 Всего анализов</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        recent = summary['recent_analyses_7days']
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{recent}</div>
            <div class="metric-label">📅 За 7 дней</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        avg_conf = (summary['avg_cleanliness_confidence'] + summary['avg_integrity_confidence']) / 2
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{avg_conf:.1%}</div>
            <div class="metric-label">🎯 Средняя точность</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        avg_time = summary['avg_processing_time']
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{avg_time:.2f}с</div>
            <div class="metric-label">⚡ Время обработки</div>
        </div>
        """, unsafe_allow_html=True)

def create_enhanced_charts(stats_manager):
    """Создание улучшенных графиков в стиле inDrive."""
    summary = stats_manager.get_summary_statistics()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="section-header">
            <span class="icon-car">🧽</span> Анализ чистоты
        </div>
        """, unsafe_allow_html=True)
        
        cleanliness_data = summary['cleanliness_distribution']
        if cleanliness_data:
            labels = list(cleanliness_data.keys())
            values = list(cleanliness_data.values())
            
            fig_clean = px.pie(
                values=values, 
                names=labels,
                color_discrete_sequence=[INDRIVE_THEME['ok'], INDRIVE_THEME['warn']]
            )
            fig_clean.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color=INDRIVE_THEME['white']
            )
            st.plotly_chart(fig_clean, use_container_width=True)
    
    with col2:
        st.markdown("""
        <div class="section-header">
            <span class="icon-car">🔧</span> Анализ повреждений
        </div>
        """, unsafe_allow_html=True)
        
        integrity_data = summary['integrity_distribution']
        if integrity_data:
            labels = list(integrity_data.keys())
            values = list(integrity_data.values())
            
            fig_integrity = px.pie(
                values=values, 
                names=labels,
                color_discrete_sequence=[INDRIVE_THEME['ok'], INDRIVE_THEME['error']]
            )
            fig_integrity.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color=INDRIVE_THEME['white']
            )
            st.plotly_chart(fig_integrity, use_container_width=True)

def main():
    """Главная функция дашборда."""
    init_dashboard()
    display_header()
    
    # Инициализация состояния
    if 'training_status' not in st.session_state:
        st.session_state['training_status'] = 'idle'
    if 'training_progress' not in st.session_state:
        st.session_state['training_progress'] = 0
    
    # Боковая панель
    with st.sidebar:
        st.markdown("""
        <div class="section-header">
            <span class="icon-car">⚙️</span> Настройки
        </div>
        """, unsafe_allow_html=True)
        
        # Автообновление
        auto_refresh = st.checkbox("🔄 Автообновление", value=True)
        if auto_refresh:
            refresh_interval = st.slider("Интервал (сек)", 5, 60, 10)
            time.sleep(refresh_interval)
            st.rerun()
        
        # Фильтры
        st.markdown("### 📅 Период анализа")
        analysis_days = st.selectbox(
            "Дни для анализа",
            [7, 14, 30, 90],
            index=0
        )
    
    # Основной контент
    try:
        stats_manager = StatisticsManager()
        
        # Системный мониторинг
        display_system_monitoring()
        
        st.markdown("---")
        
        # Панель тренировки
        display_training_panel()
        
        st.markdown("---")
        
        # Анализ изображений
        display_model_inference()
        
        st.markdown("---")
        
        # Метрики
        display_enhanced_metrics(stats_manager)
        
        st.markdown("---")
        
        # Графики
        create_enhanced_charts(stats_manager)
        
    except Exception as e:
        st.error(f"❌ Ошибка загрузки данных: {str(e)}")
    
    # Футер
    st.markdown("""
    <div class="footer">
        🚗 AiCAR Enhanced Dashboard | Powered by inDrive Design System
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()