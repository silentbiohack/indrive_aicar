import streamlit as st
import os
import sys
from PIL import Image
import torch
import time
from datetime import datetime

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from infer import CarStatePredictor
from statistics_manager import StatisticsManager, create_analysis_result

# Page config
st.set_page_config(
    page_title="AiCAR - Анализ состояния автомобилей",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Navigation
with st.sidebar:
    st.header("🚗 AiCAR Navigation")
    page = st.selectbox(
        "Выберите страницу:",
        ["🔍 Анализ автомобилей", "📊 Дашборд статистики"]
    )
    
    if page == "📊 Дашборд статистики":
        st.markdown("---")
        st.markdown("**Переход к дашборду:**")
        if st.button("🚀 Открыть дашборд", type="primary"):
            st.markdown("""
            <script>
            window.open('http://localhost:8502', '_blank');
            </script>
            """, unsafe_allow_html=True)
            st.info("Дашборд откроется в новой вкладке на порту 8502")
        
        st.markdown("---")
        st.markdown("**Запуск дашборда:**")
        st.code("streamlit run app/dashboard.py --server.port 8502", language="bash")

# Initialize statistics manager
@st.cache_resource
def get_stats_manager():
    return StatisticsManager()

stats_manager = get_stats_manager()

if page == "🔍 Анализ автомобилей":
    # Title
    st.title("🚗 AiCAR - Ультимативный анализ")
    st.subheader("Искусственный интеллект нового поколения для анализа состояния автомобилей")
    
    # Model info
    with st.expander("ℹ️ О модели"):
        st.markdown("""
        **Ультимативная модель AiCAR включает:**
        - 🧠 Vision Transformer для глобального понимания
        - 🔍 EfficientNet B4 для извлечения признаков
        - 🎯 Специализированные модули детекции повреждений и загрязнений
        - 📊 Multi-scale attention механизмы
        - 🎲 Ensemble подходы для повышения точности
        - 📈 Система сбора статистики и аналитики
        """)
else:
    st.title("📊 Статистика и аналитика")
    st.info("Для просмотра полного дашборда статистики запустите: `streamlit run app/dashboard.py --server.port 8502`")
    
    # Show basic stats
    try:
        summary = stats_manager.get_summary_statistics()
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Всего анализов", summary['total_analyses'])
        with col2:
            st.metric("За 7 дней", summary['recent_analyses_7days'])
        with col3:
            avg_conf = (summary['avg_cleanliness_confidence'] + summary['avg_integrity_confidence']) / 2
            st.metric("Средняя уверенность", f"{avg_conf:.1%}")
        with col4:
            st.metric("Среднее время", f"{summary['avg_processing_time']:.2f}с")
            
    except Exception as e:
        st.error(f"Ошибка загрузки статистики: {e}")
    
    st.stop()

@st.cache_resource
def load_predictor():
    """Load the car condition predictor model"""
    try:
        # Get the correct path to the model file
        current_dir = os.path.dirname(__file__)
        model_path = os.path.join(current_dir, '..', 'models', 'best_advanced_model.pth')
        model_path = os.path.abspath(model_path)
        predictor = CarStatePredictor(model_path=model_path)
        return predictor
    except Exception as e:
        st.error(f"Ошибка загрузки модели: {str(e)}")
        return None

@st.cache_resource
def load_ultimate_model():
    """Load the ultimate model for enhanced predictions"""
    try:
        model = create_ultimate_model()
        # В реальном приложении здесь бы загружались веса модели
        # model.load_state_dict(torch.load('path_to_ultimate_weights.pth'))
        model.eval()
        return model
    except Exception as e:
        st.warning(f"Ультимативная модель недоступна: {str(e)}")
        return None

def main():
    # Load model
    predictor = load_predictor()
    
    if predictor is None:
        st.error("❌ Не удалось загрузить модель. Проверьте настройки.")
        return
    
    # File uploader
    st.markdown("### 📤 Загрузка изображения")
    uploaded_file = st.file_uploader(
        "Выберите изображение автомобиля...",
        type=['png', 'jpg', 'jpeg'],
        help="Поддерживаемые форматы: PNG, JPG, JPEG. Максимальный размер: 200MB"
    )
    
    if uploaded_file is not None:
        # Display image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 🖼️ Загруженное изображение")
            st.image(image, caption="Загруженное изображение", use_container_width=True)
        
        with col2:
            st.markdown("### 🔍 Результат анализа")
            
            # Analysis options
            col_btn1, col_btn2 = st.columns(2)
            
            with col_btn1:
                analyze_btn = st.button("🔍 Анализировать (Базовая модель)", type="primary")
            
            with col_btn2:
                analyze_ultimate_btn = st.button("🚀 Ультимативный анализ", type="secondary")
            
            if analyze_btn or analyze_ultimate_btn:
                start_time = time.time()
                
                with st.spinner("Анализирую изображение с помощью ИИ..."):
                    try:
                        # Save uploaded image temporarily
                        temp_path = f"temp_{int(time.time())}.jpg"
                        image.save(temp_path)
                        
                        if analyze_ultimate_btn:
                            # Use ultimate model
                            st.info("🚀 Используется ультимативная модель с enhanced AI")
                            # Create predictor with advanced model
                            current_dir = os.path.dirname(__file__)
                            model_path = os.path.join(current_dir, '..', 'models', 'best_advanced_model.pth')
                            model_path = os.path.abspath(model_path)
                            ultimate_predictor = CarStatePredictor(
                                model_path=model_path,
                                use_advanced_model=True
                            )
                            result = ultimate_predictor.predict(image)
                        else:
                            # Use base model
                            result = predictor.predict(image)
                        processing_time = time.time() - start_time
                        
                        # Display results
                        st.success("✅ Анализ завершен!")
                        
                        # Get predictions from result
                        predictions = result.get('predictions', {})
                        
                        # Enhanced results display
                        col_clean, col_integrity = st.columns(2)
                        
                        with col_clean:
                            st.markdown("### 🧽 Анализ чистоты")
                            cleanliness = predictions.get('cleanliness', {})
                            if cleanliness:
                                probs = cleanliness.get('probs', {})
                                clean_prob = probs.get('clean', 0.0)
                                dirty_prob = probs.get('dirty', 0.0)
                                
                                # Ensure probabilities sum to 1 if both are 0
                                if clean_prob == 0.0 and dirty_prob == 0.0:
                                    clean_prob = dirty_prob = 0.5
                                
                                # Progress bars for probabilities
                                st.write("**Чистый:**")
                                st.progress(clean_prob)
                                st.write(f"{clean_prob:.1%}")
                                
                                st.write("**Грязный:**")
                                st.progress(dirty_prob)
                                st.write(f"{dirty_prob:.1%}")
                                
                                # Final verdict
                                if clean_prob > dirty_prob:
                                    st.success(f"🟢 Автомобиль чистый (уверенность: {clean_prob:.1%})")
                                else:
                                    st.warning(f"🟡 Автомобиль грязный (уверенность: {dirty_prob:.1%})")
                        
                        with col_integrity:
                            st.markdown("### 🔧 Анализ целостности")
                            integrity = predictions.get('integrity', {})
                            if integrity:
                                probs = integrity.get('probs', {})
                                intact_prob = probs.get('intact', 0.0)
                                damaged_prob = probs.get('damaged', 0.0)
                                
                                # Ensure probabilities sum to 1 if both are 0
                                if intact_prob == 0.0 and damaged_prob == 0.0:
                                    intact_prob = damaged_prob = 0.5
                                
                                # Progress bars for probabilities
                                st.write("**Целый:**")
                                st.progress(intact_prob)
                                st.write(f"{intact_prob:.1%}")
                                
                                st.write("**Поврежденный:**")
                                st.progress(damaged_prob)
                                st.write(f"{damaged_prob:.1%}")
                                
                                # Final verdict
                                if intact_prob > damaged_prob:
                                    st.success(f"🟢 Автомобиль целый (уверенность: {intact_prob:.1%})")
                                else:
                                    st.error(f"🔴 Автомобиль поврежден (уверенность: {damaged_prob:.1%})")
                        
                        # Overall condition with enhanced logic
                        st.markdown("### 📊 Общая оценка состояния")
                        if cleanliness and integrity:
                            clean_probs = cleanliness.get('probs', {})
                            integrity_probs = integrity.get('probs', {})
                            
                            clean_score = clean_probs.get('clean', 0.0)
                            intact_score = integrity_probs.get('intact', 0.0)
                            
                            # Ensure we have valid scores
                            if clean_score == 0.0 and intact_score == 0.0:
                                clean_score = intact_score = 0.5
                            
                            # Enhanced condition logic
                            if clean_score > 0.8 and intact_score > 0.8:
                                st.success("🟢 Отличное состояние - готов к использованию")
                                overall_condition = "Отличное"
                            elif clean_score > 0.6 and intact_score > 0.6:
                                st.info("🔵 Хорошее состояние - незначительные недостатки")
                                overall_condition = "Хорошее"
                            elif clean_score > 0.4 or intact_score > 0.4:
                                st.warning("🟡 Удовлетворительное состояние - требует внимания")
                                overall_condition = "Удовлетворительное"
                            else:
                                st.error("🔴 Плохое состояние - требует серьезного вмешательства")
                                overall_condition = "Плохое"
                            
                            # Performance metrics
                            st.markdown("### ⚡ Метрики производительности")
                            perf_col1, perf_col2, perf_col3 = st.columns(3)
                            
                            with perf_col1:
                                st.metric("Время обработки", f"{processing_time:.2f} сек")
                            with perf_col2:
                                avg_confidence = (clean_score + intact_score) / 2
                                st.metric("Средняя уверенность", f"{avg_confidence:.1%}")
                            with perf_col3:
                                model_version = "Ultimate v1.0" if analyze_ultimate_btn else "Base v1.0"
                                st.metric("Версия модели", model_version)
                            
                            # Save to statistics
                            try:
                                # Prepare predictions for statistics
                                stats_predictions = {
                                    'cleanliness_prediction': 0 if clean_score > 0.5 else 1,
                                    'integrity_prediction': 0 if intact_score > 0.5 else 1,
                                    'cleanliness_confidence': max(clean_score, 1 - clean_score),
                                    'integrity_confidence': max(intact_score, 1 - intact_score),
                                    'cleanliness_probabilities': [clean_score, 1 - clean_score],
                                    'integrity_probabilities': [intact_score, 1 - intact_score]
                                }
                                
                                analysis_result = create_analysis_result(
                                    temp_path,
                                    stats_predictions,
                                    processing_time,
                                    model_version
                                )
                                
                                success = stats_manager.save_analysis_result(analysis_result)
                                if success:
                                    st.success("📊 Результат сохранен в статистику")
                                else:
                                    st.warning("⚠️ Не удалось сохранить в статистику")
                                    
                            except Exception as stats_error:
                                st.warning(f"⚠️ Ошибка сохранения статистики: {stats_error}")
                            
                            # Cleanup
                            try:
                                os.remove(temp_path)
                            except:
                                pass
                    
                    except Exception as e:
                        st.error(f"❌ Ошибка при анализе: {str(e)}")
                        # Cleanup on error
                        try:
                            os.remove(temp_path)
                        except:
                            pass
    
    else:
        st.info("👆 Загрузите изображение автомобиля для начала анализа")

if __name__ == "__main__":
    main()