#!/usr/bin/env python3
"""
Дашборд для отображения статистики анализов автомобилей.
Включает графики, метрики и возможность экспорта данных.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime, timedelta
import io
import base64

# Добавляем путь к модулям
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from statistics_manager import StatisticsManager

def init_dashboard():
    """Инициализация дашборда."""
    st.set_page_config(
        page_title="AiCAR Analytics Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Стили CSS
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #666;
        margin-top: 0.5rem;
    }
    .download-section {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-top: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

def create_download_link(df, filename, file_format="csv"):
    """Создание ссылки для скачивания данных."""
    if file_format == "csv":
        csv = df.to_csv(index=False, encoding='utf-8')
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="{filename}.csv">📥 Скачать CSV</a>'
    elif file_format == "excel":
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Statistics')
        excel_data = output.getvalue()
        b64 = base64.b64encode(excel_data).decode()
        href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="{filename}.xlsx">📥 Скачать Excel</a>'
    
    return href

def display_summary_metrics(stats_manager):
    """Отображение сводных метрик."""
    summary = stats_manager.get_summary_statistics()
    performance = stats_manager.get_model_performance_metrics()
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">{}</div>
            <div class="metric-label">Всего анализов</div>
        </div>
        """.format(summary['total_analyses']), unsafe_allow_html=True)
    
    with col2:
        recent_analyses = summary['recent_analyses_7days']
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">{}</div>
            <div class="metric-label">Анализов за 7 дней</div>
        </div>
        """.format(recent_analyses), unsafe_allow_html=True)
    
    with col3:
        avg_confidence = (summary['avg_cleanliness_confidence'] + summary['avg_integrity_confidence']) / 2
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">{:.1%}</div>
            <div class="metric-label">Средняя уверенность</div>
        </div>
        """.format(avg_confidence), unsafe_allow_html=True)
    
    with col4:
        avg_time = summary['avg_processing_time']
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">{:.2f}с</div>
            <div class="metric-label">Среднее время обработки</div>
        </div>
        """.format(avg_time), unsafe_allow_html=True)

def create_distribution_charts(stats_manager):
    """Создание графиков распределения."""
    summary = stats_manager.get_summary_statistics()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🧽 Распределение по чистоте")
        
        cleanliness_data = summary['cleanliness_distribution']
        if cleanliness_data:
            labels = list(cleanliness_data.keys())
            values = list(cleanliness_data.values())
            
            fig_clean = px.pie(
                values=values, 
                names=labels,
                title="Чистота автомобилей",
                color_discrete_sequence=['#2E8B57', '#CD853F']
            )
            fig_clean.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig_clean, use_container_width=True)
        else:
            st.info("Нет данных для отображения")
    
    with col2:
        st.subheader("🔧 Распределение по целостности")
        
        integrity_data = summary['integrity_distribution']
        if integrity_data:
            labels = list(integrity_data.keys())
            values = list(integrity_data.values())
            
            fig_integrity = px.pie(
                values=values, 
                names=labels,
                title="Целостность автомобилей",
                color_discrete_sequence=['#4CAF50', '#F44336']
            )
            fig_integrity.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig_integrity, use_container_width=True)
        else:
            st.info("Нет данных для отображения")

def create_time_series_chart(stats_manager, days=30):
    """Создание графика временных рядов."""
    st.subheader(f"📈 Динамика анализов за последние {days} дней")
    
    daily_stats = stats_manager.get_daily_statistics(days=days)
    
    if not daily_stats.empty:
        # Конвертируем дату
        daily_stats['date'] = pd.to_datetime(daily_stats['date'])
        daily_stats = daily_stats.sort_values('date')
        
        # Создаем подграфики
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Количество анализов по дням',
                'Средняя уверенность модели',
                'Распределение по чистоте',
                'Распределение по целостности'
            ),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # График количества анализов
        fig.add_trace(
            go.Scatter(
                x=daily_stats['date'],
                y=daily_stats['total_analyses'],
                mode='lines+markers',
                name='Анализы',
                line=dict(color='#1f77b4', width=3)
            ),
            row=1, col=1
        )
        
        # График уверенности
        fig.add_trace(
            go.Scatter(
                x=daily_stats['date'],
                y=daily_stats['avg_cleanliness_confidence'],
                mode='lines+markers',
                name='Уверенность (чистота)',
                line=dict(color='#2E8B57', width=2)
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=daily_stats['date'],
                y=daily_stats['avg_integrity_confidence'],
                mode='lines+markers',
                name='Уверенность (целостность)',
                line=dict(color='#4CAF50', width=2)
            ),
            row=1, col=2
        )
        
        # График чистоты по дням
        fig.add_trace(
            go.Bar(
                x=daily_stats['date'],
                y=daily_stats['clean_count'],
                name='Чистые',
                marker_color='#2E8B57'
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Bar(
                x=daily_stats['date'],
                y=daily_stats['dirty_count'],
                name='Грязные',
                marker_color='#CD853F'
            ),
            row=2, col=1
        )
        
        # График целостности по дням
        fig.add_trace(
            go.Bar(
                x=daily_stats['date'],
                y=daily_stats['intact_count'],
                name='Целые',
                marker_color='#4CAF50'
            ),
            row=2, col=2
        )
        
        fig.add_trace(
            go.Bar(
                x=daily_stats['date'],
                y=daily_stats['damaged_count'],
                name='Поврежденные',
                marker_color='#F44336'
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=800,
            showlegend=True,
            title_text="Детальная аналитика"
        )
        
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Нет данных за указанный период")

def create_confidence_analysis(stats_manager):
    """Анализ уверенности модели."""
    st.subheader("🎯 Анализ уверенности модели")
    
    performance = stats_manager.get_model_performance_metrics()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Высокая уверенность (≥90%)**")
        high_conf_clean = performance['high_confidence_cleanliness_ratio'] * 100
        high_conf_integrity = performance['high_confidence_integrity_ratio'] * 100
        
        st.metric("Чистота", f"{high_conf_clean:.1f}%")
        st.metric("Целостность", f"{high_conf_integrity:.1f}%")
    
    with col2:
        st.markdown("**Низкая уверенность (<50%)**")
        low_conf_clean = performance['low_confidence_cleanliness_ratio'] * 100
        low_conf_integrity = performance['low_confidence_integrity_ratio'] * 100
        
        st.metric("Чистота", f"{low_conf_clean:.1f}%")
        st.metric("Целостность", f"{low_conf_integrity:.1f}%")
    
    # График распределения уверенности
    results = stats_manager.get_analysis_results(limit=1000)
    
    if results:
        confidence_data = {
            'cleanliness_confidence': [r.cleanliness_confidence for r in results],
            'integrity_confidence': [r.integrity_confidence for r in results]
        }
        
        df_conf = pd.DataFrame(confidence_data)
        
        fig_hist = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Распределение уверенности (Чистота)', 'Распределение уверенности (Целостность)')
        )
        
        fig_hist.add_trace(
            go.Histogram(
                x=df_conf['cleanliness_confidence'],
                nbinsx=20,
                name='Чистота',
                marker_color='#2E8B57'
            ),
            row=1, col=1
        )
        
        fig_hist.add_trace(
            go.Histogram(
                x=df_conf['integrity_confidence'],
                nbinsx=20,
                name='Целостность',
                marker_color='#4CAF50'
            ),
            row=1, col=2
        )
        
        fig_hist.update_layout(height=400, showlegend=False)
        fig_hist.update_xaxes(title_text="Уверенность", row=1, col=1)
        fig_hist.update_xaxes(title_text="Уверенность", row=1, col=2)
        fig_hist.update_yaxes(title_text="Количество", row=1, col=1)
        fig_hist.update_yaxes(title_text="Количество", row=1, col=2)
        
        st.plotly_chart(fig_hist, use_container_width=True)

def create_recent_analyses_table(stats_manager):
    """Таблица последних анализов."""
    st.subheader("📋 Последние анализы")
    
    results = stats_manager.get_analysis_results(limit=20)
    
    if results:
        # Подготавливаем данные для таблицы
        table_data = []
        for result in results:
            table_data.append({
                'Время': result.timestamp.strftime('%d.%m.%Y %H:%M'),
                'Изображение': result.image_name,
                'Чистота': result.cleanliness_prediction,
                'Уверенность (Ч)': f"{result.cleanliness_confidence:.1%}",
                'Целостность': result.integrity_prediction,
                'Уверенность (Ц)': f"{result.integrity_confidence:.1%}",
                'Общее состояние': result.overall_condition,
                'Время обработки': f"{result.processing_time:.2f}с"
            })
        
        df_table = pd.DataFrame(table_data)
        
        # Стилизация таблицы
        def highlight_condition(val):
            if val == 'Отличное':
                return 'background-color: #d4edda; color: #155724'
            elif val == 'Требует внимания':
                return 'background-color: #f8d7da; color: #721c24'
            elif val == 'Требует ремонта':
                return 'background-color: #fff3cd; color: #856404'
            elif val == 'Требует мойки':
                return 'background-color: #cce7ff; color: #004085'
            return ''
        
        styled_df = df_table.style.applymap(highlight_condition, subset=['Общее состояние'])
        st.dataframe(styled_df, use_container_width=True)
    else:
        st.info("Нет данных для отображения")

def create_export_section(stats_manager):
    """Секция экспорта данных."""
    st.markdown("""
    <div class="download-section">
        <h3>📥 Экспорт данных</h3>
        <p>Скачайте статистику анализов в различных форматах</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Период экспорта")
        export_period = st.selectbox(
            "Выберите период",
            ["Все время", "Последние 7 дней", "Последние 30 дней", "Последние 90 дней", "Пользовательский"]
        )
        
        start_date = None
        end_date = None
        
        if export_period == "Последние 7 дней":
            start_date = datetime.now() - timedelta(days=7)
        elif export_period == "Последние 30 дней":
            start_date = datetime.now() - timedelta(days=30)
        elif export_period == "Последние 90 дней":
            start_date = datetime.now() - timedelta(days=90)
        elif export_period == "Пользовательский":
            col_start, col_end = st.columns(2)
            with col_start:
                start_date = st.date_input("Начальная дата")
                start_date = datetime.combine(start_date, datetime.min.time()) if start_date else None
            with col_end:
                end_date = st.date_input("Конечная дата")
                end_date = datetime.combine(end_date, datetime.max.time()) if end_date else None
    
    with col2:
        st.subheader("Формат файла")
        export_format = st.selectbox(
            "Выберите формат",
            ["CSV", "Excel", "JSON"]
        )
    
    with col3:
        st.subheader("Скачать")
        if st.button("🚀 Создать файл для скачивания", type="primary"):
            try:
                results = stats_manager.get_analysis_results(start_date=start_date, end_date=end_date)
                
                if results:
                    # Подготавливаем данные
                    export_data = []
                    for result in results:
                        export_data.append({
                            'ID': result.id,
                            'Время': result.timestamp.isoformat(),
                            'Изображение': result.image_name,
                            'Путь к изображению': result.image_path,
                            'Чистота': result.cleanliness_prediction,
                            'Уверенность чистоты': result.cleanliness_confidence,
                            'Вероятности чистоты': str(result.cleanliness_probabilities),
                            'Целостность': result.integrity_prediction,
                            'Уверенность целостности': result.integrity_confidence,
                            'Вероятности целостности': str(result.integrity_probabilities),
                            'Общее состояние': result.overall_condition,
                            'Время обработки': result.processing_time,
                            'Версия модели': result.model_version,
                            'Обратная связь': result.user_feedback or '',
                            'Заметки': result.notes or ''
                        })
                    
                    df_export = pd.DataFrame(export_data)
                    
                    # Создаем файл для скачивания
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    filename = f"aicar_statistics_{timestamp}"
                    
                    if export_format == "CSV":
                        csv = df_export.to_csv(index=False, encoding='utf-8')
                        st.download_button(
                            label="📥 Скачать CSV",
                            data=csv,
                            file_name=f"{filename}.csv",
                            mime="text/csv"
                        )
                    elif export_format == "Excel":
                        output = io.BytesIO()
                        with pd.ExcelWriter(output, engine='openpyxl') as writer:
                            df_export.to_excel(writer, index=False, sheet_name='Анализы')
                            
                            # Добавляем сводную статистику
                            summary = stats_manager.get_summary_statistics()
                            summary_df = pd.DataFrame([summary])
                            summary_df.to_excel(writer, index=False, sheet_name='Сводка')
                        
                        excel_data = output.getvalue()
                        st.download_button(
                            label="📥 Скачать Excel",
                            data=excel_data,
                            file_name=f"{filename}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                        )
                    elif export_format == "JSON":
                        json_data = df_export.to_json(orient='records', indent=2, force_ascii=False)
                        st.download_button(
                            label="📥 Скачать JSON",
                            data=json_data,
                            file_name=f"{filename}.json",
                            mime="application/json"
                        )
                    
                    st.success(f"✅ Файл готов к скачиванию! Найдено записей: {len(results)}")
                else:
                    st.warning("⚠️ Нет данных для экспорта в выбранном периоде")
                    
            except Exception as e:
                st.error(f"❌ Ошибка при создании файла: {str(e)}")

def main():
    """Главная функция дашборда."""
    init_dashboard()
    
    # Заголовок
    st.markdown('<h1 class="main-header">🚗 AiCAR Analytics Dashboard</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Инициализация менеджера статистики
    try:
        stats_manager = StatisticsManager()
    except Exception as e:
        st.error(f"❌ Ошибка подключения к базе данных: {str(e)}")
        st.stop()
    
    # Боковая панель с настройками
    with st.sidebar:
        st.header("⚙️ Настройки")
        
        # Период для анализа
        analysis_days = st.slider(
            "Период анализа (дни)",
            min_value=7,
            max_value=365,
            value=30,
            step=7
        )
        
        # Автообновление
        auto_refresh = st.checkbox("🔄 Автообновление (30 сек)", value=False)
        
        if auto_refresh:
            st.rerun()
        
        st.markdown("---")
        st.markdown("**📊 Статистика базы данных**")
        
        # Информация о базе данных
        try:
            summary = stats_manager.get_summary_statistics()
            st.metric("Всего записей", summary['total_analyses'])
            st.metric("За неделю", summary['recent_analyses_7days'])
        except:
            st.error("Ошибка загрузки статистики")
    
    # Основной контент
    # Сводные метрики
    display_summary_metrics(stats_manager)
    
    st.markdown("---")
    
    # Графики распределения
    create_distribution_charts(stats_manager)
    
    st.markdown("---")
    
    # Временные ряды
    create_time_series_chart(stats_manager, days=analysis_days)
    
    st.markdown("---")
    
    # Анализ уверенности
    create_confidence_analysis(stats_manager)
    
    st.markdown("---")
    
    # Таблица последних анализов
    create_recent_analyses_table(stats_manager)
    
    st.markdown("---")
    
    # Секция экспорта
    create_export_section(stats_manager)
    
    # Футер
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666; margin-top: 2rem;'>"
        "🚗 AiCAR Analytics Dashboard | Powered by Streamlit & AI"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()