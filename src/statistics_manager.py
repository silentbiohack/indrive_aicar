#!/usr/bin/env python3
"""
Система управления статистикой анализов автомобилей.
Включает сбор, хранение и анализ данных о проведенных анализах.
"""

import sqlite3
import json
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import os
from pathlib import Path
import numpy as np
from dataclasses import dataclass, asdict
import uuid

@dataclass
class AnalysisResult:
    """Структура данных для результата анализа."""
    id: str
    timestamp: datetime
    image_path: str
    image_name: str
    cleanliness_prediction: str
    cleanliness_confidence: float
    cleanliness_probabilities: Dict[str, float]
    integrity_prediction: str
    integrity_confidence: float
    integrity_probabilities: Dict[str, float]
    overall_condition: str
    processing_time: float
    model_version: str
    user_feedback: Optional[str] = None
    notes: Optional[str] = None

class StatisticsManager:
    """Менеджер для управления статистикой анализов."""
    
    def __init__(self, db_path: str = "data/statistics.db"):
        self.db_path = db_path
        self.ensure_db_directory()
        self.init_database()
        
    def ensure_db_directory(self):
        """Создает директорию для базы данных если она не существует."""
        db_dir = Path(self.db_path).parent
        db_dir.mkdir(parents=True, exist_ok=True)
        
    def init_database(self):
        """Инициализация базы данных."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Таблица результатов анализов
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS analysis_results (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    image_name TEXT NOT NULL,
                    cleanliness_prediction TEXT NOT NULL,
                    cleanliness_confidence REAL NOT NULL,
                    cleanliness_probabilities TEXT NOT NULL,
                    integrity_prediction TEXT NOT NULL,
                    integrity_confidence REAL NOT NULL,
                    integrity_probabilities TEXT NOT NULL,
                    overall_condition TEXT NOT NULL,
                    processing_time REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    user_feedback TEXT,
                    notes TEXT
                )
            """)
            
            # Таблица ежедневной статистики
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS daily_stats (
                    date TEXT PRIMARY KEY,
                    total_analyses INTEGER DEFAULT 0,
                    clean_count INTEGER DEFAULT 0,
                    dirty_count INTEGER DEFAULT 0,
                    intact_count INTEGER DEFAULT 0,
                    damaged_count INTEGER DEFAULT 0,
                    avg_processing_time REAL DEFAULT 0,
                    avg_cleanliness_confidence REAL DEFAULT 0,
                    avg_integrity_confidence REAL DEFAULT 0
                )
            """)
            
            # Таблица настроек
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
            """)
            
            conn.commit()
            
    def save_analysis_result(self, result: AnalysisResult) -> bool:
        """Сохранение результата анализа."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    INSERT OR REPLACE INTO analysis_results (
                        id, timestamp, image_path, image_name,
                        cleanliness_prediction, cleanliness_confidence, cleanliness_probabilities,
                        integrity_prediction, integrity_confidence, integrity_probabilities,
                        overall_condition, processing_time, model_version, user_feedback, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    result.id,
                    result.timestamp.isoformat(),
                    result.image_path,
                    result.image_name,
                    result.cleanliness_prediction,
                    result.cleanliness_confidence,
                    json.dumps(result.cleanliness_probabilities),
                    result.integrity_prediction,
                    result.integrity_confidence,
                    json.dumps(result.integrity_probabilities),
                    result.overall_condition,
                    result.processing_time,
                    result.model_version,
                    result.user_feedback,
                    result.notes
                ))
                
                conn.commit()
                
                # Обновляем ежедневную статистику
                self._update_daily_stats(result)
                
                return True
                
        except Exception as e:
            print(f"Ошибка при сохранении результата: {e}")
            return False
            
    def _update_daily_stats(self, result: AnalysisResult):
        """Обновление ежедневной статистики."""
        date_str = result.timestamp.date().isoformat()
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Получаем текущую статистику за день
            cursor.execute(
                "SELECT * FROM daily_stats WHERE date = ?", (date_str,)
            )
            current_stats = cursor.fetchone()
            
            if current_stats:
                # Обновляем существующую статистику
                total_analyses = current_stats[1] + 1
                clean_count = current_stats[2] + (1 if result.cleanliness_prediction == 'Чистый' else 0)
                dirty_count = current_stats[3] + (1 if result.cleanliness_prediction == 'Грязный' else 0)
                intact_count = current_stats[4] + (1 if result.integrity_prediction == 'Целый' else 0)
                damaged_count = current_stats[5] + (1 if result.integrity_prediction == 'Поврежденный' else 0)
                
                # Пересчитываем средние значения
                avg_processing_time = (current_stats[6] * current_stats[1] + result.processing_time) / total_analyses
                avg_cleanliness_confidence = (current_stats[7] * current_stats[1] + result.cleanliness_confidence) / total_analyses
                avg_integrity_confidence = (current_stats[8] * current_stats[1] + result.integrity_confidence) / total_analyses
                
                cursor.execute("""
                    UPDATE daily_stats SET
                        total_analyses = ?, clean_count = ?, dirty_count = ?,
                        intact_count = ?, damaged_count = ?, avg_processing_time = ?,
                        avg_cleanliness_confidence = ?, avg_integrity_confidence = ?
                    WHERE date = ?
                """, (
                    total_analyses, clean_count, dirty_count, intact_count, damaged_count,
                    avg_processing_time, avg_cleanliness_confidence, avg_integrity_confidence, date_str
                ))
            else:
                # Создаем новую запись
                clean_count = 1 if result.cleanliness_prediction == 'Чистый' else 0
                dirty_count = 1 if result.cleanliness_prediction == 'Грязный' else 0
                intact_count = 1 if result.integrity_prediction == 'Целый' else 0
                damaged_count = 1 if result.integrity_prediction == 'Поврежденный' else 0
                
                cursor.execute("""
                    INSERT INTO daily_stats (
                        date, total_analyses, clean_count, dirty_count,
                        intact_count, damaged_count, avg_processing_time,
                        avg_cleanliness_confidence, avg_integrity_confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    date_str, 1, clean_count, dirty_count, intact_count, damaged_count,
                    result.processing_time, result.cleanliness_confidence, result.integrity_confidence
                ))
            
            conn.commit()
            
    def get_analysis_results(self, limit: Optional[int] = None, 
                           start_date: Optional[datetime] = None,
                           end_date: Optional[datetime] = None) -> List[AnalysisResult]:
        """Получение результатов анализов с фильтрацией."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            query = "SELECT * FROM analysis_results"
            params = []
            
            if start_date or end_date:
                query += " WHERE"
                conditions = []
                
                if start_date:
                    conditions.append(" timestamp >= ?")
                    params.append(start_date.isoformat())
                    
                if end_date:
                    conditions.append(" timestamp <= ?")
                    params.append(end_date.isoformat())
                    
                query += " AND".join(conditions)
                
            query += " ORDER BY timestamp DESC"
            
            if limit:
                query += " LIMIT ?"
                params.append(limit)
                
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            results = []
            for row in rows:
                result = AnalysisResult(
                    id=row[0],
                    timestamp=datetime.fromisoformat(row[1]),
                    image_path=row[2],
                    image_name=row[3],
                    cleanliness_prediction=row[4],
                    cleanliness_confidence=row[5],
                    cleanliness_probabilities=json.loads(row[6]),
                    integrity_prediction=row[7],
                    integrity_confidence=row[8],
                    integrity_probabilities=json.loads(row[9]),
                    overall_condition=row[10],
                    processing_time=row[11],
                    model_version=row[12],
                    user_feedback=row[13],
                    notes=row[14]
                )
                results.append(result)
                
            return results
            
    def get_daily_statistics(self, days: int = 30) -> pd.DataFrame:
        """Получение ежедневной статистики за указанное количество дней."""
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days)
        
        with sqlite3.connect(self.db_path) as conn:
            query = """
                SELECT * FROM daily_stats 
                WHERE date >= ? AND date <= ?
                ORDER BY date DESC
            """
            
            df = pd.read_sql_query(query, conn, params=[start_date.isoformat(), end_date.isoformat()])
            return df
            
    def get_summary_statistics(self) -> Dict:
        """Получение сводной статистики."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Общая статистика
            cursor.execute("SELECT COUNT(*) FROM analysis_results")
            total_analyses = cursor.fetchone()[0]
            
            # Статистика по чистоте
            cursor.execute("""
                SELECT cleanliness_prediction, COUNT(*) 
                FROM analysis_results 
                GROUP BY cleanliness_prediction
            """)
            cleanliness_stats = dict(cursor.fetchall())
            
            # Статистика по целостности
            cursor.execute("""
                SELECT integrity_prediction, COUNT(*) 
                FROM analysis_results 
                GROUP BY integrity_prediction
            """)
            integrity_stats = dict(cursor.fetchall())
            
            # Средние значения уверенности
            cursor.execute("""
                SELECT AVG(cleanliness_confidence), AVG(integrity_confidence), AVG(processing_time)
                FROM analysis_results
            """)
            avg_stats = cursor.fetchone()
            
            # Статистика за последние 7 дней
            week_ago = (datetime.now() - timedelta(days=7)).isoformat()
            cursor.execute("""
                SELECT COUNT(*) FROM analysis_results 
                WHERE timestamp >= ?
            """, (week_ago,))
            recent_analyses = cursor.fetchone()[0]
            
            return {
                'total_analyses': total_analyses,
                'cleanliness_distribution': cleanliness_stats,
                'integrity_distribution': integrity_stats,
                'avg_cleanliness_confidence': avg_stats[0] or 0,
                'avg_integrity_confidence': avg_stats[1] or 0,
                'avg_processing_time': avg_stats[2] or 0,
                'recent_analyses_7days': recent_analyses
            }
            
    def export_to_csv(self, filepath: str, start_date: Optional[datetime] = None,
                     end_date: Optional[datetime] = None) -> bool:
        """Экспорт данных в CSV файл."""
        try:
            results = self.get_analysis_results(start_date=start_date, end_date=end_date)
            
            # Преобразуем в DataFrame
            data = []
            for result in results:
                row = asdict(result)
                # Преобразуем словари в строки JSON
                row['cleanliness_probabilities'] = json.dumps(row['cleanliness_probabilities'])
                row['integrity_probabilities'] = json.dumps(row['integrity_probabilities'])
                data.append(row)
                
            df = pd.DataFrame(data)
            df.to_csv(filepath, index=False, encoding='utf-8')
            return True
            
        except Exception as e:
            print(f"Ошибка при экспорте в CSV: {e}")
            return False
            
    def export_to_json(self, filepath: str, start_date: Optional[datetime] = None,
                      end_date: Optional[datetime] = None) -> bool:
        """Экспорт данных в JSON файл."""
        try:
            results = self.get_analysis_results(start_date=start_date, end_date=end_date)
            
            # Преобразуем в сериализуемый формат
            data = []
            for result in results:
                row = asdict(result)
                row['timestamp'] = result.timestamp.isoformat()
                data.append(row)
                
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                
            return True
            
        except Exception as e:
            print(f"Ошибка при экспорте в JSON: {e}")
            return False
            
    def add_user_feedback(self, analysis_id: str, feedback: str, notes: Optional[str] = None) -> bool:
        """Добавление обратной связи пользователя."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    UPDATE analysis_results 
                    SET user_feedback = ?, notes = ?
                    WHERE id = ?
                """, (feedback, notes, analysis_id))
                
                conn.commit()
                return cursor.rowcount > 0
                
        except Exception as e:
            print(f"Ошибка при добавлении обратной связи: {e}")
            return False
            
    def get_model_performance_metrics(self) -> Dict:
        """Получение метрик производительности модели."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Распределение уверенности
            cursor.execute("""
                SELECT 
                    AVG(CASE WHEN cleanliness_confidence >= 0.9 THEN 1 ELSE 0 END) as high_conf_clean,
                    AVG(CASE WHEN integrity_confidence >= 0.9 THEN 1 ELSE 0 END) as high_conf_integrity,
                    AVG(CASE WHEN cleanliness_confidence < 0.5 THEN 1 ELSE 0 END) as low_conf_clean,
                    AVG(CASE WHEN integrity_confidence < 0.5 THEN 1 ELSE 0 END) as low_conf_integrity
                FROM analysis_results
            """)
            
            confidence_stats = cursor.fetchone()
            
            return {
                'high_confidence_cleanliness_ratio': confidence_stats[0] or 0,
                'high_confidence_integrity_ratio': confidence_stats[1] or 0,
                'low_confidence_cleanliness_ratio': confidence_stats[2] or 0,
                'low_confidence_integrity_ratio': confidence_stats[3] or 0
            }

def create_analysis_result(image_path: str, predictions: Dict, processing_time: float, 
                          model_version: str = "ultimate_v1.0") -> AnalysisResult:
    """Создание объекта результата анализа из предсказаний модели."""
    
    # Определяем общее состояние
    clean_pred = predictions.get('cleanliness_prediction', 0)
    intact_pred = predictions.get('integrity_prediction', 0)
    
    if clean_pred == 0 and intact_pred == 0:  # Чистый и целый
        overall_condition = "Отличное"
    elif clean_pred == 0 and intact_pred == 1:  # Чистый но поврежденный
        overall_condition = "Требует ремонта"
    elif clean_pred == 1 and intact_pred == 0:  # Грязный но целый
        overall_condition = "Требует мойки"
    else:  # Грязный и поврежденный
        overall_condition = "Требует внимания"
    
    # Преобразуем предсказания в текст
    cleanliness_text = "Чистый" if clean_pred == 0 else "Грязный"
    integrity_text = "Целый" if intact_pred == 0 else "Поврежденный"
    
    return AnalysisResult(
        id=str(uuid.uuid4()),
        timestamp=datetime.now(),
        image_path=image_path,
        image_name=os.path.basename(image_path),
        cleanliness_prediction=cleanliness_text,
        cleanliness_confidence=float(predictions.get('cleanliness_confidence', 0)),
        cleanliness_probabilities={
            "Чистый": float(predictions.get('cleanliness_probabilities', [0, 0])[0]),
            "Грязный": float(predictions.get('cleanliness_probabilities', [0, 0])[1])
        },
        integrity_prediction=integrity_text,
        integrity_confidence=float(predictions.get('integrity_confidence', 0)),
        integrity_probabilities={
            "Целый": float(predictions.get('integrity_probabilities', [0, 0])[0]),
            "Поврежденный": float(predictions.get('integrity_probabilities', [0, 0])[1])
        },
        overall_condition=overall_condition,
        processing_time=processing_time,
        model_version=model_version
    )

if __name__ == "__main__":
    # Тестирование системы статистики
    stats_manager = StatisticsManager()
    
    # Создаем тестовый результат
    test_predictions = {
        'cleanliness_prediction': 0,
        'integrity_prediction': 1,
        'cleanliness_confidence': 0.95,
        'integrity_confidence': 0.87,
        'cleanliness_probabilities': [0.95, 0.05],
        'integrity_probabilities': [0.13, 0.87]
    }
    
    test_result = create_analysis_result(
        "test_images/car1.jpg", 
        test_predictions, 
        1.23
    )
    
    # Сохраняем результат
    success = stats_manager.save_analysis_result(test_result)
    print(f"Результат сохранен: {success}")
    
    # Получаем статистику
    summary = stats_manager.get_summary_statistics()
    print(f"Сводная статистика: {summary}")
    
    print("Тестирование системы статистики завершено успешно!")