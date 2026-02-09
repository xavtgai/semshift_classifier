"""
Анализ ошибок классификатора семантических переходов.
"""

import pandas as pd
import numpy as np
import pickle
from train_classifier import load_model
from extract_features import load_features

def analyze_errors(df, y_true, y_pred, weights, top_n=50):
    """
    Подробный анализ ошибок модели.
    
    Параметры:
    -----------
    df : DataFrame с исходными данными
    y_true : истинные значения
    y_pred : предсказания модели
    weights : веса примеров
    top_n : сколько примеров показывать
    """
    # Создаем DataFrame для анализа
    analysis_df = df.copy()
    analysis_df['y_true'] = y_true
    analysis_df['y_pred'] = y_pred
    analysis_df['error'] = np.abs(y_true - y_pred)
    analysis_df['weight'] = weights
    
    print("=" * 100)
    print("АНАЛИЗ ОШИБОК")
    print("=" * 100)
    
    # 1. Общая статистика ошибок
    print("\n1. ОБЩАЯ СТАТИСТИКА ОШИБОК")
    print("-" * 100)
    print(f"Средняя ошибка: {analysis_df['error'].mean():.4f}")
    print(f"Медианная ошибка: {analysis_df['error'].median():.4f}")
    print(f"Максимальная ошибка: {analysis_df['error'].max():.4f}")
    print(f"Std ошибки: {analysis_df['error'].std():.4f}")
    
    # 2. Плохие переходы, которые модель считает хорошими (FALSE POSITIVES)
    print(f"\n2. ЛОЖНОПОЛОЖИТЕЛЬНЫЕ: Плохие переходы (y_true < 0.3), которые модель считает хорошими (y_pred > 0.7)")
    print("-" * 100)
    false_positives = analysis_df[(analysis_df['y_true'] < 0.3) & (analysis_df['y_pred'] > 0.7)]
    false_positives = false_positives.sort_values('error', ascending=False)
    
    if len(false_positives) > 0:
        print(f"Найдено {len(false_positives)} ложноположительных примеров\n")
        print(false_positives[['source', 'target', 'y_true', 'y_pred', 'error', 'dataset']].head(top_n).to_string(index=False))
    else:
        print("Ложноположительных примеров не найдено!")
    
    # 3. Хорошие переходы, которые модель считает плохими (FALSE NEGATIVES)
    print(f"\n3. ЛОЖНООТРИЦАТЕЛЬНЫЕ: Хорошие переходы (y_true > 0.7), которые модель считает плохими (y_pred < 0.3)")
    print("-" * 100)
    false_negatives = analysis_df[(analysis_df['y_true'] > 0.7) & (analysis_df['y_pred'] < 0.3)]
    false_negatives = false_negatives.sort_values('error', ascending=False)
    
    if len(false_negatives) > 0:
        print(f"Найдено {len(false_negatives)} ложноотрицательных примеров\n")
        print(false_negatives[['source', 'target', 'y_true', 'y_pred', 'error', 'dataset']].head(top_n).to_string(index=False))
    else:
        print("Ложноотрицательных примеров не найдено!")
    
    # 4. Наибольшие ошибки в средней зоне
    print(f"\n4. НАИБОЛЬШИЕ ОШИБКИ В СРЕДНЕЙ ЗОНЕ (0.3 < y_true < 0.7)")
    print("-" * 100)
    middle_errors = analysis_df[(analysis_df['y_true'] >= 0.3) & (analysis_df['y_true'] <= 0.7)]
    middle_errors = middle_errors.sort_values('error', ascending=False)
    
    if len(middle_errors) > 0:
        print(f"Найдено {len(middle_errors)} примеров в средней зоне\n")
        print(middle_errors[['source', 'target', 'y_true', 'y_pred', 'error', 'dataset']].head(top_n).to_string(index=False))
    else:
        print("Примеров в средней зоне не найдено!")
    
    # 5. Топ ошибок по весу
    print(f"\n5. ТОП ОШИБОК С ВЫСОКИМ ВЕСОМ (weighted error)")
    print("-" * 100)
    analysis_df['weighted_error'] = analysis_df['error'] * analysis_df['weight']
    top_weighted = analysis_df.sort_values('weighted_error', ascending=False)
    print(top_weighted[['source', 'target', 'y_true', 'y_pred', 'error', 'weight', 'weighted_error', 'dataset']].head(top_n).to_string(index=False))
    
    # 6. Анализ по датасетам
    print(f"\n6. ОШИБКИ ПО ДАТАСЕТАМ")
    print("-" * 100)
    dataset_errors = analysis_df.groupby('dataset').agg({
        'error': ['mean', 'median', 'std', 'count'],
        'weighted_error': 'sum'
    }).round(4)
    print(dataset_errors)
    
    # 7. Распределение ошибок по диапазонам истинных значений
    print(f"\n7. ОШИБКИ ПО ДИАПАЗОНАМ ИСТИННЫХ ЗНАЧЕНИЙ")
    print("-" * 100)
    
    bins = [0, 0.3, 0.5, 0.7, 1.0]
    labels = ['0.0-0.3 (плохие)', '0.3-0.5 (сомнительные)', '0.5-0.7 (средние)', '0.7-1.0 (хорошие)']
    analysis_df['y_true_bin'] = pd.cut(analysis_df['y_true'], bins=bins, labels=labels)
    
    bin_errors = analysis_df.groupby('y_true_bin').agg({
        'error': ['mean', 'median', 'std', 'count']
    }).round(4)
    print(bin_errors)
    
    # Сохраняем полный анализ
    analysis_df.to_csv('error_analysis.csv', index=False)
    print(f"\nПолный анализ сохранен в error_analysis.csv")
    
    return analysis_df


def show_examples_by_category(analysis_df, n_examples=10):
    """Показывает примеры из разных категорий."""
    
    print("\n" + "=" * 100)
    print("ПРИМЕРЫ ИЗ РАЗНЫХ КАТЕГОРИЙ")
    print("=" * 100)
    
    # 1. Идеальные предсказания
    print("\n1. ИДЕАЛЬНЫЕ ПРЕДСКАЗАНИЯ (error < 0.05)")
    print("-" * 100)
    perfect = analysis_df[analysis_df['error'] < 0.05].sample(min(n_examples, len(analysis_df[analysis_df['error'] < 0.05])))
    print(perfect[['source', 'target', 'y_true', 'y_pred', 'error']].to_string(index=False))
    
    # 2. Очевидно хорошие (модель уверенно определила)
    print("\n2. ХОРОШО РАСПОЗНАННЫЕ ХОРОШИЕ ПЕРЕХОДЫ (y_true > 0.8, y_pred > 0.8)")
    print("-" * 100)
    good_recognized = analysis_df[(analysis_df['y_true'] > 0.8) & (analysis_df['y_pred'] > 0.8)].sample(min(n_examples, len(analysis_df[(analysis_df['y_true'] > 0.8) & (analysis_df['y_pred'] > 0.8)])))
    print(good_recognized[['source', 'target', 'y_true', 'y_pred']].to_string(index=False))
    
    # 3. Очевидно плохие (модель уверенно определила)
    print("\n3. ХОРОШО РАСПОЗНАННЫЕ ПЛОХИЕ ПЕРЕХОДЫ (y_true < 0.2, y_pred < 0.2)")
    print("-" * 100)
    bad_recognized = analysis_df[(analysis_df['y_true'] < 0.2) & (analysis_df['y_pred'] < 0.2)].sample(min(n_examples, len(analysis_df[(analysis_df['y_true'] < 0.2) & (analysis_df['y_pred'] < 0.2)])))
    if len(bad_recognized) > 0:
        print(bad_recognized[['source', 'target', 'y_true', 'y_pred']].to_string(index=False))
    else:
        print("Нет примеров в этой категории")


def confusion_matrix_analysis(y_true, y_pred, threshold=0.5):
    """Анализ матрицы ошибок для бинарной классификации."""
    
    y_true_bin = (y_true > threshold).astype(int)
    y_pred_bin = (y_pred > threshold).astype(int)
    
    tp = np.sum((y_true_bin == 1) & (y_pred_bin == 1))
    tn = np.sum((y_true_bin == 0) & (y_pred_bin == 0))
    fp = np.sum((y_true_bin == 0) & (y_pred_bin == 1))
    fn = np.sum((y_true_bin == 1) & (y_pred_bin == 0))
    
    print("\n" + "=" * 100)
    print(f"МАТРИЦА ОШИБОК (порог = {threshold})")
    print("=" * 100)
    print(f"\nTrue Positives: {tp}")
    print(f"True Negatives: {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\nPrecision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Accuracy: {(tp + tn) / (tp + tn + fp + fn):.4f}")


if __name__ == "__main__":
    # Параметры
    DATA_FILE = "prepared_data.csv"
    MODEL_FILE = "semantic_shift_classifier.pkl"
    FEATURES_PREFIX = "features"
    
    print("=" * 100)
    print("АНАЛИЗ ОШИБОК МОДЕЛИ")
    print("=" * 100)
    
    # 1. Загрузка данных и модели
    print("\n1. Загрузка данных и модели...")
    print("-" * 100)
    
    df = pd.read_csv(DATA_FILE)
    model = load_model(MODEL_FILE)
    X_embeddings, X_features, feature_names = load_features(FEATURES_PREFIX)
    
    X = np.hstack([X_embeddings, X_features])
    y = df['score'].values
    weights = df['weight'].values
    
    print(f"Загружено {len(df)} записей")
    
    # 2. Получение предсказаний
    print("\n2. Получение предсказаний...")
    print("-" * 100)
    
    y_pred = model.predict(X)
    y_pred = np.clip(y_pred, 0, 1)
    
    # 3. Анализ ошибок
    analysis_df = analyze_errors(df, y, y_pred, weights, top_n=30)
    
    # 4. Показываем примеры
    show_examples_by_category(analysis_df, n_examples=10)
    
    # 5. Матрица ошибок
    confusion_matrix_analysis(y, y_pred, threshold=0.5)
    
    print("\n" + "=" * 100)
    print("АНАЛИЗ ЗАВЕРШЕН!")
    print("=" * 100)
