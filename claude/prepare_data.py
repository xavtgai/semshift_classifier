"""
Подготовка данных для обучения классификатора семантических переходов.
"""

import pandas as pd
import numpy as np
from pathlib import Path

def prepare_expert_data(filepath, min_experts=1, exclude_trash=True):
    """
    Подготовка данных с экспертными оценками.
    
    Параметры:
    -----------
    filepath : str
        Путь к CSV файлу с экспертными оценками
    min_experts : int
        Минимальное количество экспертов для учета примера
    exclude_trash : bool
        Исключать ли примеры с trash > 0
    
    Возвращает:
    -----------
    DataFrame с колонками: source, target, score, weight
    """
    df = pd.read_csv(filepath)
    
    print(f"Загружено {len(df)} записей из экспертных оценок")
    
    data = []
    for _, row in df.iterrows():
        # Пропускаем мусор
        if exclude_trash and row['trash'] > 0:
            continue
        
        total = row['good'] + row['bad'] + row['strange']
        
        # Минимальный порог экспертов
        if total < min_experts:
            continue
        
        # Score от 0 до 1
        # good = 1, bad = 0, strange = 0.5
        score = (row['good'] + 0.5 * row['strange']) / total
        weight = total  # вес = количество экспертов
        
        data.append({
            'source': row['source'],
            'target': row['target'],
            'score': score,
            'weight': weight,
            'dataset': 'expert'
        })
    
    result = pd.DataFrame(data)
    print(f"После фильтрации: {len(result)} записей")
    print(f"Распределение score:")
    print(result['score'].describe())
    print(f"\nХорошие (score >= 0.7): {len(result[result['score'] >= 0.7])}")
    print(f"Средние (0.3 < score < 0.7): {len(result[(result['score'] > 0.3) & (result['score'] < 0.7)])}")
    print(f"Плохие (score <= 0.3): {len(result[result['score'] <= 0.3])}\n")
    
    return result


def prepare_datsemshift_pairs(filepath):
    """
    Подготовка данных из базы datsemshift (пары переходов).
    Файл в формате: source\ttarget
    
    Параметры:
    -----------
    filepath : str
        Путь к TXT файлу с парами переходов (разделитель - табуляция)
    
    Возвращает:
    -----------
    DataFrame с колонками: source, target, score, weight
    """
    df = pd.read_csv(filepath, sep='\t', header=None, names=['source', 'target'])
    
    print(f"Загружено {len(df)} пар из datsemshift")
    
    result = pd.DataFrame({
        'source': df['source'],
        'target': df['target'],
        'score': 1.0,
        'weight': 1.0,
        'dataset': 'datsemshift_pairs'
    })
    
    return result


def prepare_datsemshift_realizations(filepath):
    """
    Подготовка данных из реализаций переходов в языках.
    Файл в формате: source\ttarget
    
    Параметры:
    -----------
    filepath : str
        Путь к TXT файлу с реализациями
    
    Возвращает:
    -----------
    DataFrame с колонками: source, target, score, weight
    """
    # Читаем файл построчно, чтобы обработать проблемные строки
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            # Разбиваем по табуляции
            parts = line.split('\t')
            
            if len(parts) < 2:
                print(f"Предупреждение: строка {line_num} имеет меньше 2 полей, пропускаем")
                continue
            
            # Первое поле - source, остальные объединяем в target
            source = parts[0].replace('\\', '').strip()  # убираем обратные слеши
            target = '\t'.join(parts[1:]).replace('\\', '').strip()  # объединяем и убираем слеши
            
            # Пропускаем пустые значения
            if not source or not target:
                continue
            
            data.append({'source': source, 'target': target})
    
    df = pd.DataFrame(data)
    
    print(f"Загружено {len(df)} реализаций из datsemshift")
    
    result = pd.DataFrame({
        'source': df['source'],
        'target': df['target'],
        'score': 1.0,
        'weight': 0.7,  # чуть меньший вес, т.к. это производные от основных пар
        'dataset': 'datsemshift_realizations'
    })
    
    return result


def combine_datasets(expert_df, pairs_df, realizations_df, remove_duplicates=True):
    """
    Объединение всех датасетов.
    
    Параметры:
    -----------
    expert_df, pairs_df, realizations_df : DataFrame
        Подготовленные датасеты
    remove_duplicates : bool
        Удалять ли дубликаты (берем версию с максимальным весом)
    
    Возвращает:
    -----------
    DataFrame с объединенными данными
    """
    all_data = pd.concat([expert_df, pairs_df, realizations_df], ignore_index=True)
    
    print(f"\nВсего записей до дедупликации: {len(all_data)}")
    
    if remove_duplicates:
        # Сортируем по весу (убывание) и берем первую запись для каждой пары
        all_data = all_data.sort_values('weight', ascending=False)
        all_data = all_data.drop_duplicates(subset=['source', 'target'], keep='first')
        all_data = all_data.reset_index(drop=True)
        
        print(f"После дедупликации: {len(all_data)}")
    
    print(f"\nИтоговое распределение по датасетам:")
    print(all_data['dataset'].value_counts())
    
    print(f"\nИтоговое распределение score:")
    print(all_data['score'].describe())
    
    return all_data


def save_prepared_data(df, output_path):
    """Сохранение подготовленных данных."""
    df.to_csv(output_path, index=False)
    print(f"\nДанные сохранены в {output_path}")


if __name__ == "__main__":
    # Пути к файлам (измените на ваши)
    EXPERT_FILE = "marks.csv"
    PAIRS_FILE = "all_shifts.txt"
    REALIZATIONS_FILE = "all_realizations.txt"
    OUTPUT_FILE = "prepared_data.csv"
    
    print("=" * 80)
    print("ПОДГОТОВКА ДАННЫХ ДЛЯ ОБУЧЕНИЯ КЛАССИФИКАТОРА")
    print("=" * 80)
    
    # Подготовка каждого датасета
    print("\n1. Экспертные оценки:")
    print("-" * 80)
    expert_df = prepare_expert_data(EXPERT_FILE, min_experts=3, exclude_trash=True)
    
    print("\n2. Пары переходов из datsemshift:")
    print("-" * 80)
    pairs_df = prepare_datsemshift_pairs(PAIRS_FILE)
    
    print("\n3. Реализации переходов:")
    print("-" * 80)
    realizations_df = prepare_datsemshift_realizations(REALIZATIONS_FILE)
    
    # Объединение
    print("\n4. Объединение датасетов:")
    print("-" * 80)
    all_data = combine_datasets(expert_df, pairs_df, realizations_df, remove_duplicates=True)
    
    # Сохранение
    save_prepared_data(all_data, OUTPUT_FILE)
    
    print("\n" + "=" * 80)
    print("ГОТОВО!")
    print("=" * 80)
