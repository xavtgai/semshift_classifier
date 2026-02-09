"""
Обработка файла полисемии с использованием обученной modern classifier.
"""

import pandas as pd
import numpy as np
from use_modern_classifier import ModernSemanticShiftClassifier
from tqdm import tqdm
import sys


def process_polysemy_file_modern(
    input_file,
    output_file,
    model_path='best_modern_classifier.pt',
    model_name='intfloat/multilingual-e5-large',
    threshold=0.5,
    skip_header_lines=2
):
    """
    Обработка файла с многозначными словами современным классификатором.
    
    Параметры:
    -----------
    input_file : str
        Входной файл (формат: word \t meaning1 \t meaning2)
    output_file : str
        Выходной файл с результатами
    model_path : str
        Путь к обученной модели
    model_name : str
        Название encoder (ВАЖНО: должно совпадать с обучением!)
    threshold : float
        Порог для бинарной классификации
    skip_header_lines : int
        Количество строк заголовка
    """
    print("=" * 80)
    print("ОЦЕНКА СЕМАНТИЧЕСКИХ ПЕРЕХОДОВ (MODERN CLASSIFIER)")
    print("=" * 80)
    
    # Загрузка данных
    print(f"\nЗагрузка данных из {input_file}...")
    
    data = []
    skipped_lines = 0
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if line_num <= skip_header_lines:
                continue
            
            line = line.strip()
            if not line:
                continue
            
            parts = line.split('\t')
            
            if len(parts) < 3:
                skipped_lines += 1
                continue
            
            word = parts[0].strip()
            meaning1 = parts[1].strip()
            meaning2 = parts[2].strip()
            extra = '\t'.join(parts[3:]) if len(parts) > 3 else ''
            
            data.append({
                'word': word,
                'meaning1': meaning1,
                'meaning2': meaning2,
                'extra': extra,
                'line_num': line_num
            })
    
    print(f"Загружено {len(data)} пар")
    if skipped_lines > 0:
        print(f"Пропущено {skipped_lines} строк")
    
    # Инициализация классификатора
    print(f"\nИнициализация классификатора...")
    print(f"  Модель: {model_path}")
    print(f"  Encoder: {model_name}")
    
    classifier = ModernSemanticShiftClassifier(
        model_path=model_path,
        model_name=model_name
    )
    
    # Получение предсказаний батчами (быстрее!)
    print("\nПолучение предсказаний...")
    
    pairs = [(item['meaning1'], item['meaning2']) for item in data]
    scores = classifier.predict_batch(pairs, batch_size=32, show_progress=True)
    
    # Добавляем результаты
    df = pd.DataFrame(data)
    df['score'] = scores
    df['is_good'] = scores >= threshold
    
    # Интерпретация
    def interpret_score(score):
        if score >= 0.8:
            return "отличный"
        elif score >= 0.6:
            return "хороший"
        elif score >= 0.4:
            return "сомнительный"
        elif score >= 0.2:
            return "плохой"
        else:
            return "очень плохой"
    
    df['interpretation'] = df['score'].apply(interpret_score)
    
    # Сохранение
    print(f"\nСохранение результатов в {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("word\tmeaning1\tmeaning2\tscore\tis_good\tinterpretation\n")
        
        for _, row in df.iterrows():
            f.write(f"{row['word']}\t{row['meaning1']}\t{row['meaning2']}\t"
                   f"{row['score']:.4f}\t{row['is_good']}\t{row['interpretation']}\n")
    
    print(f"Результаты сохранены!")
    
    # Статистика
    print_statistics(df, threshold)
    
    # Сохранение сводного отчета
    summary_file = output_file.replace('.txt', '_summary.txt')
    save_summary_report(df, summary_file, threshold)
    
    return df


def print_statistics(df, threshold):
    """Вывод статистики."""
    print("\n" + "=" * 80)
    print("СТАТИСТИКА")
    print("=" * 80)
    
    print(f"\nВсего пар: {len(df)}")
    
    print(f"\nРаспределение по score:")
    print(df['score'].describe())
    
    print(f"\nБинарная классификация (порог {threshold}):")
    n_good = df['is_good'].sum()
    n_bad = len(df) - n_good
    print(f"  Хорошие переходы (>= {threshold}): {n_good} ({n_good/len(df)*100:.1f}%)")
    print(f"  Плохие переходы (< {threshold}): {n_bad} ({n_bad/len(df)*100:.1f}%)")
    
    print(f"\nРаспределение по интерпретации:")
    print(df['interpretation'].value_counts().sort_index())
    
    # Топы
    print("\n" + "=" * 80)
    print("ТОП-10 ХОРОШИХ ПЕРЕХОДОВ")
    print("=" * 80)
    top_good = df.nlargest(10, 'score')[['word', 'meaning1', 'meaning2', 'score']]
    for _, row in top_good.iterrows():
        print(f"{row['score']:.4f}  {row['word']:<20}  {row['meaning1']} → {row['meaning2']}")
    
    print("\n" + "=" * 80)
    print("ТОП-10 ПЛОХИХ ПЕРЕХОДОВ")
    print("=" * 80)
    top_bad = df.nsmallest(10, 'score')[['word', 'meaning1', 'meaning2', 'score']]
    for _, row in top_bad.iterrows():
        print(f"{row['score']:.4f}  {row['word']:<20}  {row['meaning1']} → {row['meaning2']}")
    
    # Пограничные случаи
    print("\n" + "=" * 80)
    print("ПОГРАНИЧНЫЕ СЛУЧАИ (около порога 0.5)")
    print("=" * 80)
    df['dist_to_threshold'] = abs(df['score'] - 0.5)
    borderline = df.nsmallest(10, 'dist_to_threshold')[['word', 'meaning1', 'meaning2', 'score']]
    for _, row in borderline.iterrows():
        print(f"{row['score']:.4f}  {row['word']:<20}  {row['meaning1']} → {row['meaning2']}")


def save_summary_report(df, output_file, threshold):
    """Сохранение сводного отчета."""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("СВОДНЫЙ ОТЧЕТ ПО СЕМАНТИЧЕСКИМ ПЕРЕХОДАМ\n")
        f.write("(Modern Classifier: F1=0.82, ROC-AUC=0.90)\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Всего пар проанализировано: {len(df)}\n\n")
        
        f.write(f"Распределение по категориям:\n")
        f.write("-" * 80 + "\n")
        interp_counts = df['interpretation'].value_counts().sort_index()
        for interp, count in interp_counts.items():
            pct = count / len(df) * 100
            f.write(f"  {interp:20s}: {count:5d} ({pct:5.1f}%)\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("ЛУЧШИЕ ПЕРЕХОДЫ (score >= 0.8)\n")
        f.write("=" * 80 + "\n\n")
        
        excellent = df[df['score'] >= 0.8].sort_values('score', ascending=False)
        for _, row in excellent.iterrows():
            f.write(f"{row['score']:.4f}  {row['word']:20s}  {row['meaning1']} → {row['meaning2']}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("ХУДШИЕ ПЕРЕХОДЫ (score < 0.2)\n")
        f.write("=" * 80 + "\n\n")
        
        poor = df[df['score'] < 0.2].sort_values('score')
        for _, row in poor.iterrows():
            f.write(f"{row['score']:.4f}  {row['word']:20s}  {row['meaning1']} → {row['meaning2']}\n")
    
    print(f"\nСводный отчет сохранен в {output_file}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование:")
        print("  python process_polysemy_modern.py input_file.txt [output_file.txt] [threshold]")
        print("\nПример:")
        print("  python process_polysemy_modern.py scherbinin_clean_polysemy.txt results.txt 0.5")
        print("\nВНИМАНИЕ: Убедитесь что model_name совпадает с обучением!")
        print("  По умолчанию: intfloat/multilingual-e5-large")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else input_file.replace('.txt', '_results.txt')
    threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    
    # ВАЖНО: model_name должен совпадать с тем, что использовался при обучении!
    # Если вы использовали другую модель, измените здесь:
    MODEL_NAME = 'intfloat/multilingual-e5-large'
    
    df = process_polysemy_file_modern(
        input_file=input_file,
        output_file=output_file,
        model_path='best_modern_classifier.pt',
        model_name=MODEL_NAME,
        threshold=threshold
    )
    
    print(f"\n{'='*80}")
    print("ГОТОВО!")
    print('='*80)
    print(f"\nФайлы созданы:")
    print(f"  - Полные результаты: {output_file}")
    print(f"  - Сводный отчет: {output_file.replace('.txt', '_summary.txt')}")
