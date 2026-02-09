"""
Оценка семантических переходов в файле формата: слово - значение1 - значение2
"""

import pandas as pd
import numpy as np
from predict import SemanticShiftClassifier
from tqdm import tqdm
import sys

def process_polysemy_file(input_file, output_file, threshold=0.5, skip_header_lines=2):
    """
    Обработка файла с многозначными словами.
    
    Формат входного файла:
    слово \t значение1 \t значение2
    
    Параметры:
    -----------
    input_file : str
        Путь к входному файлу
    output_file : str
        Путь к выходному файлу
    threshold : float
        Порог для бинарной классификации
    skip_header_lines : int
        Количество строк заголовка для пропуска
    """
    print("=" * 80)
    print("ОЦЕНКА СЕМАНТИЧЕСКИХ ПЕРЕХОДОВ")
    print("=" * 80)
    
    # Чтение файла
    print(f"\nЗагрузка данных из {input_file}...")
    
    data = []
    skipped_lines = 0
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            # Пропускаем заголовок
            if line_num <= skip_header_lines:
                continue
            
            line = line.strip()
            if not line:
                continue
            
            parts = line.split('\t')
            
            if len(parts) < 3:
                print(f"Предупреждение: строка {line_num} имеет меньше 3 полей, пропускаем")
                skipped_lines += 1
                continue
            
            word = parts[0].strip()
            meaning1 = parts[1].strip()
            meaning2 = parts[2].strip()
            
            # Дополнительные поля, если есть
            extra = '\t'.join(parts[3:]) if len(parts) > 3 else ''
            
            data.append({
                'word': word,
                'meaning1': meaning1,
                'meaning2': meaning2,
                'extra': extra,
                'line_num': line_num
            })
    
    print(f"Загружено {len(data)} записей")
    if skipped_lines > 0:
        print(f"Пропущено {skipped_lines} строк")
    
    # Инициализация классификатора
    print("\nИнициализация классификатора...")
    classifier = SemanticShiftClassifier()
    
    # Получение предсказаний
    print("\nПолучение предсказаний...")
    
    scores = []
    for item in tqdm(data, desc="Обработка"):
        score = classifier.predict_single(item['meaning1'], item['meaning2'])
        scores.append(score)
    
    # Добавляем результаты
    df = pd.DataFrame(data)
    scores_array = np.array(scores)  # Преобразуем в numpy массив
    df['score'] = scores_array
    df['is_good'] = scores_array >= threshold
    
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
    
    # Сохранение результатов
    print(f"\nСохранение результатов в {output_file}...")
    
    # Сохраняем в формате TSV с дополнительными колонками
    with open(output_file, 'w', encoding='utf-8') as f:
        # Заголовок
        f.write("word\tmeaning1\tmeaning2\tscore\tis_good\tinterpretation\n")
        
        for _, row in df.iterrows():
            f.write(f"{row['word']}\t{row['meaning1']}\t{row['meaning2']}\t"
                   f"{row['score']:.4f}\t{row['is_good']}\t{row['interpretation']}\n")
    
    print(f"Результаты сохранены!")
    
    # Статистика
    print("\n" + "=" * 80)
    print("СТАТИСТИКА")
    print("=" * 80)
    
    print(f"\nВсего пар: {len(df)}")
    print(f"\nРаспределение по score:")
    print(df['score'].describe())
    
    print(f"\nБинарная классификация (порог {threshold}):")
    print(f"  Хорошие переходы (>= {threshold}): {df['is_good'].sum()} ({df['is_good'].sum()/len(df)*100:.1f}%)")
    print(f"  Плохие переходы (< {threshold}): {(~df['is_good']).sum()} ({(~df['is_good']).sum()/len(df)*100:.1f}%)")
    
    print(f"\nРаспределение по интерпретации:")
    print(df['interpretation'].value_counts().sort_index())
    
    # Топ хороших и плохих
    print("\n" + "=" * 80)
    print("ТОП-10 ХОРОШИХ ПЕРЕХОДОВ")
    print("=" * 80)
    top_good = df.nlargest(10, 'score')[['word', 'meaning1', 'meaning2', 'score']]
    for idx, row in top_good.iterrows():
        print(f"{row['score']:.4f}  {row['word']}: {row['meaning1']} → {row['meaning2']}")
    
    print("\n" + "=" * 80)
    print("ТОП-10 ПЛОХИХ ПЕРЕХОДОВ")
    print("=" * 80)
    top_bad = df.nsmallest(10, 'score')[['word', 'meaning1', 'meaning2', 'score']]
    for idx, row in top_bad.iterrows():
        print(f"{row['score']:.4f}  {row['word']}: {row['meaning1']} → {row['meaning2']}")
    
    # Средние переходы
    print("\n" + "=" * 80)
    print("ПРИМЕРЫ ПОГРАНИЧНЫХ СЛУЧАЕВ (около порога 0.5)")
    print("=" * 80)
    df['dist_to_threshold'] = abs(df['score'] - 0.5)
    borderline = df.nsmallest(10, 'dist_to_threshold')[['word', 'meaning1', 'meaning2', 'score']]
    for idx, row in borderline.iterrows():
        print(f"{row['score']:.4f}  {row['word']}: {row['meaning1']} → {row['meaning2']}")
    
    print("\n" + "=" * 80)
    print("ГОТОВО!")
    print("=" * 80)
    
    return df


def create_summary_report(df, output_file):
    """Создание сводного отчета."""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("СВОДНЫЙ ОТЧЕТ ПО СЕМАНТИЧЕСКИМ ПЕРЕХОДАМ\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"Всего пар проанализировано: {len(df)}\n\n")
        
        f.write("Распределение по категориям:\n")
        f.write("-" * 80 + "\n")
        interp_counts = df['interpretation'].value_counts().sort_index()
        for interp, count in interp_counts.items():
            pct = count / len(df) * 100
            f.write(f"  {interp:20s}: {count:5d} ({pct:5.1f}%)\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("ЛУЧШИЕ ПЕРЕХОДЫ (score >= 0.8)\n")
        f.write("=" * 80 + "\n\n")
        
        excellent = df[df['score'] >= 0.8].sort_values('score', ascending=False)
        for idx, row in excellent.iterrows():
            f.write(f"{row['score']:.4f}  {row['word']:20s}  {row['meaning1']} → {row['meaning2']}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("ХУДШИЕ ПЕРЕХОДЫ (score < 0.2)\n")
        f.write("=" * 80 + "\n\n")
        
        poor = df[df['score'] < 0.2].sort_values('score')
        for idx, row in poor.iterrows():
            f.write(f"{row['score']:.4f}  {row['word']:20s}  {row['meaning1']} → {row['meaning2']}\n")
    
    print(f"Сводный отчет сохранен в {output_file}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование:")
        print("  python process_polysemy.py input_file.txt [output_file.txt] [threshold]")
        print("\nПример:")
        print("  python process_polysemy.py scherbinin_clean_polysemy.txt results.txt 0.5")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else input_file.replace('.txt', '_results.txt')
    threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    
    # Обработка файла
    df = process_polysemy_file(input_file, output_file, threshold=threshold)
    
    # Создание сводного отчета
    summary_file = output_file.replace('.txt', '_summary.txt')
    create_summary_report(df, summary_file)
    
    print(f"\nФайлы созданы:")
    print(f"  - Полные результаты: {output_file}")
    print(f"  - Сводный отчет: {summary_file}")
