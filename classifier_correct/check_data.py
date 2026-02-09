"""
Проверка наличия и корректности входных данных перед запуском обучения.
"""

import os
import pandas as pd
from pathlib import Path

def check_file_exists(filepath, description):
    """Проверка существования файла."""
    if os.path.exists(filepath):
        size = os.path.getsize(filepath) / (1024 * 1024)  # MB
        print(f"✓ {description}: {filepath} ({size:.2f} MB)")
        return True
    else:
        print(f"✗ {description}: {filepath} НЕ НАЙДЕН!")
        return False


def check_csv_structure(filepath, required_columns):
    """Проверка структуры CSV файла."""
    try:
        df = pd.read_csv(filepath, nrows=5)
        missing_cols = set(required_columns) - set(df.columns)
        
        if missing_cols:
            print(f"  ⚠ Отсутствуют колонки: {missing_cols}")
            return False
        else:
            print(f"  ✓ Структура корректна, {len(df.columns)} колонок")
            return True
    except Exception as e:
        print(f"  ✗ Ошибка чтения: {e}")
        return False


def check_txt_structure(filepath):
    """Проверка структуры TXT файла с табуляцией."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            if '\t' in first_line:
                parts = first_line.split('\t')
                if len(parts) == 2:
                    print(f"  ✓ Структура корректна (tab-separated, 2 колонки)")
                    print(f"  Пример: {parts[0][:50]}... → {parts[1][:50]}...")
                    return True
                else:
                    print(f"  ⚠ Ожидалось 2 колонки, найдено {len(parts)}")
                    return False
            else:
                print(f"  ⚠ Разделитель табуляция не найден")
                return False
    except Exception as e:
        print(f"  ✗ Ошибка чтения: {e}")
        return False


def count_lines(filepath):
    """Подсчет количества строк в файле."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            count = sum(1 for _ in f)
        return count
    except:
        return -1


def main():
    print("=" * 80)
    print("ПРОВЕРКА ВХОДНЫХ ДАННЫХ")
    print("=" * 80)
    
    all_ok = True
    
    # 1. Проверка marks.csv
    print("\n1. Проверка marks.csv (экспертные оценки)")
    print("-" * 80)
    if check_file_exists("marks.csv", "Файл с экспертными оценками"):
        required_cols = ['source', 'target', 'good', 'bad', 'strange', 'trash', 'num_of_marks']
        if not check_csv_structure("marks.csv", required_cols):
            all_ok = False
        else:
            lines = count_lines("marks.csv")
            print(f"  Записей: ~{lines - 1}")  # минус заголовок
    else:
        all_ok = False
    
    # 2. Проверка all_shifts.txt
    print("\n2. Проверка all_shifts.txt (пары переходов)")
    print("-" * 80)
    if check_file_exists("all_shifts.txt", "Файл с парами переходов"):
        if not check_txt_structure("all_shifts.txt"):
            all_ok = False
        else:
            lines = count_lines("all_shifts.txt")
            print(f"  Записей: {lines}")
    else:
        all_ok = False
    
    # 3. Проверка all_realizations.txt
    print("\n3. Проверка all_realizations.txt (реализации)")
    print("-" * 80)
    if check_file_exists("all_realizations.txt", "Файл с реализациями"):
        if not check_txt_structure("all_realizations.txt"):
            all_ok = False
        else:
            lines = count_lines("all_realizations.txt")
            print(f"  Записей: {lines}")
    else:
        all_ok = False
    
    # 4. Проверка зависимостей
    print("\n4. Проверка установленных пакетов")
    print("-" * 80)
    
    packages = [
        'pandas',
        'numpy',
        'sklearn',
        'xgboost',
        'sentence_transformers',
        'torch',
        'scipy',
        'matplotlib',
        'seaborn',
        'tqdm'
    ]
    
    missing_packages = []
    for package in packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} НЕ УСТАНОВЛЕН!")
            missing_packages.append(package)
            all_ok = False
    
    if missing_packages:
        print(f"\n  Для установки отсутствующих пакетов выполните:")
        print(f"  pip install -r requirements.txt")
    
    # Итоги
    print("\n" + "=" * 80)
    if all_ok:
        print("✓ ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ!")
        print("=" * 80)
        print("\nМожно запускать обучение:")
        print("  python run_full_pipeline.py")
        print("\nИли пошагово:")
        print("  python prepare_data.py")
        print("  python extract_features.py")
        print("  python train_classifier.py")
        print("  python analyze_errors.py")
    else:
        print("✗ ОБНАРУЖЕНЫ ПРОБЛЕМЫ!")
        print("=" * 80)
        print("\nИсправьте ошибки перед запуском обучения.")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
