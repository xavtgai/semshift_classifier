"""
Полный pipeline обучения классификатора семантических переходов.
Запускает все шаги последовательно: подготовка данных → извлечение признаков → обучение → анализ.
"""

import sys
import time
from pathlib import Path

def run_step(step_name, script_path):
    """Запуск одного шага pipeline."""
    print("\n" + "=" * 100)
    print(f"ШАГ: {step_name}")
    print("=" * 100)
    
    start_time = time.time()
    
    try:
        with open(script_path) as f:
            code = f.read()
        
        exec(code, {'__name__': '__main__'})
        
        elapsed = time.time() - start_time
        print(f"\n✓ {step_name} завершен за {elapsed:.1f} сек")
        return True
        
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n✗ ОШИБКА в {step_name} (время: {elapsed:.1f} сек)")
        print(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Запуск полного pipeline."""
    
    print("=" * 100)
    print(" " * 30 + "ПОЛНЫЙ PIPELINE")
    print("=" * 100)
    print("\nЭтот скрипт запустит:")
    print("  1. Подготовку данных (prepare_data.py)")
    print("  2. Извлечение признаков (extract_features.py)")
    print("  3. Обучение модели (train_classifier.py)")
    print("  4. Анализ ошибок (analyze_errors.py)")
    print("\n" + "=" * 100)
    
    input("\nНажмите Enter для начала или Ctrl+C для отмены...")
    
    start_total = time.time()
    
    steps = [
        ("1. Подготовка данных", "prepare_data.py"),
        ("2. Извлечение признаков", "extract_features.py"),
        ("3. Обучение модели", "train_classifier.py"),
        ("4. Анализ ошибок", "analyze_errors.py")
    ]
    
    results = []
    
    for step_name, script_path in steps:
        success = run_step(step_name, script_path)
        results.append((step_name, success))
        
        if not success:
            print(f"\n{'!' * 100}")
            print(f"PIPELINE ПРЕРВАН из-за ошибки в: {step_name}")
            print(f"{'!' * 100}")
            sys.exit(1)
    
    elapsed_total = time.time() - start_total
    
    print("\n" + "=" * 100)
    print(" " * 30 + "ИТОГИ PIPELINE")
    print("=" * 100)
    
    for step_name, success in results:
        status = "✓" if success else "✗"
        print(f"{status} {step_name}")
    
    print(f"\nОбщее время: {elapsed_total:.1f} сек ({elapsed_total/60:.1f} мин)")
    print("\n" + "=" * 100)
    print("ГОТОВО! Модель обучена и сохранена в semantic_shift_classifier.pkl")
    print("=" * 100)


if __name__ == "__main__":
    main()
