"""
Переобучение модели с multilingual embeddings для работы с русским языком.
"""

import sys
import time

def retrain_with_multilingual():
    """Переобучение с multilingual моделью."""
    
    print("=" * 80)
    print("ПЕРЕОБУЧЕНИЕ С MULTILINGUAL EMBEDDINGS")
    print("=" * 80)
    
    print("""
Этот скрипт переобучит модель с использованием multilingual embeddings,
что значительно улучшит качество работы с русским языком.

Будут выполнены следующие шаги:
1. Извлечение признаков с multilingual моделью (~20-30 мин)
2. Обучение классификатора (~7 мин)

Старая модель будет переименована в semantic_shift_classifier_old.pkl
    """)
    
    response = input("Продолжить? (yes/no): ").strip().lower()
    if response not in ['yes', 'y', 'да']:
        print("Отменено.")
        return
    
    start_time = time.time()
    
    # Шаг 1: Извлечение признаков
    print("\n" + "=" * 80)
    print("ШАГ 1: ИЗВЛЕЧЕНИЕ ПРИЗНАКОВ С MULTILINGUAL МОДЕЛЬЮ")
    print("=" * 80)
    
    try:
        # Модифицируем extract_features.py
        print("\nИзменение модели на multilingual...")
        
        with open('extract_features.py', 'r', encoding='utf-8') as f:
            code = f.read()
        
        # Заменяем модель
        code = code.replace(
            'MODEL_NAME = "all-mpnet-base-v2"',
            'MODEL_NAME = "paraphrase-multilingual-mpnet-base-v2"'
        )
        
        # Переименовываем старые признаки
        import os
        if os.path.exists('features_embeddings.npy'):
            os.rename('features_embeddings.npy', 'features_embeddings_old.npy')
            os.rename('features_features.npy', 'features_features_old.npy')
            os.rename('features_feature_names.pkl', 'features_feature_names_old.pkl')
            print("Старые признаки переименованы в *_old.*")
        
        # Запускаем извлечение
        print("\nИзвлечение признаков (это займет 20-30 минут)...")
        exec(code, {'__name__': '__main__', 'MODEL_NAME': 'paraphrase-multilingual-mpnet-base-v2'})
        
        elapsed = time.time() - start_time
        print(f"\n✓ Признаки извлечены за {elapsed/60:.1f} минут")
        
    except Exception as e:
        print(f"\n✗ ОШИБКА при извлечении признаков: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Шаг 2: Обучение
    print("\n" + "=" * 80)
    print("ШАГ 2: ОБУЧЕНИЕ КЛАССИФИКАТОРА")
    print("=" * 80)
    
    try:
        # Переименовываем старую модель
        import os
        if os.path.exists('semantic_shift_classifier.pkl'):
            os.rename('semantic_shift_classifier.pkl', 'semantic_shift_classifier_old.pkl')
            print("Старая модель переименована в semantic_shift_classifier_old.pkl")
        
        # Запускаем обучение
        print("\nОбучение модели...")
        with open('train_classifier.py', 'r', encoding='utf-8') as f:
            code = f.read()
        
        exec(code, {'__name__': '__main__'})
        
        total_time = time.time() - start_time
        print(f"\n✓ Модель обучена за {total_time/60:.1f} минут")
        
    except Exception as e:
        print(f"\n✗ ОШИБКА при обучении: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "=" * 80)
    print("ГОТОВО!")
    print("=" * 80)
    print(f"\nОбщее время: {total_time/60:.1f} минут")
    print("\nНовая модель сохранена в semantic_shift_classifier.pkl")
    print("Старая модель: semantic_shift_classifier_old.pkl")
    print("\nТеперь можно использовать модель для русского языка:")
    print("  python process_polysemy.py scherbinin_clean_polysemy.txt")


if __name__ == "__main__":
    retrain_with_multilingual()
