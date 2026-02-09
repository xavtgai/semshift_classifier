"""
Демонстрационный скрипт с примерами использования классификатора.
Запускается после обучения модели.
"""

from predict import SemanticShiftClassifier

def demo_examples():
    """Демонстрация на предопределенных примерах."""
    
    print("=" * 80)
    print("ДЕМОНСТРАЦИЯ КЛАССИФИКАТОРА СЕМАНТИЧЕСКИХ ПЕРЕХОДОВ")
    print("=" * 80)
    
    # Инициализация
    print("\nИнициализация классификатора...")
    classifier = SemanticShiftClassifier()
    
    print("\n" + "=" * 80)
    print("ПРИМЕРЫ КЛАССИФИКАЦИИ")
    print("=" * 80)
    
    # Примеры хороших переходов
    good_examples = [
        ("zebra animal", "zebra pedestrian crossing"),
        ("black", "bad"),
        ("north", "night"),
        ("sweet", "dear"),
        ("to hear", "to understand"),
        ("mouth", "river mouth"),
        ("brain", "intelligence"),
        ("to fall", "to coincide"),
        ("light", "not heavy"),
        ("warm", "friendly")
    ]
    
    # Примеры плохих переходов
    bad_examples = [
        ("hungry", "very hungry"),
        ("teach", "teacher"),
        ("shoe", "half-shoe"),
        ("think", "suppose"),
        ("file", "chisel"),
        ("run", "running"),
        ("big", "bigger"),
        ("read", "reader"),
        ("write", "writer"),
        ("happy", "happiness")
    ]
    
    # Тестируем хорошие примеры
    print("\n1. ХОРОШИЕ СЕМАНТИЧЕСКИЕ ПЕРЕХОДЫ")
    print("-" * 80)
    print(f"{'Source':<30} {'Target':<30} {'Score':>10} {'Status'}")
    print("-" * 80)
    
    for source, target in good_examples:
        is_good, score = classifier.classify(source, target, threshold=0.5)
        status = "✓ GOOD" if is_good else "✗ BAD"
        print(f"{source:<30} {target:<30} {score:>10.4f} {status}")
    
    # Тестируем плохие примеры
    print("\n2. ПЛОХИЕ (ТРИВИАЛЬНЫЕ) ПЕРЕХОДЫ")
    print("-" * 80)
    print(f"{'Source':<30} {'Target':<30} {'Score':>10} {'Status'}")
    print("-" * 80)
    
    for source, target in bad_examples:
        is_good, score = classifier.classify(source, target, threshold=0.5)
        status = "✓ GOOD" if is_good else "✗ BAD"
        print(f"{source:<30} {target:<30} {score:>10.4f} {status}")
    
    # Граничные случаи
    print("\n3. ГРАНИЧНЫЕ/СОМНИТЕЛЬНЫЕ СЛУЧАИ")
    print("-" * 80)
    print(f"{'Source':<30} {'Target':<30} {'Score':>10} {'Interpretation'}")
    print("-" * 80)
    
    borderline_examples = [
        ("cold", "unfriendly"),
        ("green", "inexperienced"),
        ("sharp", "intelligent"),
        ("dry", "boring"),
        ("heavy", "difficult")
    ]
    
    for source, target in borderline_examples:
        score = classifier.predict_single(source, target)
        
        if score >= 0.7:
            interpretation = "Хороший переход"
        elif score >= 0.4:
            interpretation = "Сомнительный"
        else:
            interpretation = "Плохой переход"
        
        print(f"{source:<30} {target:<30} {score:>10.4f} {interpretation}")
    
    # Batch предсказания
    print("\n4. BATCH ПРЕДСКАЗАНИЯ")
    print("-" * 80)
    
    all_pairs = good_examples[:5] + bad_examples[:5]
    scores = classifier.predict_batch(all_pairs)
    
    print(f"\nПредсказано {len(scores)} пар за один вызов")
    print(f"Средний score: {scores.mean():.4f}")
    print(f"Хороших переходов (>= 0.5): {sum(scores >= 0.5)}")
    print(f"Плохих переходов (< 0.5): {sum(scores < 0.5)}")
    
    print("\n" + "=" * 80)
    print("ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА")
    print("=" * 80)


def analyze_corpus_sample():
    """Анализ выборки из корпуса (если есть prepared_data.csv)."""
    import pandas as pd
    import numpy as np
    
    try:
        df = pd.read_csv('prepared_data.csv')
        print("\n" + "=" * 80)
        print("АНАЛИЗ ВЫБОРКИ ИЗ КОРПУСА")
        print("=" * 80)
        
        # Берем случайную выборку
        sample_size = min(20, len(df))
        sample = df.sample(sample_size, random_state=42)
        
        classifier = SemanticShiftClassifier()
        
        print(f"\nПолучение предсказаний для {sample_size} случайных пар из корпуса...")
        predictions = classifier.predict_from_dataframe(sample)
        
        # Сравнение с истинными значениями
        results = sample.copy()
        results['predicted'] = predictions
        results['error'] = abs(results['score'] - predictions)
        
        print(f"\n{'Source':<25} {'Target':<25} {'True':>8} {'Pred':>8} {'Error':>8}")
        print("-" * 100)
        
        for _, row in results.iterrows():
            print(f"{row['source']:<25} {row['target']:<25} {row['score']:>8.4f} {row['predicted']:>8.4f} {row['error']:>8.4f}")
        
        print("\nСтатистика:")
        print(f"  Mean Absolute Error: {results['error'].mean():.4f}")
        print(f"  Median Error: {results['error'].median():.4f}")
        print(f"  Correlation: {np.corrcoef(results['score'], results['predicted'])[0,1]:.4f}")
        
    except FileNotFoundError:
        print("\nФайл prepared_data.csv не найден, пропускаем анализ корпуса")


if __name__ == "__main__":
    demo_examples()
    analyze_corpus_sample()
