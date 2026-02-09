"""
Исправленная подготовка данных с балансировкой классов.
"""

import pandas as pd
import numpy as np
from prepare_data import (
    prepare_expert_data,
    prepare_datsemshift_pairs,
    prepare_datsemshift_realizations
)

def balance_dataset(df, target_ratio=0.5, method='undersample', random_state=42):
    """
    Балансировка датасета.
    
    Параметры:
    -----------
    df : DataFrame
        Датасет с колонкой 'score'
    target_ratio : float
        Целевое соотношение положительных примеров (0.5 = 50/50)
    method : str
        'undersample' - уменьшить мажоритарный класс
        'oversample' - увеличить миноритарный класс
        'hybrid' - комбинация
    
    Возвращает:
    -----------
    Сбалансированный DataFrame
    """
    # Бинаризация
    df['is_good'] = (df['score'] >= 0.5).astype(int)
    
    positive = df[df['is_good'] == 1]
    negative = df[df['is_good'] == 0]
    
    print(f"\nИсходное распределение:")
    print(f"  Положительных: {len(positive)} ({len(positive)/len(df)*100:.1f}%)")
    print(f"  Отрицательных: {len(negative)} ({len(negative)/len(df)*100:.1f}%)")
    
    if method == 'undersample':
        # Уменьшаем мажоритарный класс
        n_positive = int(len(negative) * target_ratio / (1 - target_ratio))
        positive_sampled = positive.sample(n=min(n_positive, len(positive)), random_state=random_state)
        balanced = pd.concat([positive_sampled, negative], ignore_index=True)
    
    elif method == 'oversample':
        # Увеличиваем миноритарный класс (с повторениями)
        n_negative = int(len(positive) * (1 - target_ratio) / target_ratio)
        negative_sampled = negative.sample(n=n_negative, replace=True, random_state=random_state)
        balanced = pd.concat([positive, negative_sampled], ignore_index=True)
    
    elif method == 'hybrid':
        # Комбинированный подход
        # Уменьшаем положительные до 2x от отрицательных
        n_positive = len(negative) * 2
        positive_sampled = positive.sample(n=min(n_positive, len(positive)), random_state=random_state)
        # Увеличиваем отрицательные с небольшим oversampling
        n_negative = int(len(positive_sampled) * 0.6)
        negative_sampled = negative.sample(n=n_negative, replace=True, random_state=random_state)
        balanced = pd.concat([positive_sampled, negative_sampled], ignore_index=True)
    
    balanced = balanced.sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    print(f"\nПосле балансировки ({method}):")
    print(f"  Положительных: {len(balanced[balanced['is_good']==1])} ({len(balanced[balanced['is_good']==1])/len(balanced)*100:.1f}%)")
    print(f"  Отрицательных: {len(balanced[balanced['is_good']==0])} ({len(balanced[balanced['is_good']==0])/len(balanced)*100:.1f}%)")
    print(f"  Всего: {len(balanced)}")
    
    return balanced.drop('is_good', axis=1)


def prepare_balanced_data(expert_file, pairs_file, realizations_file, 
                         output_file, balance_method='undersample', 
                         use_realizations=False):
    """
    Подготовка сбалансированного датасета.
    
    Параметры:
    -----------
    use_realizations : bool
        Использовать ли реализации (46k положительных примеров)
        Рекомендуется False для балансировки
    balance_method : str
        'undersample', 'oversample', 'hybrid'
    """
    print("=" * 80)
    print("ПОДГОТОВКА СБАЛАНСИРОВАННЫХ ДАННЫХ")
    print("=" * 80)
    
    # 1. Экспертные оценки (содержат и хорошие, и плохие примеры)
    print("\n1. Экспертные оценки:")
    print("-" * 80)
    expert_df = prepare_expert_data(expert_file, min_experts=1, exclude_trash=True)
    
    # 2. Пары переходов (все хорошие)
    print("\n2. Пары переходов из datsemshift:")
    print("-" * 80)
    pairs_df = prepare_datsemshift_pairs(pairs_file)
    
    # 3. Реализации (опционально - много положительных примеров)
    if use_realizations:
        print("\n3. Реализации переходов:")
        print("-" * 80)
        realizations_df = prepare_datsemshift_realizations(realizations_file)
        
        # ВАЖНО: ограничиваем количество реализаций
        # Берем только небольшую выборку
        max_realizations = len(expert_df[expert_df['score'] < 0.5]) * 2  # 2x от отрицательных
        if len(realizations_df) > max_realizations:
            print(f"\nОграничиваем реализации: {len(realizations_df)} -> {max_realizations}")
            realizations_df = realizations_df.sample(n=max_realizations, random_state=42)
        
        all_data = pd.concat([expert_df, pairs_df, realizations_df], ignore_index=True)
    else:
        print("\n3. Реализации ПРОПУЩЕНЫ (для балансировки)")
        all_data = pd.concat([expert_df, pairs_df], ignore_index=True)
    
    # 4. Дедупликация
    print("\n4. Дедупликация:")
    print("-" * 80)
    print(f"До дедупликации: {len(all_data)}")
    all_data = all_data.sort_values('weight', ascending=False)
    all_data = all_data.drop_duplicates(subset=['source', 'target'], keep='first')
    all_data = all_data.reset_index(drop=True)
    print(f"После дедупликации: {len(all_data)}")
    
    # 5. Балансировка
    print("\n5. Балансировка классов:")
    print("-" * 80)
    balanced_data = balance_dataset(all_data, target_ratio=0.5, method=balance_method)
    
    # 6. Сохранение
    print("\n6. Сохранение:")
    print("-" * 80)
    balanced_data.to_csv(output_file, index=False)
    print(f"Сохранено в {output_file}")
    
    # Статистика
    print("\n" + "=" * 80)
    print("ФИНАЛЬНАЯ СТАТИСТИКА")
    print("=" * 80)
    print(f"\nРаспределение по датасетам:")
    print(balanced_data['dataset'].value_counts())
    print(f"\nРаспределение score:")
    print(balanced_data['score'].describe())
    
    return balanced_data


if __name__ == "__main__":
    # РЕКОМЕНДУЕМЫЕ настройки для балансировки
    
    # Вариант 1: Undersample (РЕКОМЕНДУЕТСЯ)
    # Уменьшает положительные примеры до баланса
    # Результат: ~12k примеров (6k positive, 6k negative)
    balanced_data = prepare_balanced_data(
        expert_file="marks.csv",
        pairs_file="all_shifts.txt",
        realizations_file="all_realizations.txt",
        output_file="prepared_data_balanced.csv",
        balance_method='undersample',
        use_realizations=False  # НЕ используем 46k реализаций
    )
    
    # Вариант 2: Hybrid (альтернатива)
    # Комбинация undersampling и oversampling
    # Результат: ~15-20k примеров
    # balanced_data = prepare_balanced_data(
    #     expert_file="marks.csv",
    #     pairs_file="all_shifts.txt",
    #     realizations_file="all_realizations.txt",
    #     output_file="prepared_data_balanced.csv",
    #     balance_method='hybrid',
    #     use_realizations=False
    # )
    
    print("\n" + "=" * 80)
    print("ГОТОВО!")
    print("=" * 80)
    print("\nТеперь используйте prepared_data_balanced.csv для обучения")
