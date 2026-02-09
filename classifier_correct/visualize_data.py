"""
Визуализация и анализ входных данных.
Запускается после prepare_data.py для понимания распределения данных.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def visualize_score_distribution(df):
    """Визуализация распределения score."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Гистограмма score
    axes[0, 0].hist(df['score'], bins=50, edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(df['score'].mean(), color='r', linestyle='--', linewidth=2, label=f'Mean: {df["score"].mean():.3f}')
    axes[0, 0].axvline(df['score'].median(), color='g', linestyle='--', linewidth=2, label=f'Median: {df["score"].median():.3f}')
    axes[0, 0].set_xlabel('Score')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Scores')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Weighted histogram
    axes[0, 1].hist(df['score'], bins=50, weights=df['weight'], edgecolor='black', alpha=0.7, color='orange')
    axes[0, 1].set_xlabel('Score')
    axes[0, 1].set_ylabel('Frequency (weighted)')
    axes[0, 1].set_title('Weighted Distribution of Scores')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Score по датасетам
    datasets = df['dataset'].unique()
    for dataset in datasets:
        subset = df[df['dataset'] == dataset]
        axes[1, 0].hist(subset['score'], bins=30, alpha=0.5, label=dataset, edgecolor='black')
    axes[1, 0].set_xlabel('Score')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Score Distribution by Dataset')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Box plot по датасетам
    df.boxplot(column='score', by='dataset', ax=axes[1, 1])
    axes[1, 1].set_xlabel('Dataset')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].set_title('Score Distribution by Dataset (Boxplot)')
    axes[1, 1].get_figure().suptitle('')  # Убираем дублирующий заголовок
    
    plt.tight_layout()
    plt.savefig('data_visualization.png', dpi=300, bbox_inches='tight')
    print("График сохранен в data_visualization.png")


def print_statistics(df):
    """Печать статистики по данным."""
    print("=" * 80)
    print("СТАТИСТИКА ПО ДАННЫМ")
    print("=" * 80)
    
    print(f"\nОбщее количество примеров: {len(df)}")
    print(f"\nРаспределение по датасетам:")
    print(df['dataset'].value_counts())
    
    print(f"\n{'=' * 80}")
    print("РАСПРЕДЕЛЕНИЕ SCORE")
    print('=' * 80)
    print(df['score'].describe())
    
    # Бинарное распределение
    print(f"\nБинарное распределение (порог 0.5):")
    print(f"  Хорошие (>= 0.5): {len(df[df['score'] >= 0.5])} ({len(df[df['score'] >= 0.5])/len(df)*100:.1f}%)")
    print(f"  Плохие (< 0.5): {len(df[df['score'] < 0.5])} ({len(df[df['score'] < 0.5])/len(df)*100:.1f}%)")
    
    # По категориям
    print(f"\nРаспределение по категориям:")
    bins = [0, 0.3, 0.5, 0.7, 1.0]
    labels = ['Плохие (0.0-0.3)', 'Сомнительные (0.3-0.5)', 'Средние (0.5-0.7)', 'Хорошие (0.7-1.0)']
    df['category'] = pd.cut(df['score'], bins=bins, labels=labels, include_lowest=True)
    print(df['category'].value_counts().sort_index())
    
    print(f"\n{'=' * 80}")
    print("СТАТИСТИКА ПО ДАТАСЕТАМ")
    print('=' * 80)
    
    for dataset in df['dataset'].unique():
        subset = df[df['dataset'] == dataset]
        print(f"\n{dataset}:")
        print(f"  Количество: {len(subset)}")
        print(f"  Mean score: {subset['score'].mean():.4f}")
        print(f"  Median score: {subset['score'].median():.4f}")
        print(f"  Std score: {subset['score'].std():.4f}")
        print(f"  Mean weight: {subset['weight'].mean():.4f}")
    
    print(f"\n{'=' * 80}")
    print("ПРИМЕРЫ")
    print('=' * 80)
    
    print("\nХорошие переходы (top 10 по score):")
    top_good = df.nlargest(10, 'score')[['source', 'target', 'score', 'dataset']]
    print(top_good.to_string(index=False))
    
    print("\nПлохие переходы (top 10 по низкому score):")
    top_bad = df.nsmallest(10, 'score')[['source', 'target', 'score', 'dataset']]
    print(top_bad.to_string(index=False))
    
    print("\nСредние переходы (ближайшие к 0.5):")
    df['dist_to_half'] = abs(df['score'] - 0.5)
    middle = df.nsmallest(10, 'dist_to_half')[['source', 'target', 'score', 'dataset']]
    print(middle.to_string(index=False))


def analyze_text_properties(df, sample_size=1000):
    """Анализ свойств текстовых данных."""
    print(f"\n{'=' * 80}")
    print("АНАЛИЗ ТЕКСТОВЫХ СВОЙСТВ")
    print('=' * 80)
    
    # Берем выборку для ускорения
    if len(df) > sample_size:
        sample = df.sample(sample_size, random_state=42)
    else:
        sample = df
    
    # Длины
    sample['source_len'] = sample['source'].str.len()
    sample['target_len'] = sample['target'].str.len()
    sample['len_diff'] = abs(sample['source_len'] - sample['target_len'])
    
    print(f"\nДлина source:")
    print(f"  Mean: {sample['source_len'].mean():.1f} символов")
    print(f"  Median: {sample['source_len'].median():.1f} символов")
    print(f"  Max: {sample['source_len'].max()} символов")
    
    print(f"\nДлина target:")
    print(f"  Mean: {sample['target_len'].mean():.1f} символов")
    print(f"  Median: {sample['target_len'].median():.1f} символов")
    print(f"  Max: {sample['target_len'].max()} символов")
    
    print(f"\nРазница в длине:")
    print(f"  Mean: {sample['len_diff'].mean():.1f} символов")
    print(f"  Median: {sample['len_diff'].median():.1f} символов")
    
    # Количество слов
    sample['source_words'] = sample['source'].str.split().str.len()
    sample['target_words'] = sample['target'].str.split().str.len()
    
    print(f"\nКоличество слов в source:")
    print(f"  Mean: {sample['source_words'].mean():.1f}")
    print(f"  Median: {sample['source_words'].median():.1f}")
    
    print(f"\nКоличество слов в target:")
    print(f"  Mean: {sample['target_words'].mean():.1f}")
    print(f"  Median: {sample['target_words'].median():.1f}")


if __name__ == "__main__":
    INPUT_FILE = "prepared_data.csv"
    
    print("=" * 80)
    print("ВИЗУАЛИЗАЦИЯ И АНАЛИЗ ДАННЫХ")
    print("=" * 80)
    
    print(f"\nЗагрузка данных из {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    print(f"Загружено {len(df)} записей")
    
    # Статистика
    print_statistics(df)
    
    # Анализ текстовых свойств
    analyze_text_properties(df)
    
    # Визуализация
    print(f"\n{'=' * 80}")
    print("СОЗДАНИЕ ГРАФИКОВ")
    print('=' * 80)
    visualize_score_distribution(df)
    
    print("\n" + "=" * 80)
    print("АНАЛИЗ ЗАВЕРШЕН!")
    print("=" * 80)
    print("\nСоздан файл: data_visualization.png")
