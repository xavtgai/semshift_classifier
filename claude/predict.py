"""
Использование обученной модели для предсказаний на новых данных.
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
from difflib import SequenceMatcher
from train_classifier import load_model
import pickle

def text_similarity_features(source, target):
    """Извлечение текстовых признаков."""
    source_lower = source.lower()
    target_lower = target.lower()
    
    features = {}
    
    # 1. Общее текстовое сходство
    features['text_similarity'] = SequenceMatcher(None, source_lower, target_lower).ratio()
    
    # 2. Общие слова
    src_words = set(source_lower.split())
    tgt_words = set(target_lower.split())
    features['common_words_count'] = len(src_words & tgt_words)
    features['jaccard_words'] = (
        len(src_words & tgt_words) / len(src_words | tgt_words) 
        if (src_words | tgt_words) else 0
    )
    
    # 3. Длины
    features['len_source'] = len(source)
    features['len_target'] = len(target)
    features['len_diff'] = abs(len(source) - len(target))
    features['len_ratio'] = (
        min(len(source), len(target)) / max(len(source), len(target))
        if max(len(source), len(target)) > 0 else 1.0
    )
    
    # 4. Начало/конец
    prefix_len = 3
    suffix_len = 3
    
    if len(source_lower) >= prefix_len and len(target_lower) >= prefix_len:
        features['same_start_3'] = int(
            source_lower[:prefix_len] == target_lower[:prefix_len]
        )
    else:
        features['same_start_3'] = 0
    
    if len(source_lower) >= suffix_len and len(target_lower) >= suffix_len:
        features['same_end_3'] = int(
            source_lower[-suffix_len:] == target_lower[-suffix_len:]
        )
    else:
        features['same_end_3'] = 0
    
    # 5. Включение
    features['source_in_target'] = int(source_lower in target_lower)
    features['target_in_source'] = int(target_lower in source_lower)
    features['substring_any'] = features['source_in_target'] or features['target_in_source']
    
    # 6. Количество слов
    features['num_words_source'] = len(src_words)
    features['num_words_target'] = len(tgt_words)
    features['num_words_diff'] = abs(len(src_words) - len(tgt_words))
    
    return features


def embedding_features(src_emb, tgt_emb):
    """Извлечение признаков из embeddings."""
    features = {}
    
    features['cosine_similarity'] = 1 - cosine(src_emb, tgt_emb)
    features['euclidean_distance'] = np.linalg.norm(src_emb - tgt_emb)
    features['dot_product'] = np.dot(src_emb, tgt_emb)
    features['manhattan_distance'] = np.sum(np.abs(src_emb - tgt_emb))
    
    return features


def extract_features_for_pair(source, target, model):
    """
    Извлечение всех признаков для одной пары.
    
    Параметры:
    -----------
    source : str
        Исходное значение
    target : str
        Целевое значение
    model : SentenceTransformer
        Модель для получения embeddings
    
    Возвращает:
    -----------
    np.array : вектор признаков
    """
    # Получаем embeddings
    src_emb = model.encode(source, convert_to_numpy=True)
    tgt_emb = model.encode(target, convert_to_numpy=True)
    
    # Комбинированные embeddings
    emb_diff = src_emb - tgt_emb
    combined_emb = np.concatenate([src_emb, tgt_emb, emb_diff])
    
    # Текстовые признаки
    text_feats = text_similarity_features(source, target)
    
    # Embedding признаки
    emb_feats = embedding_features(src_emb, tgt_emb)
    
    # Объединяем дополнительные признаки
    all_feats = {**text_feats, **emb_feats}
    additional_feats = np.array(list(all_feats.values()))
    
    # Полный вектор признаков
    return np.concatenate([combined_emb, additional_feats])


class SemanticShiftClassifier:
    """Обертка для классификатора семантических переходов."""
    
    def __init__(self, model_path='semantic_shift_classifier.pkl', 
                 embedding_model_name='all-mpnet-base-v2'):
        """
        Параметры:
        -----------
        model_path : str
            Путь к обученной модели
        embedding_model_name : str
            Название модели для embeddings
        """
        print(f"Загрузка модели из {model_path}...")
        self.classifier = load_model(model_path)
        
        print(f"Загрузка embedding модели {embedding_model_name}...")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        
        print("Готово!")
    
    def predict_single(self, source, target):
        """
        Предсказание для одной пары.
        
        Параметры:
        -----------
        source : str
            Исходное значение
        target : str
            Целевое значение
        
        Возвращает:
        -----------
        float : оценка от 0 до 1
        """
        features = extract_features_for_pair(source, target, self.embedding_model)
        score = self.classifier.predict(features.reshape(1, -1))[0]
        return np.clip(score, 0, 1)
    
    def predict_batch(self, pairs):
        """
        Предсказание для списка пар.
        
        Параметры:
        -----------
        pairs : list of tuples
            Список пар (source, target)
        
        Возвращает:
        -----------
        np.array : массив оценок
        """
        features_list = []
        for source, target in pairs:
            features = extract_features_for_pair(source, target, self.embedding_model)
            features_list.append(features)
        
        X = np.vstack(features_list)
        scores = self.classifier.predict(X)
        return np.clip(scores, 0, 1)
    
    def predict_from_dataframe(self, df, source_col='source', target_col='target'):
        """
        Предсказание для DataFrame.
        
        Параметры:
        -----------
        df : DataFrame
            DataFrame с колонками source и target
        source_col : str
            Название колонки с source
        target_col : str
            Название колонки с target
        
        Возвращает:
        -----------
        np.array : массив оценок
        """
        pairs = list(zip(df[source_col], df[target_col]))
        return self.predict_batch(pairs)
    
    def classify(self, source, target, threshold=0.5):
        """
        Бинарная классификация: хороший или плохой переход.
        
        Параметры:
        -----------
        source, target : str
        threshold : float
            Порог для бинарной классификации
        
        Возвращает:
        -----------
        tuple : (bool, float) - (is_good, score)
        """
        score = self.predict_single(source, target)
        is_good = score >= threshold
        return is_good, score


def interactive_mode():
    """Интерактивный режим для тестирования пар."""
    print("=" * 80)
    print("ИНТЕРАКТИВНЫЙ РЕЖИМ КЛАССИФИКАТОРА")
    print("=" * 80)
    print("\nВведите 'quit' для выхода")
    
    classifier = SemanticShiftClassifier()
    
    while True:
        print("\n" + "-" * 80)
        source = input("Source значение: ").strip()
        if source.lower() == 'quit':
            break
        
        target = input("Target значение: ").strip()
        if target.lower() == 'quit':
            break
        
        is_good, score = classifier.classify(source, target, threshold=0.5)
        
        print(f"\nРезультат:")
        print(f"  Score: {score:.4f}")
        print(f"  Классификация: {'✓ ХОРОШИЙ переход' if is_good else '✗ ПЛОХОЙ переход'}")
        
        # Интерпретация
        if score >= 0.8:
            interpretation = "Очень хороший, нетривиальный переход"
        elif score >= 0.6:
            interpretation = "Вероятно хороший переход"
        elif score >= 0.4:
            interpretation = "Сомнительный переход"
        elif score >= 0.2:
            interpretation = "Вероятно плохой переход"
        else:
            interpretation = "Очень плохой, тривиальный переход"
        
        print(f"  Интерпретация: {interpretation}")


def batch_predict_from_file(input_file, output_file, source_col='source', target_col='target'):
    """
    Предсказание для файла с парами.
    
    Параметры:
    -----------
    input_file : str
        Путь к входному файлу (CSV или TXT с табуляцией)
    output_file : str
        Путь к выходному файлу
    source_col, target_col : str
        Названия колонок
    """
    print(f"Загрузка данных из {input_file}...")
    
    # Пробуем загрузить как CSV
    try:
        df = pd.read_csv(input_file)
    except:
        # Если не получилось, пробуем как TXT с табуляцией
        df = pd.read_csv(input_file, sep='\t', header=None, names=[source_col, target_col])
    
    print(f"Загружено {len(df)} пар")
    
    print("\nИнициализация классификатора...")
    classifier = SemanticShiftClassifier()
    
    print("Получение предсказаний...")
    scores = classifier.predict_from_dataframe(df, source_col, target_col)
    
    df['predicted_score'] = scores
    df['is_good'] = scores >= 0.5
    
    # Сохранение
    df.to_csv(output_file, index=False)
    print(f"\nРезультаты сохранены в {output_file}")
    
    # Статистика
    print(f"\nСтатистика:")
    print(f"  Хороших переходов: {df['is_good'].sum()} ({df['is_good'].sum()/len(df)*100:.1f}%)")
    print(f"  Плохих переходов: {(~df['is_good']).sum()} ({(~df['is_good']).sum()/len(df)*100:.1f}%)")
    print(f"  Средний score: {scores.mean():.4f}")
    print(f"  Медианный score: {np.median(scores):.4f}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) == 1:
        # Интерактивный режим
        interactive_mode()
    elif len(sys.argv) >= 3:
        # Batch режим
        input_file = sys.argv[1]
        output_file = sys.argv[2]
        batch_predict_from_file(input_file, output_file)
    else:
        print("Использование:")
        print("  Интерактивный режим: python predict.py")
        print("  Batch режим: python predict.py input.csv output.csv")
