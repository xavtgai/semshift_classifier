"""
Использование обученной modern classifier для предсказаний.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import numpy as np
import pandas as pd
from tqdm import tqdm


class ModernFrozenEncoderClassifier(nn.Module):
    """
    Та же архитектура, что использовалась при обучении.
    ВАЖНО: должна совпадать с train_modern_classifier.py
    """
    
    def __init__(self, model_name='intfloat/multilingual-e5-large'):
        super().__init__()
        
        self.encoder = AutoModel.from_pretrained(model_name)
        
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        self.embedding_dim = self.encoder.config.hidden_size
        
        self.classifier = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )
    
    def mean_pooling(self, token_embeddings, attention_mask):
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask
    
    def forward(self, input_ids1, attention_mask1, input_ids2, attention_mask2):
        outputs1 = self.encoder(input_ids=input_ids1, attention_mask=attention_mask1)
        embeddings1 = self.mean_pooling(outputs1.last_hidden_state, attention_mask1)
        
        outputs2 = self.encoder(input_ids=input_ids2, attention_mask=attention_mask2)
        embeddings2 = self.mean_pooling(outputs2.last_hidden_state, attention_mask2)
        
        combined = torch.cat([embeddings1, embeddings2], dim=1)
        output = self.classifier(combined)
        
        return output.squeeze()


class ModernSemanticShiftClassifier:
    """Обертка для удобного использования модели."""
    
    def __init__(self, 
                 model_path='best_modern_classifier.pt',
                 model_name='intfloat/multilingual-e5-large',
                 device=None):
        """
        Параметры:
        -----------
        model_path : str
            Путь к сохраненной модели
        model_name : str
            Название encoder модели (должно совпадать с обучением!)
        device : str
            'cuda' или 'cpu', если None - автоопределение
        """
        print(f"Загрузка модели из {model_path}...")
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Используется device: {self.device}")
        
        # Загружаем токенизатор
        print(f"Загрузка токенизатора {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Загружаем модель
        self.model = ModernFrozenEncoderClassifier(model_name=model_name)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        print("Модель загружена и готова к работе!")
    
    def predict_single(self, meaning1, meaning2, return_probability=True):
        """
        Предсказание для одной пары значений.
        
        Параметры:
        -----------
        meaning1, meaning2 : str
            Пара значений
        return_probability : bool
            Если True - возвращает вероятность [0, 1]
            Если False - возвращает класс [0, 1]
        
        Возвращает:
        -----------
        float или int
        """
        # Токенизация
        encoding1 = self.tokenizer(
            meaning1,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        encoding2 = self.tokenizer(
            meaning2,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Перемещаем на device
        input_ids1 = encoding1['input_ids'].to(self.device)
        attention_mask1 = encoding1['attention_mask'].to(self.device)
        input_ids2 = encoding2['input_ids'].to(self.device)
        attention_mask2 = encoding2['attention_mask'].to(self.device)
        
        # Предсказание
        with torch.no_grad():
            output = self.model(input_ids1, attention_mask1, input_ids2, attention_mask2)
            probability = output.cpu().item()
        
        if return_probability:
            return probability
        else:
            return int(probability >= 0.5)
    
    def predict_batch(self, pairs, batch_size=32, show_progress=True):
        """
        Предсказание для списка пар.
        
        Параметры:
        -----------
        pairs : list of tuples
            Список пар [(meaning1, meaning2), ...]
        batch_size : int
            Размер батча
        show_progress : bool
            Показывать прогресс-бар
        
        Возвращает:
        -----------
        np.array : массив вероятностей
        """
        all_probs = []
        
        iterator = range(0, len(pairs), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Предсказание")
        
        for i in iterator:
            batch = pairs[i:i+batch_size]
            
            meanings1 = [p[0] for p in batch]
            meanings2 = [p[1] for p in batch]
            
            # Токенизация батча
            encodings1 = self.tokenizer(
                meanings1,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            encodings2 = self.tokenizer(
                meanings2,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            
            # Перемещаем на device
            input_ids1 = encodings1['input_ids'].to(self.device)
            attention_mask1 = encodings1['attention_mask'].to(self.device)
            input_ids2 = encodings2['input_ids'].to(self.device)
            attention_mask2 = encodings2['attention_mask'].to(self.device)
            
            # Предсказание
            with torch.no_grad():
                outputs = self.model(input_ids1, attention_mask1, input_ids2, attention_mask2)
                probs = outputs.cpu().numpy()
            
            all_probs.extend(probs)
        
        return np.array(all_probs)
    
    def classify(self, meaning1, meaning2, threshold=0.5):
        """
        Классификация с интерпретацией.
        
        Возвращает:
        -----------
        tuple : (is_good, probability, interpretation)
        """
        prob = self.predict_single(meaning1, meaning2)
        is_good = prob >= threshold
        
        if prob >= 0.8:
            interpretation = "отличный"
        elif prob >= 0.6:
            interpretation = "хороший"
        elif prob >= 0.4:
            interpretation = "сомнительный"
        elif prob >= 0.2:
            interpretation = "плохой"
        else:
            interpretation = "очень плохой"
        
        return is_good, prob, interpretation


def interactive_mode():
    """Интерактивный режим тестирования."""
    print("=" * 80)
    print("ИНТЕРАКТИВНЫЙ РЕЖИМ")
    print("=" * 80)
    print("\nВведите 'quit' для выхода\n")
    
    # Инициализация классификатора
    classifier = ModernSemanticShiftClassifier(
        model_path='best_modern_classifier.pt',
        model_name='intfloat/multilingual-e5-large'  # ВАЖНО: то же что при обучении!
    )
    
    while True:
        print("-" * 80)
        meaning1 = input("Значение 1: ").strip()
        if meaning1.lower() == 'quit':
            break
        
        meaning2 = input("Значение 2: ").strip()
        if meaning2.lower() == 'quit':
            break
        
        is_good, prob, interpretation = classifier.classify(meaning1, meaning2)
        
        print(f"\nРезультат:")
        print(f"  Вероятность: {prob:.4f}")
        print(f"  Класс: {'✓ ХОРОШИЙ' if is_good else '✗ ПЛОХОЙ'}")
        print(f"  Интерпретация: {interpretation}\n")


def demo_examples():
    """Демонстрация на примерах."""
    print("=" * 80)
    print("ДЕМОНСТРАЦИЯ НА ПРИМЕРАХ")
    print("=" * 80)
    
    classifier = ModernSemanticShiftClassifier(
        model_path='best_modern_classifier.pt',
        model_name='intfloat/multilingual-e5-large'
    )
    
    examples = [
        # Хорошие переходы
        ("зебра животное", "зебра пешеходный переход"),
        ("черный", "плохой"),
        ("открытый", "честный"),
        ("острый", "умный"),
        ("север", "ночь"),
        
        # Плохие переходы
        ("голодный", "изголодавшийся"),
        ("учить", "учитель"),
        ("думать", "полагать"),
        ("ботинок", "полуботинок"),
        ("большой", "огромный"),
    ]
    
    print(f"\n{'Значение 1':<30} {'Значение 2':<30} {'Prob':>8} {'Оценка'}")
    print("-" * 100)
    
    for meaning1, meaning2 in examples:
        is_good, prob, interpretation = classifier.classify(meaning1, meaning2)
        status = "✓" if is_good else "✗"
        print(f"{meaning1:<30} {meaning2:<30} {prob:>8.4f} {status} {interpretation}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == 'demo':
        demo_examples()
    else:
        interactive_mode()
