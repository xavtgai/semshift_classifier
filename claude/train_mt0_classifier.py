"""
Улучшенный классификатор семантических переходов на основе статьи
"Computer-assisted detection of typologically relevant semantic shifts in world languages"

Использует frozen encoder из mt0-small + classification head.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

class SemanticShiftDataset(Dataset):
    """Dataset для пар значений."""
    
    def __init__(self, meanings1, meanings2, labels, tokenizer, max_length=128):
        self.meanings1 = meanings1
        self.meanings2 = meanings2
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        # Токенизация обоих значений
        encoding1 = self.tokenizer(
            self.meanings1[idx],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        encoding2 = self.tokenizer(
            self.meanings2[idx],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids1': encoding1['input_ids'].squeeze(0),
            'attention_mask1': encoding1['attention_mask'].squeeze(0),
            'input_ids2': encoding2['input_ids'].squeeze(0),
            'attention_mask2': encoding2['attention_mask'].squeeze(0),
            'label': torch.tensor(self.labels[idx], dtype=torch.float)
        }


class FrozenEncoderClassifier(nn.Module):
    """
    Классификатор с frozen encoder из mt0-small.
    Архитектура из статьи.
    """
    
    def __init__(self, model_name='bigscience/mt0-small'):
        super().__init__()
        
        # Загружаем модель и замораживаем encoder
        self.encoder = AutoModel.from_pretrained(model_name)
        
        # Замораживаем все параметры encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        # Размерность эмбеддингов
        self.embedding_dim = self.encoder.config.d_model
        
        # Classification head (всего ~2050 параметров как в статье)
        self.classifier = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, 1),  # concatenated embeddings
            nn.Sigmoid()
        )
    
    def mean_pooling(self, token_embeddings, attention_mask):
        """Mean pooling по token embeddings."""
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask
    
    def forward(self, input_ids1, attention_mask1, input_ids2, attention_mask2):
        # Получаем embeddings для первого значения
        outputs1 = self.encoder(input_ids=input_ids1, attention_mask=attention_mask1)
        embeddings1 = self.mean_pooling(outputs1.last_hidden_state, attention_mask1)
        
        # Получаем embeddings для второго значения
        outputs2 = self.encoder(input_ids=input_ids2, attention_mask=attention_mask2)
        embeddings2 = self.mean_pooling(outputs2.last_hidden_state, attention_mask2)
        
        # Concatenate embeddings
        combined = torch.cat([embeddings1, embeddings2], dim=1)
        
        # Classification
        output = self.classifier(combined)
        
        return output.squeeze()


def compute_class_weights(labels):
    """Вычисление весов классов для несбалансированных данных."""
    positive_count = sum(labels)
    negative_count = len(labels) - positive_count
    total = len(labels)
    
    # Вес для положительного класса
    pos_weight = negative_count / total
    # Вес для отрицательного класса
    neg_weight = positive_count / total
    
    return neg_weight, pos_weight


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Обучение на одной эпохе."""
    model.train()
    total_loss = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        # Перемещаем данные на device
        input_ids1 = batch['input_ids1'].to(device)
        attention_mask1 = batch['attention_mask1'].to(device)
        input_ids2 = batch['input_ids2'].to(device)
        attention_mask2 = batch['attention_mask2'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(input_ids1, attention_mask1, input_ids2, attention_mask2)
        
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def evaluate(model, dataloader, device):
    """Оценка модели."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids1 = batch['input_ids1'].to(device)
            attention_mask1 = batch['attention_mask1'].to(device)
            input_ids2 = batch['input_ids2'].to(device)
            attention_mask2 = batch['attention_mask2'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(input_ids1, attention_mask1, input_ids2, attention_mask2)
            
            probs = outputs.cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    # Вычисляем метрики
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary'
    )
    roc_auc = roc_auc_score(all_labels, all_probs)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }


def train_mt0_classifier(data_file='prepared_data.csv', 
                         model_name='bigscience/mt0-small',
                         batch_size=32,
                         num_epochs=50,
                         learning_rate=1e-3):
    """
    Обучение классификатора с mt0-small encoder.
    
    Параметры из статьи:
    - model: mt0-small
    - batch_size: 32 (по умолчанию)
    - epochs: 50
    - lr: 1e-3
    - optimizer: AdamW
    - loss: BCE with class weights
    """
    
    print("=" * 80)
    print("ОБУЧЕНИЕ MT0-SMALL КЛАССИФИКАТОРА")
    print("=" * 80)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nИспользуется device: {device}")
    
    # Загрузка данных
    print(f"\nЗагрузка данных из {data_file}...")
    df = pd.read_csv(data_file)
    print(f"Загружено {len(df)} записей")
    
    # Подготовка данных
    meanings1 = df['source'].tolist()
    meanings2 = df['target'].tolist()
    
    # Бинаризация labels (если они непрерывные)
    labels = (df['score'] >= 0.5).astype(int).tolist()
    
    print(f"\nРаспределение классов:")
    print(f"  Положительных: {sum(labels)} ({sum(labels)/len(labels)*100:.1f}%)")
    print(f"  Отрицательных: {len(labels)-sum(labels)} ({(len(labels)-sum(labels))/len(labels)*100:.1f}%)")
    
    # Разделение на train/val/test
    # Train 70%, Val 15%, Test 15%
    X_train, X_temp, y_train, y_temp = train_test_split(
        list(zip(meanings1, meanings2)), labels, 
        test_size=0.3, random_state=42, stratify=labels
    )
    
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.5, random_state=42, stratify=y_temp
    )
    
    train_m1, train_m2 = zip(*X_train)
    val_m1, val_m2 = zip(*X_val)
    test_m1, test_m2 = zip(*X_test)
    
    print(f"\nРазмеры выборок:")
    print(f"  Train: {len(y_train)}")
    print(f"  Val: {len(y_val)}")
    print(f"  Test: {len(y_test)}")
    
    # Токенизатор
    print(f"\nЗагрузка токенизатора {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Datasets
    train_dataset = SemanticShiftDataset(train_m1, train_m2, y_train, tokenizer)
    val_dataset = SemanticShiftDataset(val_m1, val_m2, y_val, tokenizer)
    test_dataset = SemanticShiftDataset(test_m1, test_m2, y_test, tokenizer)
    
    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Модель
    print(f"\nИнициализация модели...")
    model = FrozenEncoderClassifier(model_name=model_name).to(device)
    
    # Подсчет параметров
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Всего параметров: {total_params:,}")
    print(f"  Обучаемых параметров: {trainable_params:,}")
    
    # Loss с class weights
    neg_weight, pos_weight = compute_class_weights(y_train)
    pos_weight_tensor = torch.tensor([pos_weight / neg_weight]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    # Обучение
    print(f"\nНачало обучения...")
    print(f"  Epochs: {num_epochs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Batch size: {batch_size}")
    
    best_val_f1 = 0
    best_epoch = 0
    
    for epoch in range(num_epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print('='*80)
        
        # Обучение
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Train loss: {train_loss:.4f}")
        
        # Валидация
        val_metrics = evaluate(model, val_loader, device)
        print(f"Val metrics: P={val_metrics['precision']:.4f}, "
              f"R={val_metrics['recall']:.4f}, "
              f"F1={val_metrics['f1']:.4f}, "
              f"ROC-AUC={val_metrics['roc_auc']:.4f}")
        
        # Сохранение лучшей модели
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_epoch = epoch + 1
            torch.save(model.state_dict(), 'best_mt0_classifier.pt')
            print(f"✓ Сохранена лучшая модель (F1={best_val_f1:.4f})")
    
    # Загрузка лучшей модели
    print(f"\n{'='*80}")
    print(f"Загрузка лучшей модели (epoch {best_epoch})")
    print('='*80)
    model.load_state_dict(torch.load('best_mt0_classifier.pt'))
    
    # Финальная оценка на test
    test_metrics = evaluate(model, test_loader, device)
    
    print(f"\n{'='*80}")
    print("ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ НА TEST")
    print('='*80)
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    print(f"F1: {test_metrics['f1']:.4f}")
    print(f"ROC-AUC: {test_metrics['roc_auc']:.4f}")
    
    print("\n" + "=" * 80)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("=" * 80)
    print("\nМодель сохранена в: best_mt0_classifier.pt")
    
    return model, tokenizer


if __name__ == "__main__":
    # Можно попробовать разные модели:
    # 'bigscience/mt0-small'  - лучший по статье (F1=0.67, ROC-AUC=0.74)
    # 'bigscience/mt0-base'   - больше, чуть хуже (F1=0.65, ROC-AUC=0.71)
    # 'xlm-roberta-base'      - альтернатива (F1=0.63, ROC-AUC=0.69)
    
    model, tokenizer = train_mt0_classifier(
        data_file='prepared_data.csv',
        model_name='bigscience/mt0-small',
        batch_size=32,
        num_epochs=50,
        learning_rate=1e-3
    )
