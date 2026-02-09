"""
Обновленный классификатор с современными моделями (2024-2025).
Использует multilingual-e5-large или gte-multilingual-base.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, classification_report
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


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


class ModernFrozenEncoderClassifier(nn.Module):
    """
    Классификатор с frozen encoder из современных моделей.
    Архитектура аналогична статье, но с новыми encoders.
    """
    
    def __init__(self, model_name='intfloat/multilingual-e5-large'):
        super().__init__()
        
        print(f"Загрузка модели {model_name}...")
        self.encoder = AutoModel.from_pretrained(model_name)
        
        # Замораживаем encoder
        for param in self.encoder.parameters():
            param.requires_grad = False
        
        # Размерность эмбеддингов
        self.embedding_dim = self.encoder.config.hidden_size
        
        # Classification head
        # Можно сделать посложнее, чем в статье
        self.classifier = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )
    
    def mean_pooling(self, token_embeddings, attention_mask):
        """Mean pooling с учетом attention mask."""
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask
    
    def forward(self, input_ids1, attention_mask1, input_ids2, attention_mask2):
        # Embeddings для обоих значений
        outputs1 = self.encoder(input_ids=input_ids1, attention_mask=attention_mask1)
        embeddings1 = self.mean_pooling(outputs1.last_hidden_state, attention_mask1)
        
        outputs2 = self.encoder(input_ids=input_ids2, attention_mask=attention_mask2)
        embeddings2 = self.mean_pooling(outputs2.last_hidden_state, attention_mask2)
        
        # Concatenate
        combined = torch.cat([embeddings1, embeddings2], dim=1)
        
        # Classification
        output = self.classifier(combined)
        
        return output.squeeze()


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Обучение на одной эпохе."""
    model.train()
    total_loss = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        input_ids1 = batch['input_ids1'].to(device)
        attention_mask1 = batch['attention_mask1'].to(device)
        input_ids2 = batch['input_ids2'].to(device)
        attention_mask2 = batch['attention_mask2'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        outputs = model(input_ids1, attention_mask1, input_ids2, attention_mask2)
        
        loss = criterion(outputs, labels)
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
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='binary'
    )
    roc_auc = roc_auc_score(all_labels, all_probs)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'predictions': all_preds,
        'probabilities': all_probs,
        'labels': all_labels
    }


def train_modern_classifier(
    data_file='prepared_data_balanced.csv',
    model_name='intfloat/multilingual-e5-large',  # Можно изменить
    batch_size=16,  # Меньше для больших моделей
    num_epochs=30,  # Меньше, т.к. модель уже хороша
    learning_rate=1e-3
):
    """
    Обучение с современными моделями.
    
    Доступные модели (2024-2025):
    - 'intfloat/multilingual-e5-large' - ЛУЧШИЙ (560M params)
    - 'Alibaba-NLP/gte-multilingual-base' - быстрый (278M params)
    - 'sentence-transformers/paraphrase-multilingual-mpnet-base-v2' - старый но надежный
    """
    
    print("=" * 80)
    print("ОБУЧЕНИЕ С СОВРЕМЕННЫМИ МОДЕЛЯМИ (2024-2025)")
    print("=" * 80)
    print(f"\nМодель: {model_name}")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Загрузка данных
    print(f"\nЗагрузка данных из {data_file}...")
    df = pd.read_csv(data_file)
    print(f"Загружено {len(df)} записей")
    
    # Подготовка
    meanings1 = df['source'].tolist()
    meanings2 = df['target'].tolist()
    labels = (df['score'] >= 0.5).astype(int).tolist()
    
    print(f"\nРаспределение классов:")
    print(f"  Positive: {sum(labels)} ({sum(labels)/len(labels)*100:.1f}%)")
    print(f"  Negative: {len(labels)-sum(labels)} ({(len(labels)-sum(labels))/len(labels)*100:.1f}%)")
    
    if abs(sum(labels)/len(labels) - 0.5) > 0.15:
        print("\n⚠️  ВНИМАНИЕ: Дисбаланс классов > 15%!")
        print("   Рекомендуется запустить prepare_data_balanced.py")
    
    # Разделение данных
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
    
    print(f"\nРазмеры выборок: Train={len(y_train)}, Val={len(y_val)}, Test={len(y_test)}")
    
    # Токенизатор и datasets
    print(f"\nЗагрузка токенизатора...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    train_dataset = SemanticShiftDataset(train_m1, train_m2, y_train, tokenizer)
    val_dataset = SemanticShiftDataset(val_m1, val_m2, y_val, tokenizer)
    test_dataset = SemanticShiftDataset(test_m1, test_m2, y_test, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    
    # Модель
    print(f"\nИнициализация модели...")
    model = ModernFrozenEncoderClassifier(model_name=model_name).to(device)
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Параметров: {total:,} (обучаемых: {trainable:,})")
    
    # Loss и optimizer
    # Используем class weights если есть небольшой дисбаланс
    pos_weight = (len(labels) - sum(labels)) / sum(labels)
    criterion = nn.BCELoss(weight=None)  # Можно добавить weight если нужно
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    # Обучение
    print(f"\nОбучение: {num_epochs} epochs, lr={learning_rate}, batch_size={batch_size}")
    
    best_val_f1 = 0
    best_epoch = 0
    patience = 10
    patience_counter = 0
    
    for epoch in range(num_epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{num_epochs}")
        print('='*80)
        
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Train loss: {train_loss:.4f}")
        
        val_metrics = evaluate(model, val_loader, device)
        print(f"Val: P={val_metrics['precision']:.4f}, "
              f"R={val_metrics['recall']:.4f}, "
              f"F1={val_metrics['f1']:.4f}, "
              f"AUC={val_metrics['roc_auc']:.4f}")
        
        # Early stopping
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save(model.state_dict(), 'best_modern_classifier.pt')
            print(f"✓ Новая лучшая модель (F1={best_val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping на epoch {epoch+1}")
                break
    
    # Загрузка лучшей модели
    print(f"\n{'='*80}")
    print(f"Загрузка лучшей модели (epoch {best_epoch})")
    print('='*80)
    model.load_state_dict(torch.load('best_modern_classifier.pt'))
    
    # Финальная оценка
    test_metrics = evaluate(model, test_loader, device)
    
    print(f"\n{'='*80}")
    print("ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ")
    print('='*80)
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall:    {test_metrics['recall']:.4f}")
    print(f"F1 Score:  {test_metrics['f1']:.4f}")
    print(f"ROC-AUC:   {test_metrics['roc_auc']:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        test_metrics['labels'],
        test_metrics['predictions'],
        target_names=['Bad', 'Good']
    ))
    
    print("\n" + "=" * 80)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("=" * 80)
    print("\nМодель сохранена в: best_modern_classifier.pt")
    print(f"Токенизатор: {model_name}")
    
    return model, tokenizer


if __name__ == "__main__":
    # Выбор модели (от лучшей к быстрой):
    
    # Вариант 1: multilingual-e5-large (ЛУЧШИЙ, но большой)
    model, tokenizer = train_modern_classifier(
        data_file='prepared_data_balanced.csv',
        model_name='intfloat/multilingual-e5-large',
        batch_size=16,  # меньше из-за размера модели
        num_epochs=30,
        learning_rate=1e-3
    )
    
    # Вариант 2: gte-multilingual-base (быстрый и хороший)
    # model, tokenizer = train_modern_classifier(
    #     data_file='prepared_data_balanced.csv',
    #     model_name='Alibaba-NLP/gte-multilingual-base',
    #     batch_size=32,
    #     num_epochs=30,
    #     learning_rate=1e-3
    # )
    
    # Вариант 3: старый проверенный
    # model, tokenizer = train_modern_classifier(
    #     data_file='prepared_data_balanced.csv',
    #     model_name='sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
    #     batch_size=32,
    #     num_epochs=30,
    #     learning_rate=1e-3
    # )
