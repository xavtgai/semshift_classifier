# Классификатор Семантических Переходов

Машинное обучение для оценки качества семантических переходов (semantic shifts) между значениями слов.

## Описание задачи

Классификатор предсказывает числовую оценку от 0 до 1 для пары значений (source → target):
- **1.0** = отличный, нетривиальный семантический переход
- **0.0** = плохой, тривиальный переход

### Примеры

**Хорошие переходы (score → 1):**
- zebra animal → zebra pedestrian crossing
- black → bad
- north → night

**Плохие переходы (score → 0):**
- hungry → very hungry (морфологическая связь)
- teach → teacher (деривация)
- shoe → half-shoe (производное)
- think → suppose (синонимы)
- file → chisel (просто разные инструменты)

## Установка

### 1. Создание виртуального окружения (рекомендуется)

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# или
venv\Scripts\activate  # Windows
```

### 2. Установка зависимостей

```bash
pip install -r requirements.txt
```

Это установит:
- pandas, numpy, scipy
- scikit-learn, xgboost
- sentence-transformers, torch
- matplotlib, seaborn
- tqdm

## Подготовка данных

Поместите ваши файлы в рабочую директорию:

1. **marks.csv** - экспертные оценки
   - Формат: id, language, entry, source, target, good, bad, strange, trash, num_of_marks
   
2. **all_shifts.txt** - пары переходов из базы datsemshift
   - Формат: source \t target (tab-separated, без заголовка)
   
3. **all_realizations.txt** - реализации переходов в языках
   - Формат: source \t target (tab-separated, без заголовка)

## Использование

### Вариант 1: Полный автоматический pipeline

```bash
python run_full_pipeline.py
```

Этот скрипт последовательно выполнит все шаги:
1. Подготовка данных
2. Извлечение признаков
3. Обучение модели
4. Анализ ошибок

### Вариант 2: Пошаговое выполнение

#### Шаг 1: Подготовка данных

```bash
python prepare_data.py
```

Выход: `prepared_data.csv` - объединенный датасет

#### Шаг 2: Извлечение признаков

```bash
python extract_features.py
```

Выход:
- `features_embeddings.npy` - векторные представления
- `features_features.npy` - дополнительные признаки
- `features_feature_names.pkl` - названия признаков

**Примечание:** Этот шаг занимает больше всего времени (10-30 минут в зависимости от размера данных и GPU).

#### Шаг 3: Обучение модели

```bash
python train_classifier.py
```

Выход:
- `semantic_shift_classifier.pkl` - обученная модель
- `feature_names.pkl` - полный список признаков
- `feature_importance.png` - график важности признаков
- `train_predictions.png`, `test_predictions.png` - визуализации

#### Шаг 4: Анализ ошибок

```bash
python analyze_errors.py
```

Выход:
- `error_analysis.csv` - подробный анализ ошибок
- Выводит в консоль типичные ошибки модели

### Использование обученной модели

#### Интерактивный режим

```bash
python predict.py
```

Вводите пары значений и получайте предсказания:

```
Source значение: hungry
Target значение: very hungry
Результат:
  Score: 0.1234
  Классификация: ✗ ПЛОХОЙ переход
  Интерпретация: Очень плохой, тривиальный переход
```

#### Batch предсказания

```bash
python predict.py input.csv output.csv
```

Где `input.csv` содержит колонки `source` и `target`.

#### Использование в коде

```python
from predict import SemanticShiftClassifier

# Инициализация
classifier = SemanticShiftClassifier()

# Одна пара
score = classifier.predict_single("north", "night")
print(f"Score: {score:.4f}")

# Бинарная классификация
is_good, score = classifier.classify("north", "night", threshold=0.5)
print(f"Good: {is_good}, Score: {score:.4f}")

# Batch предсказания
pairs = [
    ("zebra animal", "zebra crossing"),
    ("hungry", "very hungry"),
    ("black", "bad")
]
scores = classifier.predict_batch(pairs)
```

## Структура проекта

```
.
├── requirements.txt              # Зависимости
├── README.md                     # Эта документация
│
├── prepare_data.py               # Шаг 1: подготовка данных
├── extract_features.py           # Шаг 2: извлечение признаков
├── train_classifier.py           # Шаг 3: обучение модели
├── analyze_errors.py             # Шаг 4: анализ ошибок
├── predict.py                    # Использование модели
├── run_full_pipeline.py          # Полный pipeline
│
├── marks.csv                     # Входные данные (экспертные оценки)
├── all_shifts.txt                # Входные данные (переходы)
├── all_realizations.txt          # Входные данные (реализации)
│
├── prepared_data.csv             # Выход шага 1
├── features_*.npy/pkl            # Выход шага 2
├── semantic_shift_classifier.pkl # Выход шага 3 (модель)
├── feature_importance.png        # Выход шага 3 (визуализация)
├── error_analysis.csv            # Выход шага 4
└── *.png                         # Графики и визуализации
```

## Как работает модель

### Признаки

Модель использует два типа признаков:

#### 1. Embeddings (векторные представления)
- Модель: `all-mpnet-base-v2` из sentence-transformers
- Для каждой пары создается:
  - source embedding (768 dim)
  - target embedding (768 dim)
  - difference embedding (768 dim)
  
#### 2. Дополнительные признаки

**Текстовые признаки** (для детекции тривиальных связей):
- Текстовое сходство (SequenceMatcher)
- Общие слова, Jaccard similarity
- Длины строк и их соотношение
- Совпадение начала/конца (префиксы/суффиксы)
- Включение одной строки в другую
- Количество слов

**Embedding признаки**:
- Косинусное сходство
- Евклидово расстояние
- Скалярное произведение
- Manhattan distance

### Алгоритм

- **XGBoost Regressor** с регуляризацией
- Weighted training (вес = количество экспертов)
- Early stopping на validation set
- Предсказания обрезаются в диапазон [0, 1]

## Настройка параметров

### В prepare_data.py

```python
min_experts = 3       # Минимум экспертов для учета примера
exclude_trash = True  # Исключать ли примеры с trash > 0
```

### В extract_features.py

```python
MODEL_NAME = "all-mpnet-base-v2"  # Можно заменить на "all-MiniLM-L6-v2" (быстрее)
batch_size = 128                  # Размер батча для embeddings
```

### В train_classifier.py

```python
TEST_SIZE = 0.15         # Размер тестовой выборки
DO_CV = True             # Делать ли кросс-валидацию
RANDOM_STATE = 42        # Random seed

# Параметры XGBoost
params = {
    'max_depth': 5,
    'learning_rate': 0.03,
    'n_estimators': 1000,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    # ...
}
```

## Метрики качества

Модель оценивается по следующим метрикам:

- **MSE** (Mean Squared Error) - средняя квадратичная ошибка
- **MAE** (Mean Absolute Error) - средняя абсолютная ошибка
- **R²** - коэффициент детерминации
- **Accuracy** - точность бинарной классификации (порог 0.5)
- **Precision, Recall, F1** - для бинарной классификации

## Анализ результатов

После обучения проанализируйте:

1. **feature_importance.png** - какие признаки важнее всего
2. **error_analysis.csv** - где модель делает ошибки
3. **test_predictions.png** - насколько хорошо модель предсказывает

Типичные ошибки:
- **False Positives**: плохие переходы с высоким score
- **False Negatives**: хорошие переходы с низким score

## Troubleshooting

### Ошибка памяти при извлечении признаков

Уменьшите `batch_size` в `extract_features.py`:

```python
batch_size = 64  # или 32
```

### Медленное обучение

1. Используйте более легкую embedding модель:
   ```python
   MODEL_NAME = "all-MiniLM-L6-v2"
   ```

2. Уменьшите `n_estimators` в XGBoost:
   ```python
   'n_estimators': 500
   ```

### Переобучение (overfitting)

Увеличьте регуляризацию:

```python
'reg_alpha': 0.5,
'reg_lambda': 2.0,
'gamma': 0.3,
'max_depth': 4
```

## Требования к железу

- **RAM**: минимум 8 GB, рекомендуется 16 GB
- **GPU**: опционально, ускоряет извлечение embeddings в 5-10 раз
- **Время обучения** (на CPU):
  - Подготовка данных: ~1 минута
  - Извлечение признаков: 15-30 минут
  - Обучение модели: 5-10 минут
  - Анализ: ~2 минуты

## Лицензия

Проект создан для исследовательских целей.

## Контакты

Для вопросов и предложений создавайте issue в репозитории.
