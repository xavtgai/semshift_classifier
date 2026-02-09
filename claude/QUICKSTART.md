# Быстрый старт

## Минимальная инструкция для запуска

### 1. Установка

```bash
pip install -r requirements.txt
```

### 2. Подготовка данных

Положите файлы в ту же папку, где скрипты:
- `marks.csv`
- `all_shifts.txt`
- `all_realizations.txt`

### 3. Запуск

```bash
python run_full_pipeline.py
```

Или пошагово:

```bash
python prepare_data.py
python extract_features.py
python train_classifier.py
python analyze_errors.py
```

### 4. Использование модели

```bash
python predict.py
```

И вводите пары значений интерактивно.

## Ожидаемое время выполнения

- Подготовка: ~1 мин
- Признаки: ~20 мин (можно ускорить с GPU)
- Обучение: ~7 мин
- Анализ: ~2 мин

**Итого: ~30 минут**

## Что получится на выходе

1. **semantic_shift_classifier.pkl** - обученная модель
2. **feature_importance.png** - график важности признаков
3. **error_analysis.csv** - анализ ошибок
4. Различные графики и статистики

## Проблемы?

- Не хватает памяти → уменьшите `batch_size` в `extract_features.py`
- Медленно → используйте модель `all-MiniLM-L6-v2` вместо `all-mpnet-base-v2`
- Ошибки импорта → проверьте, что установили все из `requirements.txt`

Подробности в README.md
