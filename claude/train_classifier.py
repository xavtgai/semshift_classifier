"""
Обучение классификатора семантических переходов.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from extract_features import load_features

def create_full_feature_matrix(X_embeddings, X_features):
    """Объединение embeddings и дополнительных признаков."""
    return np.hstack([X_embeddings, X_features])


def train_xgboost_model(X_train, y_train, w_train, 
                        X_val, y_val, w_val,
                        params=None):
    """
    Обучение XGBoost модели.
    
    Параметры:
    -----------
    X_train, y_train, w_train : обучающие данные
    X_val, y_val, w_val : валидационные данные
    params : dict, параметры модели
    
    Возвращает:
    -----------
    Обученная модель
    """
    if params is None:
        params = {
            'objective': 'reg:squarederror',
            'max_depth': 5,
            'learning_rate': 0.03,
            'n_estimators': 1000,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': 42,
            'early_stopping_rounds': 50  # В XGBoost >= 2.0 это параметр конструктора
        }
    
    print("Параметры модели:")
    for k, v in params.items():
        print(f"  {k}: {v}")
    
    model = xgb.XGBRegressor(**params)
    
    print("\nОбучение модели...")
    model.fit(
        X_train, y_train,
        sample_weight=w_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=100
    )
    
    return model


def evaluate_model(model, X, y, w, dataset_name="Test"):
    """Оценка модели на датасете."""
    y_pred = model.predict(X)
    y_pred = np.clip(y_pred, 0, 1)
    
    mse = mean_squared_error(y, y_pred, sample_weight=w)
    mae = mean_absolute_error(y, y_pred, sample_weight=w)
    r2 = r2_score(y, y_pred, sample_weight=w)
    
    # Для бинарной классификации (хороший/плохой)
    y_binary = (y > 0.5).astype(int)
    y_pred_binary = (y_pred > 0.5).astype(int)
    accuracy = np.average(y_binary == y_pred_binary, weights=w)
    
    print(f"\n{dataset_name} метрики:")
    print(f"  MSE: {mse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R²: {r2:.4f}")
    print(f"  Accuracy (порог 0.5): {accuracy:.4f}")
    
    return {
        'mse': mse,
        'mae': mae,
        'r2': r2,
        'accuracy': accuracy,
        'predictions': y_pred
    }


def analyze_feature_importance(model, feature_names, top_n=20):
    """Анализ важности признаков."""
    importance = model.feature_importances_
    
    # Создаем DataFrame с важностью
    feat_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    print(f"\nТоп-{top_n} важных признаков:")
    print(feat_importance.head(top_n).to_string(index=False))
    
    # График
    plt.figure(figsize=(10, 8))
    top_features = feat_importance.head(top_n)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance')
    plt.title(f'Top {top_n} Feature Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("\nГрафик важности сохранен в feature_importance.png")
    
    return feat_importance


def plot_predictions(y_true, y_pred, weights, output_file='predictions_plot.png'):
    """Визуализация предсказаний."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Scatter plot
    axes[0].scatter(y_true, y_pred, alpha=0.3, s=weights*10)
    axes[0].plot([0, 1], [0, 1], 'r--', lw=2)
    axes[0].set_xlabel('True Score')
    axes[0].set_ylabel('Predicted Score')
    axes[0].set_title('Predictions vs True Values')
    axes[0].grid(True, alpha=0.3)
    
    # Histogram of errors
    errors = y_pred - y_true
    axes[1].hist(errors, bins=50, weights=weights, alpha=0.7, edgecolor='black')
    axes[1].axvline(0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Prediction Error')
    axes[1].set_ylabel('Frequency (weighted)')
    axes[1].set_title('Distribution of Errors')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nГрафик предсказаний сохранен в {output_file}")


def cross_validate(X, y, weights, n_folds=5, params=None):
    """Кросс-валидация."""
    print(f"\n{'='*80}")
    print(f"КРОСС-ВАЛИДАЦИЯ ({n_folds} folds)")
    print('='*80)
    
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    cv_scores = {
        'mse': [],
        'mae': [],
        'r2': [],
        'accuracy': []
    }
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
        print(f"\nFold {fold}/{n_folds}")
        print("-" * 80)
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        w_train, w_val = weights[train_idx], weights[val_idx]
        
        model = train_xgboost_model(
            X_train, y_train, w_train,
            X_val, y_val, w_val,
            params
        )
        
        metrics = evaluate_model(model, X_val, y_val, w_val, f"Fold {fold}")
        
        for key in cv_scores:
            cv_scores[key].append(metrics[key])
    
    print(f"\n{'='*80}")
    print("РЕЗУЛЬТАТЫ КРОСС-ВАЛИДАЦИИ")
    print('='*80)
    for metric, values in cv_scores.items():
        print(f"{metric.upper()}: {np.mean(values):.4f} ± {np.std(values):.4f}")
    
    return cv_scores


def save_model(model, filepath='semantic_shift_classifier.pkl'):
    """Сохранение модели."""
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nМодель сохранена в {filepath}")


def load_model(filepath='semantic_shift_classifier.pkl'):
    """Загрузка модели."""
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    return model


if __name__ == "__main__":
    # Параметры
    DATA_FILE = "prepared_data.csv"
    FEATURES_PREFIX = "features"
    MODEL_FILE = "semantic_shift_classifier.pkl"
    TEST_SIZE = 0.15
    RANDOM_STATE = 42
    DO_CV = True  # Делать ли кросс-валидацию
    
    print("=" * 80)
    print("ОБУЧЕНИЕ КЛАССИФИКАТОРА СЕМАНТИЧЕСКИХ ПЕРЕХОДОВ")
    print("=" * 80)
    
    # 1. Загрузка данных
    print("\n1. Загрузка данных...")
    print("-" * 80)
    df = pd.read_csv(DATA_FILE)
    print(f"Загружено {len(df)} записей")
    
    # 2. Загрузка признаков
    print("\n2. Загрузка признаков...")
    print("-" * 80)
    X_embeddings, X_features, feature_names = load_features(FEATURES_PREFIX)
    
    # Создаем названия для всех признаков
    emb_dim = X_embeddings.shape[1] // 3
    all_feature_names = (
        [f'src_emb_{i}' for i in range(emb_dim)] +
        [f'tgt_emb_{i}' for i in range(emb_dim)] +
        [f'diff_emb_{i}' for i in range(emb_dim)] +
        feature_names
    )
    
    X = create_full_feature_matrix(X_embeddings, X_features)
    y = df['score'].values
    weights = df['weight'].values
    
    print(f"Размерность X: {X.shape}")
    print(f"Количество признаков: {len(all_feature_names)}")
    
    # 3. Разделение на train/test
    print("\n3. Разделение на train/test...")
    print("-" * 80)
    
    # Стратифицируем по бинаризованному score
    stratify_labels = (y > 0.7).astype(int)
    
    X_train, X_test, y_train, y_test, w_train, w_test, idx_train, idx_test = train_test_split(
        X, y, weights, np.arange(len(X)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_labels
    )
    
    print(f"Train: {len(X_train)} примеров")
    print(f"Test: {len(X_test)} примеров")
    
    # 4. Кросс-валидация (опционально)
    if DO_CV:
        cv_scores = cross_validate(X_train, y_train, w_train, n_folds=5)
    
    # 5. Обучение финальной модели
    print(f"\n{'='*80}")
    print("ОБУЧЕНИЕ ФИНАЛЬНОЙ МОДЕЛИ")
    print('='*80)
    
    # Параметры модели (можно настроить)
    params = {
        'objective': 'reg:squarederror',
        'max_depth': 5,
        'learning_rate': 0.03,
        'n_estimators': 1000,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 3,
        'gamma': 0.1,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'random_state': RANDOM_STATE,
        'early_stopping_rounds': 50
    }
    
    # Используем 20% от train для валидации при обучении
    X_tr, X_val, y_tr, y_val, w_tr, w_val = train_test_split(
        X_train, y_train, w_train,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=(y_train > 0.7).astype(int)
    )
    
    model = train_xgboost_model(X_tr, y_tr, w_tr, X_val, y_val, w_val, params)
    
    # 6. Оценка на train и test
    print(f"\n{'='*80}")
    print("ОЦЕНКА МОДЕЛИ")
    print('='*80)
    
    train_metrics = evaluate_model(model, X_train, y_train, w_train, "Train")
    test_metrics = evaluate_model(model, X_test, y_test, w_test, "Test")
    
    # 7. Анализ важности признаков
    print(f"\n{'='*80}")
    print("АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ")
    print('='*80)
    
    feat_importance = analyze_feature_importance(model, all_feature_names, top_n=25)
    
    # 8. Визуализация
    print(f"\n{'='*80}")
    print("ВИЗУАЛИЗАЦИЯ")
    print('='*80)
    
    plot_predictions(y_test, test_metrics['predictions'], w_test, 'test_predictions.png')
    plot_predictions(y_train, train_metrics['predictions'], w_train, 'train_predictions.png')
    
    # 9. Сохранение модели
    print(f"\n{'='*80}")
    print("СОХРАНЕНИЕ МОДЕЛИ")
    print('='*80)
    
    save_model(model, MODEL_FILE)
    
    # Сохраняем также названия признаков
    with open('feature_names.pkl', 'wb') as f:
        pickle.dump(all_feature_names, f)
    print("Названия признаков сохранены в feature_names.pkl")
    
    print("\n" + "=" * 80)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("=" * 80)
