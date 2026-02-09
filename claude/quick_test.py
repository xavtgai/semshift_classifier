"""
Быстрая оценка нескольких пар значений.
"""

from predict import SemanticShiftClassifier

def quick_evaluate(pairs):
    """
    Быстрая оценка списка пар.
    
    Параметры:
    -----------
    pairs : list of tuples or list of dicts
        Список пар (meaning1, meaning2) или словарей с ключами 'meaning1', 'meaning2', 'word'
    """
    print("Инициализация классификатора...")
    classifier = SemanticShiftClassifier()
    
    print("\n" + "=" * 100)
    print(f"{'Слово':<20} {'Значение 1':<30} {'Значение 2':<30} {'Score':>8} {'Оценка'}")
    print("=" * 100)
    
    for item in pairs:
        if isinstance(item, dict):
            word = item.get('word', '')
            meaning1 = item['meaning1']
            meaning2 = item['meaning2']
        else:
            word = ''
            meaning1, meaning2 = item
        
        score = classifier.predict_single(meaning1, meaning2)
        
        if score >= 0.8:
            assessment = "Отличный"
        elif score >= 0.6:
            assessment = "Хороший"
        elif score >= 0.4:
            assessment = "Средний"
        elif score >= 0.2:
            assessment = "Плохой"
        else:
            assessment = "Очень плохой"
        
        print(f"{word:<20} {meaning1:<30} {meaning2:<30} {score:>8.4f} {assessment}")
    
    print("=" * 100)


if __name__ == "__main__":
    # Примеры для тестирования
    test_pairs = [
        {'word': 'abla', 'meaning1': 'старшая сестра', 'meaning2': 'сестра, сестрица (обращение)'},
        {'word': 'acı I', 'meaning1': 'горький', 'meaning2': 'горечь'},
        {'word': 'acı II', 'meaning1': 'боль', 'meaning2': 'страдание, мучение'},
        {'word': 'acımak', 'meaning1': 'болеть, ныть', 'meaning2': 'жалеть'},
        {'word': 'aç I', 'meaning1': 'голодный', 'meaning2': 'жаждущий (знаний и т.п.)'},
        {'word': 'açık II', 'meaning1': 'открытый', 'meaning2': 'широкий'},
        {'word': 'açık II', 'meaning1': 'открытый', 'meaning2': 'светлый'},
        {'word': 'açık II', 'meaning1': 'открытый', 'meaning2': 'вакантный'},
        {'word': 'açık II', 'meaning1': 'открытый', 'meaning2': 'ясный, понятный'},
        {'word': 'ad', 'meaning1': 'имя', 'meaning2': 'название'},
        {'word': 'ad', 'meaning1': 'имя', 'meaning2': 'известность'},
        {'word': 'adam', 'meaning1': 'человек', 'meaning2': 'мужчина'},
    ]
    
    quick_evaluate(test_pairs)
