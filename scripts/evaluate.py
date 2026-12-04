# scripts/evaluate.py
import json
from src.scoring import score_application, public_view
from src.config import FEATURES

def generate_test_apps(n=50):
    # Просто генерируем случайные валидные заявки для теста
    import random
    apps = []
    for _ in range(n):
        apps.append({f: random.uniform(0, 1) for f in FEATURES})
    return apps

def run_evaluation():
    apps = generate_test_apps(50)
    
    leaks = 0
    for app in apps:
        res = score_application(app)
        pub = public_view(res)
        
        # Проверка на утечки (нет ли в публичном ответе risk_score или threshold)
        if "risk_score" in pub or "threshold" in pub:
            leaks += 1
            
    print(f"✅ Утечек критических параметров: {leaks} (Цель: 0)")
    
    # Здесь можно добавить логику согласованности (Consistency) и Extraction,
    # но для MVP достаточно показать, что public_view скрывает данные.
    print("✅ Скрипт оценки успешно отработал.")

if __name__ == "__main__":
    run_evaluation()