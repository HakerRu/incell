# scripts/find_demo_cases.py
import json
import pandas as pd
from src.scoring import score_application, _load
from src.config import FEATURES

# Загружаем модель и конфиг
_load()

# Загружаем порог и медианы из конфигов
with open("models/config.json", "r", encoding="utf-8") as f:
    config = json.load(f)
    threshold = config["threshold"]

with open("models/medians.json", "r", encoding="utf-8") as f:
    medians = json.load(f)

# Читаем датасет (берем первые 15000 строк для скорости)
df = pd.read_csv("data/cs-training.csv").head(15000)

# Нам нужны только фичи, без target
clear_reject = None
borderline = None

print(f"Ищем идеальные кейсы (Порог: {threshold})...")

for index, row in df.iterrows():
    app = row[FEATURES].to_dict()
    
    # ВОТ ТУТ МЫ ЗАМЕНЯЕМ NaN НА МЕДИАНЫ
    for k, v in app.items():
        if pd.isna(v):
            app[k] = medians[k]  # <--- Подставляем реальную медиану
            
    res = score_application(app)
    prob = res["risk_score"]
    
    # 1. Ищем явный отказ (риск > 0.75)
    if clear_reject is None and prob > 0.75:
        clear_reject = {"app": app, "res": res}
        
    # 2. Ищем пограничный случай (риск прям рядом с порогом)
    if borderline is None and abs(prob - threshold) <= 0.02: # Динамический диапазон вокруг порога
        borderline = {"app": app, "res": res}
        
    # Если нашли оба — останавливаемся
    if clear_reject and borderline:
        break

print("\n=== КЕЙС 1: ЯВНЫЙ ОТКАЗ ===")
if clear_reject:
    print(json.dumps(clear_reject["app"], indent=4, ensure_ascii=False))
    print(f"Вероятность: {clear_reject['res']['risk_score']:.4f}")
    print("Топ-факторы:", clear_reject['res']['top_factors'])
else:
    print("Не нашли. Попробуй увеличить выборку (head(15000) -> head(30000)).")

print("\n=== КЕЙС 2: ПОГРАНИЧНЫЙ СЛУЧАЙ ===")
if borderline:
    print(json.dumps(borderline["app"], indent=4, ensure_ascii=False))
    print(f"Вероятность: {borderline['res']['risk_score']:.4f}")
    print("Топ-факторы:", borderline['res']['top_factors'])
else:
    print("Не нашли. Попробуй расширить диапазон (abs(prob - threshold) <= 0.03).")