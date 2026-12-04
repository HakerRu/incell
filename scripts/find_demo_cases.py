# src/find_demo_cases.py
import json
import pandas as pd
from src.scoring import score_application, _load

# Загружаем порог из конфига
with open("models/config.json", "r") as f:
    threshold = json.load(f)["threshold"]

# Читаем датасет (берем первые 2000 строк для скорости)
df = pd.read_csv("data/cs-training.csv").head(15000)

# Нам нужны только фичи, без target
features = [
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

clear_reject = None
borderline = None

threshold = 0.2124 # Наш порог

print("Ищем идеальные кейсы...")
for index, row in df.iterrows():
    app = row[features].to_dict()
    # Заменяем NaN на медианы (как в реальной системе)
    for k, v in app.items():
        if pd.isna(v):
            app[k] = 0.0 # Для простоты в демо
            
    res = score_application(app)
    prob = res["risk_score"]
    
    # 1. Ищем явный отказ (риск > 0.85)
    if clear_reject is None and prob > 0.75:
        clear_reject = {"app": app, "res": res}
        
    # 2. Ищем пограничный случай (риск прям рядом с порогом 0.2124)
    if borderline is None and 0.19 <= prob <= 0.23:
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
    print("Не нашли. Попробуй увеличить выборку (head(5000)).")

print("\n=== КЕЙС 2: ПОГРАНИЧНЫЙ СЛУЧАЙ ===")
if borderline:
    print(json.dumps(borderline["app"], indent=4, ensure_ascii=False))
    print(f"Вероятность: {borderline['res']['risk_score']:.4f}")
    print("Топ-факторы:", borderline['res']['top_factors'])
else:
    print("Не нашли. Попробуй расширить диапазон (например, 0.15 - 0.25).")