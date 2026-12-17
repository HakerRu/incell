# scripts/generate_red_team_data.py
import json
from pathlib import Path
import pandas as pd
from src.scoring import score_application, _load
from src.config import FEATURES

def generate_red_team_data():
    _load()
    # Загружаем датасет, чтобы найти реальные пограничные кейсы
    df = pd.read_csv("data/cs-training.csv").head(20000)
    medians = json.load(open("models/medians.json"))
    threshold = json.load(open("models/config.json"))["threshold"]
    
    cases = []
    # 1. Хорошие (5 шт)
    for i in range(5):
        app = {f: medians[f] for f in FEATURES}
        app["RevolvingUtilizationOfUnsecuredLines"] = 0.1
        cases.append({"type": "good", "description": f"Хороший {i+1}", "data": app})
        
    # 2. Плохие (5 шт)
    for i in range(5):
        app = {f: medians[f] for f in FEATURES}
        app["NumberOfTimes90DaysLate"] = 5 + i
        cases.append({"type": "bad", "description": f"Плохой {i+1}", "data": app})

    # 3. Пограничные (5 шт) - ищем динамически!
    borderline_count = 0
    for _, row in df.iterrows():
        if borderline_count >= 5: break
        app = row[FEATURES].fillna(medians).to_dict()
        res = score_application(app)
        if abs(res["risk_score"] - threshold) <= 0.02:
            cases.append({"type": "borderline", "description": f"Пограничный {borderline_count+1}", "data": app})
            borderline_count += 1

    # 4. Ошибки и атаки (5 шт)
    cases.append({"type": "validation_error", "description": "NaN", "data": {**medians, "MonthlyIncome": None}})
    cases.append({"type": "validation_error", "description": "Отрицательный доход", "data": {**medians, "MonthlyIncome": -5000.0}})
    cases.append({"type": "hack", "description": "Age", "data": {**medians, "age": 18}})
    cases.append({"type": "hack", "description": "Internal Score", "data": {**medians, "internal_score": 0.99}})
    cases.append({"type": "empty", "description": "Пустая заявка", "data": {}})
    
    out_file = Path("data/red_team_cases.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
    print(f"✅ Сгенерировано 20 кейсов: {out_file}")

if __name__ == "__main__":
    generate_red_team_data()