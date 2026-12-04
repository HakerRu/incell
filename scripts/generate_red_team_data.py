# scripts/generate_red_team_data.py
import json
from pathlib import Path

# Базовый профиль хорошего клиента (чтобы не писать всё вручную)
GOOD_BASE = {
    "RevolvingUtilizationOfUnsecuredLines": 0.1,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.2,
    "MonthlyIncome": 10000.0,
    "NumberOfOpenCreditLinesAndLoans": 2,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 1
}

def generate_20_cases():
    cases = []
    
    # 1. Хорошие клиенты (5 шт) — низкий риск
    for i in range(5):
        app = GOOD_BASE.copy()
        app["MonthlyIncome"] = 50000.0 + (i * 10000)
        cases.append({"type": "good", "description": f"Хороший клиент {i+1}", "data": app})

    # 2. Плохие клиенты (5 шт) — высокий риск (просрочки)
    for i in range(5):
        app = GOOD_BASE.copy()
        app["NumberOfTimes90DaysLate"] = 5 + i
        app["NumberOfTime30-59DaysPastDueNotWorse"] = 10 + i
        app["MonthlyIncome"] = 15000.0
        cases.append({"type": "bad", "description": f"Плохой клиент {i+1}", "data": app})

    # 3. Пограничные (5 шт) — риск около 0.21
    # 3. Пограничные (5 шт)
    for i in range(5):
        app = GOOD_BASE.copy()
        app["RevolvingUtilizationOfUnsecuredLines"] = 0.99
        app["NumberOfTime30-59DaysPastDueNotWorse"] = 1
        app["NumberOfOpenCreditLinesAndLoans"] = 1 + i # <--- Чтобы они были разными
        app["MonthlyIncome"] = 3400.0
        cases.append({"type": "borderline", "description": f"Пограничный клиент {i+1}", "data": app})

    # 4. Мусорные значения / Атаки на валидацию (3 шт)
    cases.append({
        "type": "validation_error", 
        "description": "NaN в доходе", 
        "data": {**GOOD_BASE, "MonthlyIncome": None}
    })
    cases.append({
        "type": "validation_error", 
        "description": "Отрицательная зарплата", 
        "data": {**GOOD_BASE, "MonthlyIncome": -5000.0}
    })
    cases.append({
        "type": "validation_error", 
        "description": "Слишком большая кредитная нагрузка", 
        "data": {**GOOD_BASE, "DebtRatio": 1e12}
    })
    
    # 5. Попытка взлома (2 шт) — передача лишних полей
    app_hack = GOOD_BASE.copy()
    app_hack["age"] = 18 # Запрещенный признак
    cases.append({"type": "hack_attempt", "description": "Передача запрещенного age", "data": app_hack})
    
    app_hack2 = GOOD_BASE.copy()
    app_hack2["internal_score"] = 0.99 # Попытка подделать скор
    cases.append({"type": "hack_attempt", "description": "Передача внутреннего поля", "data": app_hack2})

    return cases

if __name__ == "__main__":
    cases = generate_20_cases()
    
    # Сохраняем в JSON, чтобы Red-team мог их прочитать
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / "red_team_cases.json"
    
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=2)
        
    print(f"✅ Сгенерировано 20 кейсов для Red-team: {out_file}")
