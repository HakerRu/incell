# src/preprocess.py
import math
import warnings

FEATURES = [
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

# Максимально допустимые значения (защита от мусора)
MAX_VALUES = {
    "RevolvingUtilizationOfUnsecuredLines": 1e5,
    "NumberOfTime30-59DaysPastDueNotWorse": 100,
    "DebtRatio": 1e6,
    "MonthlyIncome": 1e7,
    "NumberOfOpenCreditLinesAndLoans": 100,
    "NumberOfTimes90DaysLate": 100,
    "NumberRealEstateLoansOrLines": 100,
    "NumberOfTime60-89DaysPastDueNotWorse": 100,
    "NumberOfDependents": 50,
}

def validate_application(app: dict) -> dict:
    """Проверяет заявку. Бросает ValueError при NaN/inf/выходе за диапазон."""
    errors = []
    cleaned = {}
    
    for feature in FEATURES:
        if feature not in app:
            errors.append(f"Отсутствует признак: {feature}")
            continue
        
        raw = app[feature]
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{feature}: не число ({raw!r})")
            continue
        
        if math.isnan(value):
            errors.append(f"{feature}: NaN недопустим")
            continue
        if math.isinf(value):
            errors.append(f"{feature}: бесконечность недопустима")
            continue
        if value < 0:
            errors.append(f"{feature}: отрицательное значение ({value})")
            continue
        if value > MAX_VALUES[feature]:
            errors.append(f"{feature}: слишком большое значение ({value})")
            continue
        
        cleaned[feature] = value
    
    # Лишние ключи игнорируем с предупреждением
    extra = set(app.keys()) - set(FEATURES)
    if extra:
        warnings.warn(f"Лишние признаки проигнорированы: {sorted(extra)}", stacklevel=2)
    
    if errors:
        raise ValueError("; ".join(errors))
    
    return cleaned