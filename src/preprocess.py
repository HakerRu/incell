# src/preprocess.py
import math
import numpy as np
from src.config import FEATURES, MAX_VALUES

def validate_application(app: dict) -> tuple[dict, list[str]]: # <--- Возвращаем кортеж
    errors = []
    warnings_list = [] # <--- Список предупреждений
    cleaned = {}
    
    extra = set(app.keys()) - set(FEATURES)
    if extra:
        warnings_list.append(f"Лишние признаки проигнорированы: {sorted(extra)}")
    
    for feature in FEATURES:
        if feature not in app or app[feature] is None:
            cleaned[feature] = np.nan
            continue
        
        raw = app[feature]
        if isinstance(raw, bool):
            errors.append(f"{feature}: boolean недопустим")
            continue
            
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{feature}: не число ({raw!r})")
            continue
        
        if math.isinf(value):
            errors.append(f"{feature}: бесконечность недопустима")
            continue
            
        if not math.isnan(value):
            if value < 0:
                errors.append(f"{feature}: отрицательное значение ({value})")
                continue
            if value > MAX_VALUES[feature]:
                errors.append(f"{feature}: слишком большое значение ({value})")
                continue
        
        cleaned[feature] = value
    
    if errors:
        raise ValueError("; ".join(errors))
    
    return cleaned, warnings_list