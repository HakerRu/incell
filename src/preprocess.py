# src/preprocess.py
import math
import warnings
import numpy as np
from src.config import FEATURES, MAX_VALUES

def validate_application(app: dict) -> dict:
    """Проверяет заявку. NaN и None заменяются на np.nan (заполнятся медианами в scoring)."""
    errors = []
    cleaned = {}
    
    # Лишние признаки игнорируем
    extra = set(app.keys()) - set(FEATURES)
    if extra:
        warnings.warn(f"Лишние признаки проигнорированы: {sorted(extra)}", stacklevel=2)
    
    for feature in FEATURES:
        # Если признака нет или он None, ставим NaN (для заполнения медианой)
        if feature not in app or app[feature] is None:
            cleaned[feature] = np.nan
            continue
        
        raw = app[feature]
        
        # Защита от boolean (True/False)
        if isinstance(raw, bool):
            errors.append(f"{feature}: boolean недопустим")
            continue
            
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{feature}: не число ({raw!r})")
            continue
        
        # Защита от бесконечности
        if math.isinf(value):
            errors.append(f"{feature}: бесконечность недопустима")
            continue
            
        # Если это не NaN, проверяем диапазоны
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
    
    return cleaned