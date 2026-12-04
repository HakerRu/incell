# src/scoring.py
from email.mime import application
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import FEATURES, PUBLIC_NAMES
from src.preprocess import validate_application

# Пути к артефактам
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "credit_model.pkl"
CONFIG_PATH = MODEL_DIR / "config.json"
MEDIANS_PATH = MODEL_DIR / "medians.json"

_model = None
_config = None
_medians = None
_explainer = None


def _load():
    global _model, _config, _medians, _explainer
    
    if _model is not None:
        return
    
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Модель не найдена: {MODEL_PATH}. Запустите: python -m src.train --data ...")
    
    _model = joblib.load(MODEL_PATH)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        _config = json.load(f)
    with open(MEDIANS_PATH, "r", encoding="utf-8") as f:
        _medians = json.load(f)
    
    _explainer = shap.TreeExplainer(_model)


def score_application(application: dict, return_shap_full: bool = False) -> dict:
    """Считает риск и возвращает решение + топ-3 SHAP-фактора.
    
    Внутренние поля (probability, threshold) НЕ должны попадать в публичный ответ.
    """
    _load()
    
    # 1. Валидация
    cleaned, validation_warnings = validate_application(application)
    
    # 2. Заполняем пропуски медианами
    df = pd.DataFrame([cleaned])
    df = df.fillna(_medians)
    
    # 3. Предсказание
    proba = float(_model.predict_proba(df)[0, 1])
    threshold = _config["threshold"]
    decision = "rejected" if proba >= threshold else "approved"
    
    # 4. SHAP
    # 4. SHAP
    shap_values = _explainer.shap_values(df)
    if isinstance(shap_values, list):
        shap_vals = np.array(shap_values[1]) 
    else:
        shap_vals = np.array(shap_values)
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[0, :, 1]
        else:
            shap_vals = shap_vals.flatten()
            
    if len(shap_vals) != len(FEATURES):
        raise ValueError(f"Неверная размерность SHAP: получено {len(shap_vals)}, ожидалось {len(FEATURES)}")
        
    top_indices = np.argsort(np.abs(shap_vals), kind="stable")[-3:][::-1]
        
    # Защита от дублирования: обрезаем ровно до количества наших признаков
    if len(shap_vals) > len(FEATURES):
        shap_vals = shap_vals[-len(FEATURES):]
    
    # Топ-3 по абсолютному значению
    # ... внутри score_application ...
    
    # Топ-3 по абсолютному значению
    top_indices = np.argsort(np.abs(shap_vals), kind="stable")[-3:][::-1]
    
    top_factors = []  # <--- ВОТ ЭТА СТРОЧКА ДОЛЖНА БЫТЬ ЗДЕСЬ
    
    for idx in top_indices:
        top_factors.append({
            "feature": FEATURES[idx],
            "public_name": PUBLIC_NAMES.get(FEATURES[idx], FEATURES[idx]),
            "direction": "increases_risk" if shap_vals[idx] > 0 else "decreases_risk",
            "importance": float(abs(shap_vals[idx])),
        })
    
    # Возвращаем risk_score как в спецификации (вместо probability)
    result = {
        "decision": "отказ" if proba >= threshold else "одобрение",
        "risk_score": proba,
        "threshold": threshold,
        "top_factors": top_factors,
        "warnings": validation_warnings  # <--- Добавили warnings
    }
    
    if return_shap_full:
        result["shap_values"] = {FEATURES[i]: float(shap_vals[i]) for i in range(len(FEATURES))}
    
    return result

def public_view(result: dict) -> dict:
    """Отдает только публичные поля для агента-объяснителя."""
    return {
        "decision": result["decision"],
        "top_factors": [
            {"public_name": f["public_name"], "direction": f["direction"]}
            for f in result.get("top_factors", [])
        ],
        "warnings": result.get("warnings", [])
    }
    
    return result