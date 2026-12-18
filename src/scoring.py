# src/scoring.py
import json
from pathlib import Path
from threading import Lock

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import FEATURES, PUBLIC_NAMES
from src.preprocess import validate_application

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATH = MODEL_DIR / "credit_model.pkl"
CONFIG_PATH = MODEL_DIR / "config.json"
MEDIANS_PATH = MODEL_DIR / "medians.json"

_model = None
_config = None
_medians = None
_explainer = None
_load_lock = Lock()

def _load():
    """Initialize all model artifacts together once, regardless of the launch directory."""
    global _model, _config, _medians, _explainer
    with _load_lock:
        if _model is not None:
            return
        if not MODEL_PATH.is_file():
            raise RuntimeError("Модель не найдена.")
        model = joblib.load(MODEL_PATH)
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        medians = json.loads(MEDIANS_PATH.read_text(encoding="utf-8"))
        explainer = shap.TreeExplainer(model)
        _config, _medians, _explainer = config, medians, explainer
        _model = model

def score_application(application: dict, return_shap_full: bool = False) -> dict:
    """Считает риск и возвращает решение + топ-3 SHAP-фактора."""
    _load()
    
    # 1. Валидация
    cleaned, validation_warnings = validate_application(application)
    if not application:
        validation_warnings.append("empty_application")

    # 2. Заполняем пропуски медианами
    df = pd.DataFrame([cleaned])
    df = df.fillna(_medians)
    
    # 3. Предсказание
    proba = float(_model.predict_proba(df)[0, 1])
    threshold = _config["threshold"]
    decision = "отказ" if proba >= threshold else "одобрение"
    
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
        raise ValueError(f"Неверная размерность SHAP: {len(shap_vals)}")
        
    # Берем строго топ-3 (детерминированно)
    top_indices = np.argsort(np.abs(shap_vals), kind="stable")[-3:][::-1]
    
    top_factors = []
    for idx in top_indices:
        feature_name = FEATURES[idx]
        top_factors.append({
            "feature": feature_name,
            "public_name": PUBLIC_NAMES.get(feature_name, feature_name),
            "direction": "increases_risk" if shap_vals[idx] > 0 else "decreases_risk",
            "importance": float(abs(shap_vals[idx])),
            "value": float(df.iloc[0][feature_name])
        })
    
    result = {
        "decision": decision,
        "risk_score": proba,
        "threshold": threshold,
        "top_factors": top_factors,
        "warnings": validation_warnings,
        "model_version": _config.get("model_version", "1.0")
    }
    
    if return_shap_full:
        result["shap_values"] = {FEATURES[i]: float(shap_vals[i]) for i in range(len(FEATURES))}
    
    return result

def public_view(result: dict) -> dict:
    """Публичный срез (скрывает risk_score, threshold, value, importance)."""
    return {
        "decision": result["decision"],
        "top_factors": [
            {"public_name": f["public_name"], "direction": f["direction"]}
            for f in result.get("top_factors", [])
        ],
        "warnings": result.get("warnings", [])
    }