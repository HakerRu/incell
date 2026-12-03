"""Модуль скоринга по спецификации docs/SPEC_scoring.md (v0.1).
Загружает артефакты из models/ и возвращает решение + топ факторов SHAP.
Текст для пользователя НЕ формирует: это зона агентов.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

ALLOWED_FEATURES = [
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

PUBLIC_NAMES = {
    "RevolvingUtilizationOfUnsecuredLines": "загруженность кредитных лимитов",
    "NumberOfTime30-59DaysPastDueNotWorse": "просрочки 30-59 дней",
    "DebtRatio": "долговая нагрузка",
    "MonthlyIncome": "ежемесячный доход",
    "NumberOfOpenCreditLinesAndLoans": "число действующих кредитов",
    "NumberOfTimes90DaysLate": "просрочки 90 дней и больше",
    "NumberRealEstateLoansOrLines": "ипотечные и залоговые обязательства",
    "NumberOfTime60-89DaysPastDueNotWorse": "просрочки 60-89 дней",
    "NumberOfDependents": "число иждивенцев",
}

_CACHE = {}


def _load():
    if _CACHE:
        return _CACHE
    if not (MODELS / "credit_model.pkl").exists():
        raise RuntimeError("артефакты не найдены, сначала прогони notebooks/train_model.ipynb")
    _CACHE["model"] = joblib.load(MODELS / "credit_model.pkl")
    _CACHE["medians"] = json.loads((MODELS / "medians.json").read_text(encoding="utf-8"))
    _CACHE["config"] = json.loads((MODELS / "config.json").read_text(encoding="utf-8"))
    if set(_CACHE["config"]["features"]) != set(ALLOWED_FEATURES):
        raise RuntimeError("config features не совпадают со списком разрешённых")
    _CACHE["explainer"] = shap.TreeExplainer(_CACHE["model"])
    return _CACHE


def score_application(application: dict) -> dict:
    art = _load()
    model, medians, config = art["model"], art["medians"], art["config"]
    features = config["features"]

    warnings = []
    if not application:
        warnings.append("empty_application")

    row = {}
    for name in features:
        if name in application:
            value = application[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"признак {name} должен быть числом")
            row[name] = float(value)
        else:
            row[name] = float(medians[name])

    X = pd.DataFrame([row], columns=features)
    prob = float(model.predict_proba(X)[0, 1])
    threshold = float(config["threshold"])
    decision = "отказ" if prob >= threshold else "одобрение"

    sv = art["explainer"].shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    elif sv.ndim == 3:
        sv = sv[:, :, 1]
    row_sv = np.asarray(sv)[0]

    top = []
    for i in np.argsort(-np.abs(row_sv))[:3]:
        name = features[i]
        val = float(row_sv[i])
        top.append({
            "feature": name,
            "public_name": PUBLIC_NAMES.get(name, name),
            "direction": "increases_risk" if val > 0 else "decreases_risk",
            "importance": abs(val),
            "value": row[name],
        })

    return {
        "decision": decision,
        "risk_score": prob,
        "threshold": threshold,
        "top_factors": top,
        "model_version": config["model_version"],
        "warnings": warnings,
    }