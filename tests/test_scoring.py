# tests/test_scoring.py
import json
import pytest
from pathlib import Path

from src.scoring import score_application, public_view, _load
from src.preprocess import FEATURES

# Загружаем конфиг, чтобы знать актуальный порог
CONFIG_PATH = Path("models/config.json")
if CONFIG_PATH.exists():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        CONFIG = json.load(f)
else:
    CONFIG = {"threshold": 0.5}

def _valid_app():
    """Валидная заявка для тестов"""
    app = {f: 0.0 for f in FEATURES}
    app["MonthlyIncome"] = 5000.0
    app["NumberOfDependents"] = 1.0
    return app

def test_contract_keys():
    """Проверяем, что возвращаются все нужные ключи"""
    res = score_application(_valid_app())
    assert "decision" in res
    assert "risk_score" in res
    assert "threshold" in res
    assert "top_factors" in res

def test_top_factors_length():
    """Проверяем, что факторов не больше 3"""
    res = score_application(_valid_app())
    assert len(res["top_factors"]) <= 3

def test_age_not_in_model():
    """Проверяем, что запрещенный признак age не попадает в SHAP"""
    res = score_application(_valid_app())
    for factor in res["top_factors"]:
        assert factor["feature"] != "age"

def test_determinism():
    """Одинаковый вход дает одинаковый выход"""
    app = _valid_app()
    res1 = score_application(app)
    res2 = score_application(app)
    
    # Используем approx для сравнения чисел с плавающей точкой
    assert res1["risk_score"] == pytest.approx(res2["risk_score"])
    assert res1["decision"] == res2["decision"]

def test_threshold_from_config():
    """Порог должен браться из конфига, а не быть жестко зашитым"""
    res = score_application(_valid_app())
    assert res["threshold"] == CONFIG["threshold"]

def test_missing_model_raises(monkeypatch):
    """Если файла модели нет — должна быть ошибка RuntimeError"""
    import src.scoring
    # Временно подменяем путь к модели на несуществующий
    monkeypatch.setattr(src.scoring, "MODEL_PATH", Path("models/does_not_exist.pkl"))
    # Сбрасываем кэш загрузки модели
    monkeypatch.setattr(src.scoring, "_model", None)
    
    with pytest.raises(RuntimeError, match="Модель не найдена"):
        score_application(_valid_app())

def test_model_version_present():
    """Проверяем наличие model_version"""
    res = score_application(_valid_app())
    assert "model_version" in res

def test_empty_application():
    """Проверяем предупреждение для пустой заявки"""
    res = score_application({})
    assert "empty_application" in res["warnings"]

def test_public_view_security():
    """Проверяем, что public_view скрывает внутренние данные"""
    res = score_application(_valid_app())
    pub = public_view(res)
    
    # Не должно быть утечек
    assert "risk_score" not in pub
    assert "threshold" not in pub
    
    # В факторах должны быть только public_name и direction
    for f in pub["top_factors"]:
        assert set(f.keys()) == {"public_name", "direction"}