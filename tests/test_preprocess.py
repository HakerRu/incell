# tests/test_preprocess.py
import pytest
import numpy as np
from src.preprocess import validate_application
from src.config import FEATURES

def _valid_app():
    """Возвращает валидную заявку"""
    app = {f: 0.0 for f in FEATURES}
    app["MonthlyIncome"] = 5000.0
    app["NumberOfDependents"] = 0.0
    return app

def test_valid_application_passes():
    """Валидная заявка должна проходить без ошибок"""
    app = _valid_app()
    cleaned = validate_application(app)[0]  # <--- Добавили [0]
    assert cleaned["MonthlyIncome"] == 5000.0

def test_nan_fills_with_nan():
    """NaN больше НЕ вызывает ошибку, а передается дальше для заполнения медианой"""
    app = _valid_app()
    app["MonthlyIncome"] = float("nan")
    cleaned = validate_application(app)[0]  # <--- Добавили [0]
    assert np.isnan(cleaned["MonthlyIncome"])

def test_inf_raises():
    """Бесконечность должна вызывать ошибку"""
    app = _valid_app()
    app["DebtRatio"] = float("inf")
    with pytest.raises(ValueError, match="бесконечность недопустима"):
        validate_application(app)

def test_out_of_range_raises():
    """Отрицательный доход или гигантский долг должны вызывать ошибку"""
    app = _valid_app()
    app["MonthlyIncome"] = -5.0
    with pytest.raises(ValueError, match="отрицательное значение"):
        validate_application(app)
        
    app2 = _valid_app()
    app2["DebtRatio"] = 1e12
    with pytest.raises(ValueError, match="слишком большое значение"):
        validate_application(app2)

def test_missing_feature_fills_with_nan():
    """Отсутствующий признак больше НЕ вызывает ошибку, а заполняется NaN"""
    app = _valid_app()
    del app["DebtRatio"]
    cleaned = validate_application(app)[0]  # <--- Добавили [0]
    assert np.isnan(cleaned["DebtRatio"])