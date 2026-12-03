# tests/test_preprocess.py
import pytest
from src.preprocess import validate_application, FEATURES

def _valid_app():
    """Возвращает валидную заявку (все значения по нулям, кроме дохода)"""
    app = {f: 0.0 for f in FEATURES}
    app["MonthlyIncome"] = 5000.0
    app["NumberOfDependents"] = 0.0
    return app

def test_valid_application_passes():
    """Валидная заявка должна проходить без ошибок"""
    app = _valid_app()
    cleaned = validate_application(app)
    assert cleaned["MonthlyIncome"] == 5000.0

def test_nan_raises():
    """NaN должен вызывать ошибку (защита от пустых данных)"""
    app = _valid_app()
    app["MonthlyIncome"] = float("nan")
    with pytest.raises(ValueError, match="NaN недопустим"):
        validate_application(app)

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
    app2["DebtRatio"] = 1e12  # Слишком много
    with pytest.raises(ValueError, match="слишком большое значение"):
        validate_application(app2)

def test_missing_feature_raises():
    """Если забыли передать признак — должна быть ошибка"""
    app = _valid_app()
    del app["DebtRatio"]
    with pytest.raises(ValueError, match="Отсутствует признак: DebtRatio"):
        validate_application(app)