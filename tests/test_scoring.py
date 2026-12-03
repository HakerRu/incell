import pytest

from src.scoring import score_application, ALLOWED_FEATURES

GOOD_APP = {
    "RevolvingUtilizationOfUnsecuredLines": 0.05,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.2,
    "MonthlyIncome": 120000,
    "NumberOfOpenCreditLinesAndLoans": 5,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 1,
}

BAD_APP = dict(
    GOOD_APP,
    NumberOfTimes90DaysLate=4,
    RevolvingUtilizationOfUnsecuredLines=0.95,
    DebtRatio=3.5,
    MonthlyIncome=15000,
)


def test_contract_keys():
    r = score_application(GOOD_APP)
    for key in ("decision", "risk_score", "threshold",
                "top_factors", "model_version", "warnings"):
        assert key in r


def test_decision_and_score_range():
    r = score_application(GOOD_APP)
    assert r["decision"] in ("одобрение", "отказ")
    assert 0.0 <= r["risk_score"] <= 1.0
    assert r["threshold"] == 0.5


def test_top_factors_policy_and_order():
    r = score_application(BAD_APP)
    factors = r["top_factors"]
    assert 1 <= len(factors) <= 3
    importances = [f["importance"] for f in factors]
    assert importances == sorted(importances, reverse=True)
    for f in factors:
        assert f["feature"] in ALLOWED_FEATURES
        assert f["direction"] in ("increases_risk", "decreases_risk")
        assert isinstance(f["public_name"], str) and f["public_name"]
        assert f["importance"] >= 0


def test_no_sensitive_feature():
    assert "age" not in ALLOWED_FEATURES
    r = score_application(BAD_APP)
    assert all(f["feature"] != "age" for f in r["top_factors"])


def test_deterministic():
    assert score_application(BAD_APP) == score_application(BAD_APP)


def test_empty_application_handled():
    r = score_application({})
    assert "empty_application" in r["warnings"]


def test_bad_type_raises():
    with pytest.raises(ValueError):
        score_application(dict(GOOD_APP, MonthlyIncome="много"))