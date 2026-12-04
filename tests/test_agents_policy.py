from src.agents.policy import INTERNAL_FIELDS, to_safe_input

RAW = {
    "decision": "отказ",
    "risk_score": 0.81,
    "threshold": 0.22,
    "top_factors": [
        {"feature": "NumberOfTimes90DaysLate", "public_name": "x", "direction": "increases_risk", "importance": 0.3, "value": 2},
        {"feature": "age", "public_name": "возраст", "direction": "increases_risk", "importance": 0.2, "value": 23},
        {"feature": "DebtRatio", "public_name": "y", "direction": "increases_risk", "importance": 0.1, "value": 0.9},
    ],
    "warnings": [],
    "model_version": "1.0",
}


def test_forbidden_feature_is_dropped():
    safe = to_safe_input(RAW)
    names = [f.public_name for f in safe.top_factors]
    assert "возраст" not in names
    assert names == ["просрочки более 90 дней", "высокая долговая нагрузка"]


def test_no_internal_fields_leave_the_filter():
    dumped = to_safe_input(RAW).model_dump_json()
    for field in INTERNAL_FIELDS - {"feature"}:
        assert field not in dumped
    assert "0.81" not in dumped and "0.22" not in dumped
    assert "NumberOfTimes90DaysLate" not in dumped


def test_ranks_have_no_numeric_weights():
    safe = to_safe_input(RAW)
    assert [f.rank for f in safe.top_factors] == [1, 2]


def test_empty_factors_flagged():
    safe = to_safe_input({"decision": "отказ", "top_factors": [{"feature": "age", "direction": "increases_risk"}]})
    assert safe.top_factors == []
    assert "no_public_factors" in safe.warnings
