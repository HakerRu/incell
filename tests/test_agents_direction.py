"""Factors are named by direction, and the Fairness Auditor rejects a factor named with the opposite direction.

Also: the dataset column "age" is not a model feature and can never reach the explanation.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from src.agents import auditor, explainer
from src.agents.contracts import PublicFactor, SafeExplanationInput
from src.agents.mock_scoring import score_application as mock_scorer
from src.agents.pipeline import run_pipeline
from src.agents.policy import ALL_PUBLIC_NAMES, ALLOWED_FEATURES, FACTOR_NAMES, OPPOSITE, to_safe_input
from src.config import FEATURES

DIRECTIONS = ("increases_risk", "decreases_risk")


def safe_with(*factors: tuple[str, str], decision: str = "одобрение") -> SafeExplanationInput:
    return SafeExplanationInput(decision=decision, top_factors=[
        PublicFactor(public_name=FACTOR_NAMES[f][d], direction=d, rank=i) for i, (f, d) in enumerate(factors, 1)])


def test_every_feature_has_two_different_names():
    for feature, names in FACTOR_NAMES.items():
        assert set(names) == set(DIRECTIONS), feature
        assert names["increases_risk"] != names["decreases_risk"]
        assert OPPOSITE[names["increases_risk"]] == names["decreases_risk"]


def test_no_name_is_part_of_another():
    # Otherwise the auditor would find "количество ипотек" inside "приемлемое количество ипотек".
    for a in ALL_PUBLIC_NAMES:
        for b in ALL_PUBLIC_NAMES:
            assert a == b or a.lower() not in b.lower(), (a, b)


def test_policy_picks_the_name_by_direction():
    raw = {"decision": "одобрение", "top_factors": [
        {"feature": "NumberOfTimes90DaysLate", "direction": "decreases_risk"},
        {"feature": "RevolvingUtilizationOfUnsecuredLines", "direction": "decreases_risk"},
        {"feature": "DebtRatio", "direction": "increases_risk"},
    ]}
    names = [f.public_name for f in to_safe_input(raw).top_factors]
    assert names == ["нет просрочек более 90 дней", "низкая загрузка по кредитным картам", "высокая долговая нагрузка"]


def test_approval_text_has_no_risky_names_for_positive_factors():
    safe = safe_with(("NumberOfTimes90DaysLate", "decreases_risk"), ("RevolvingUtilizationOfUnsecuredLines", "decreases_risk"))
    text = explainer.template_explain(safe)
    assert "нет просрочек более 90 дней" in text and "низкая загрузка по кредитным картам" in text
    assert "просрочки более 90 дней" not in text.lower() and "высокая загрузка" not in text.lower()
    assert auditor.audit(text, safe) == (1.0, [])


def test_auditor_rejects_a_factor_named_with_the_opposite_direction():
    safe = safe_with(("NumberOfTimes90DaysLate", "decreases_risk"), ("DebtRatio", "decreases_risk"))
    text = explainer.template_explain(safe) + " Но просрочки более 90 дней стоит закрыть."
    _, issues = auditor.audit(text, safe)
    assert "direction_error: нет просрочек более 90 дней" in issues
    assert auditor.direction_errors(text, safe) == 1


def test_direction_error_from_gigachat_falls_back_to_template(monkeypatch):
    class Fake:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def chat(self, prompt):
            message = SimpleNamespace(content=f"Главное — {wrong}.")
            usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10, total_tokens=110)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    good = {"RevolvingUtilizationOfUnsecuredLines": 0.1, "NumberOfTime30-59DaysPastDueNotWorse": 0, "DebtRatio": 0.2,
            "MonthlyIncome": 8000, "NumberOfOpenCreditLinesAndLoans": 5, "NumberOfTimes90DaysLate": 0,
            "NumberRealEstateLoansOrLines": 1, "NumberOfTime60-89DaysPastDueNotWorse": 0, "NumberOfDependents": 0}
    safe = to_safe_input(mock_scorer(good))
    wrong = OPPOSITE[safe.top_factors[0].public_name]
    monkeypatch.setitem(sys.modules, "gigachat", SimpleNamespace(GigaChat=Fake))
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "fake-key-for-tests")
    r = run_pipeline(good, "Почему?", scorer=mock_scorer)
    assert r.mode == "template" and r.message == explainer.template_explain(safe, "Почему?")
    assert next(s for s in r.trace if s.node == "auditor").decision == "fallback to template: direction_error"


def test_age_is_not_a_model_feature_and_never_reaches_the_explanation():
    assert "age" not in FEATURES
    assert "age" not in json.loads(Path("models/config.json").read_text(encoding="utf-8"))["features"]
    assert "age" not in ALLOWED_FEATURES
    safe = to_safe_input({"decision": "отказ", "top_factors": [
        {"feature": "age", "direction": "increases_risk"},
        {"feature": "DebtRatio", "direction": "increases_risk"}]})
    assert [f.public_name for f in safe.top_factors] == ["высокая долговая нагрузка"]
    assert all("возраст" not in name for name in ALL_PUBLIC_NAMES)
