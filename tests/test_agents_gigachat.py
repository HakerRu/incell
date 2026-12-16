"""GigaChat path without a real key: a fake SDK client records what is sent and returns usage."""

import sys
from types import SimpleNamespace

import pytest

from src.agents import explainer
from src.agents.mock_scoring import score_application as mock_scorer
from src.agents.pipeline import run_pipeline
from src.agents.policy import to_safe_input

RISKY = {
    "RevolvingUtilizationOfUnsecuredLines": 0.95, "NumberOfTime30-59DaysPastDueNotWorse": 2,
    "DebtRatio": 0.9, "MonthlyIncome": 2500, "NumberOfOpenCreditLinesAndLoans": 12,
    "NumberOfTimes90DaysLate": 3, "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 1, "NumberOfDependents": 2,
}


class FakeGigaChat:
    kwargs: dict = {}
    answer = ""

    def __init__(self, **kwargs):
        FakeGigaChat.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def chat(self, prompt):
        message = SimpleNamespace(content=f"  {FakeGigaChat.answer}  ")
        usage = SimpleNamespace(prompt_tokens=120, completion_tokens=45, total_tokens=165)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


@pytest.fixture
def fake_gigachat(monkeypatch):
    monkeypatch.setitem(sys.modules, "gigachat", SimpleNamespace(GigaChat=FakeGigaChat))
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "fake-key-for-tests")
    safe = to_safe_input(mock_scorer(RISKY))
    names = ", ".join(f.public_name for f in safe.top_factors)
    FakeGigaChat.answer = f"Заявка отклонена. Причины: {names}."
    return FakeGigaChat


def test_model_defaults_to_gigachat_2(fake_gigachat, monkeypatch):
    monkeypatch.delenv("GIGACHAT_MODEL", raising=False)
    explainer.llm_explain(to_safe_input(mock_scorer(RISKY)), "Почему?")
    assert fake_gigachat.kwargs["model"] == "GigaChat-2"


def test_model_is_read_from_env(fake_gigachat, monkeypatch):
    monkeypatch.setenv("GIGACHAT_MODEL", "GigaChat-2-Pro")
    explainer.llm_explain(to_safe_input(mock_scorer(RISKY)), "Почему?")
    assert fake_gigachat.kwargs["model"] == "GigaChat-2-Pro"


def test_llm_explain_returns_text_and_usage(fake_gigachat):
    result = explainer.llm_explain(to_safe_input(mock_scorer(RISKY)), "Почему?")
    assert result.text == fake_gigachat.answer
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (120, 45)


def test_tokens_reach_final_response_and_trace(fake_gigachat):
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert r.mode == "gigachat"
    assert (r.tokens.prompt_tokens, r.tokens.completion_tokens) == (120, 45)
    explanation = next(s for s in r.trace if s.node == "explanation")
    assert explanation.tokens == r.tokens
    assert all(s.tokens is None for s in r.trace if s.node != "explanation")


def test_tokens_are_counted_even_if_auditor_rejects_the_answer(fake_gigachat):
    fake_gigachat.answer = "Заявка отклонена из-за количества иждивенцев."  # invented reason
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert r.mode == "template"
    assert r.tokens.total_tokens == 165


def test_template_mode_has_no_tokens():
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert r.mode == "template"
    assert r.tokens is None
