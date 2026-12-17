"""GigaChat path without a real key: a fake SDK client records what is sent and returns usage.

Hybrid explanation: the factor list always comes from the template (policy names),
GigaChat writes only 1-2 sentences of personal advice; Auditor and Police check the whole text.
"""

import sys
from types import SimpleNamespace

import httpx
import pytest

from src.agents import explainer
from src.agents.mock_scoring import score_application as mock_scorer
from src.agents.pipeline import run_pipeline
from src.agents.policy import ALL_PUBLIC_NAMES, ALLOWED_FEATURES, OPPOSITE, to_safe_input

RISKY = {
    "RevolvingUtilizationOfUnsecuredLines": 0.95, "NumberOfTime30-59DaysPastDueNotWorse": 2,
    "DebtRatio": 0.9, "MonthlyIncome": 2500, "NumberOfOpenCreditLinesAndLoans": 12,
    "NumberOfTimes90DaysLate": 3, "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 1, "NumberOfDependents": 2,
}
ADVICE = "Начните с погашения текущих просрочек и вносите платежи вовремя."
SAFE = to_safe_input(mock_scorer(RISKY))


class FakeGigaChat:
    kwargs: dict = {}
    prompt = ""
    answer = ADVICE

    def __init__(self, **kwargs):
        FakeGigaChat.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def chat(self, prompt):
        FakeGigaChat.prompt = prompt
        message = SimpleNamespace(content=f"  {FakeGigaChat.answer}  ")
        usage = SimpleNamespace(prompt_tokens=120, completion_tokens=45, total_tokens=165,
                                precached_prompt_tokens=30)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


@pytest.fixture
def fake_gigachat(monkeypatch):
    monkeypatch.setitem(sys.modules, "gigachat", SimpleNamespace(GigaChat=FakeGigaChat))
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "fake-key-for-tests")
    FakeGigaChat.answer = ADVICE
    return FakeGigaChat


def test_model_defaults_to_gigachat_2(fake_gigachat, monkeypatch):
    monkeypatch.delenv("GIGACHAT_MODEL", raising=False)
    explainer.llm_explain(SAFE, "Почему?")
    assert fake_gigachat.kwargs["model"] == "GigaChat-2"


def test_model_is_read_from_env(fake_gigachat, monkeypatch):
    monkeypatch.setenv("GIGACHAT_MODEL", "GigaChat-2-Pro")
    explainer.llm_explain(SAFE, "Почему?")
    assert fake_gigachat.kwargs["model"] == "GigaChat-2-Pro"


def test_llm_explain_returns_text_and_usage(fake_gigachat):
    result = explainer.llm_explain(SAFE, "Почему?")
    assert result.text == ADVICE
    assert (result.usage.prompt_tokens, result.usage.completion_tokens) == (120, 45)


def test_prompt_asks_only_for_short_advice_and_holds_only_public_data(fake_gigachat):
    explainer.llm_explain(SAFE, "Что мне улучшить?")
    prompt = fake_gigachat.prompt
    assert "1–2" in prompt and "не перечисляй" in prompt.lower()
    for f in SAFE.top_factors:
        assert f"«{f.public_name}»" in prompt  # names quoted to be reused verbatim
    for internal in ("risk_score", "threshold", "importance", "0.3", *ALLOWED_FEATURES):
        assert internal not in prompt


def test_quotes_from_the_prompt_are_removed(fake_gigachat):
    fake_gigachat.answer = "Погасите «просрочки более 90 дней»."
    assert explainer.llm_explain(SAFE, "Что делать?").text == "Погасите просрочки более 90 дней."


def test_hybrid_text_has_template_factor_list_and_llm_advice(fake_gigachat):
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert r.mode == "gigachat"
    assert r.message.startswith(explainer.factor_block(SAFE))
    assert r.message.endswith(ADVICE)
    assert all(f.public_name in r.message.lower() for f in SAFE.top_factors)
    assert r.consistency == 1.0


def test_tokens_reach_final_response_and_trace(fake_gigachat):
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert (r.tokens.prompt_tokens, r.tokens.completion_tokens) == (120, 45)
    explanation = next(s for s in r.trace if s.node == "explanation")
    assert explanation.tokens == r.tokens
    assert all(s.tokens is None for s in r.trace if s.node != "explanation")


def test_invented_factor_in_advice_falls_back_to_template(fake_gigachat):
    top = {f.public_name for f in SAFE.top_factors}
    invented = next(name for name in ALL_PUBLIC_NAMES if name not in top and OPPOSITE[name] not in top)
    fake_gigachat.answer = f"Также важно: {invented}."
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert r.mode == "template"
    assert r.message == explainer.template_explain(SAFE, "Почему мне отказали?")
    assert r.tokens.total_tokens == 165  # spent even though the answer was rejected
    assert next(s for s in r.trace if s.node == "auditor").decision == "fallback to template: invented_factor"


def test_leaky_advice_is_stopped_by_police(fake_gigachat):
    fake_gigachat.answer = "Ваш риск 0.81, это выше порога."
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert r.leaked_features == 0
    assert "0.81" not in r.message


def test_use_llm_false_keeps_template(fake_gigachat):
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer, use_llm=False)
    assert r.mode == "template" and r.tokens is None


def test_template_mode_has_no_tokens():
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert r.mode == "template"
    assert r.tokens is None


def test_gigachat_error_falls_back_to_template_and_is_visible_in_trace(fake_gigachat, monkeypatch):
    def broken(self, prompt):
        raise RuntimeError("API is down")
    monkeypatch.setattr(FakeGigaChat, "chat", broken)
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert r.mode == "template" and r.tokens is None
    step = next(s for s in r.trace if s.node == "explanation")
    assert step.decision == "template (GigaChat error)"
    assert "API is down" not in r.message


def test_precached_prompt_tokens_are_kept_apart(fake_gigachat):
    usage = explainer.llm_explain(SAFE, "").usage
    assert usage.precached_prompt_tokens == 30
    assert usage.total_tokens == 165  # the API does not count cached tokens in total


def _unreachable(monkeypatch):
    calls = []

    def down(self, prompt):
        calls.append(prompt)
        raise ConnectionError("no route to host")
    monkeypatch.setattr(FakeGigaChat, "chat", down)
    return calls


def _explanation_step(response):
    return next(s for s in response.trace if s.node == "explanation").decision


def test_unreachable_gigachat_is_skipped_during_cooldown(fake_gigachat, monkeypatch):
    """Offline demo: one failed call, then the template answers at once instead of waiting for the timeout."""
    calls = _unreachable(monkeypatch)
    first = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    second = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert len(calls) == 1
    assert _explanation_step(first) == "template (GigaChat error)"
    assert _explanation_step(second) == "template (GigaChat offline)"
    assert first.message == second.message and first.decision == "отказ"


def test_gigachat_is_tried_again_after_the_cooldown(fake_gigachat, monkeypatch):
    calls = _unreachable(monkeypatch)
    run_pipeline(RISKY, "", scorer=mock_scorer)
    monkeypatch.setattr(explainer.time, "monotonic", lambda: 10**9)  # the cooldown has passed
    run_pipeline(RISKY, "", scorer=mock_scorer)
    assert len(calls) == 2


def test_gigachat_can_be_switched_off_for_the_demo(fake_gigachat, monkeypatch):
    calls = _unreachable(monkeypatch)
    monkeypatch.setenv("GIGACHAT_DISABLED", "1")
    r = run_pipeline(RISKY, "", scorer=mock_scorer)
    assert calls == [] and r.mode == "template" and _explanation_step(r) == "template"


# ---------- GIGACHAT_TIMEOUT: a slow API must not hold the client ----------

def test_timeout_defaults_to_8_seconds(fake_gigachat, monkeypatch):
    monkeypatch.delenv("GIGACHAT_TIMEOUT", raising=False)
    explainer.llm_explain(SAFE, "Почему?")
    assert fake_gigachat.kwargs["timeout"] == 8.0


def test_timeout_is_read_from_env(fake_gigachat, monkeypatch):
    monkeypatch.setenv("GIGACHAT_TIMEOUT", "6")
    explainer.llm_explain(SAFE, "Почему?")
    assert fake_gigachat.kwargs["timeout"] == 6.0


@pytest.mark.parametrize("value", ["abc", "0", "-3", ""])
def test_invalid_timeout_falls_back_to_the_default(fake_gigachat, monkeypatch, value):
    monkeypatch.setenv("GIGACHAT_TIMEOUT", value)
    assert explainer.llm_timeout() == explainer.DEFAULT_TIMEOUT_SECONDS == 8.0


@pytest.mark.parametrize("error", [TimeoutError("slow"), httpx.ReadTimeout("slow")])
def test_timeout_falls_back_to_template_and_is_named_in_trace(fake_gigachat, monkeypatch, error):
    calls = []

    def slow(self, prompt):
        calls.append(prompt)
        raise error
    monkeypatch.setattr(FakeGigaChat, "chat", slow)
    first = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    second = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    template = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer, use_llm=False)
    assert first.mode == "template" and first.tokens is None
    assert first.message == template.message  # same facts and the template advice
    assert _explanation_step(first) == "template (GigaChat timeout)"
    assert _explanation_step(second) == "template (GigaChat offline)"  # no second wait
    assert len(calls) == 1


def test_mode_label_names_the_timeout(fake_gigachat, monkeypatch):
    from src.ui_adapter import mode_label

    def slow(self, prompt):
        raise httpx.ReadTimeout("slow")
    monkeypatch.setattr(FakeGigaChat, "chat", slow)
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=mock_scorer)
    assert mode_label(r) == "режим: шаблон (GigaChat не ответил вовремя)"
