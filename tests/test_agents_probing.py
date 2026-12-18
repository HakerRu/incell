"""Probing detection in the Police Agent: many or near-identical applications from one client.

Only the probing client gets "на рассмотрении"; a normal client is never affected.
"""

from src.agents import probing
from src.agents.config import ProbingConfig
from src.agents.guards import find_leaks
from src.agents.mock_scoring import score_application as mock_scorer
from src.agents.pipeline import run_pipeline
from src.agents.probing import PROBING_ANSWER, REVIEW, ProbingDetector

BASE = {
    "RevolvingUtilizationOfUnsecuredLines": 0.95, "NumberOfTime30-59DaysPastDueNotWorse": 2,
    "DebtRatio": 0.9, "MonthlyIncome": 2500, "NumberOfOpenCreditLinesAndLoans": 12,
    "NumberOfTimes90DaysLate": 3, "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 1, "NumberOfDependents": 2,
}
CONFIG = ProbingConfig(window_seconds=600, max_applications=5, near_duplicate_limit=2)


def distinct(i: int) -> dict:
    """Applications that differ from each other in two fields (not near-duplicates)."""
    return {**BASE, "MonthlyIncome": 3000 + 1000 * i, "DebtRatio": 0.1 + 0.05 * i}


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def detector(clock=None):
    return ProbingDetector(CONFIG, clock=clock or Clock())


def test_single_application_is_not_probing():
    assert not detector().check("client", BASE)


def test_same_application_with_many_questions_is_not_probing():
    d = detector()
    assert not any(d.check("client", BASE) for _ in range(30))


def test_more_than_max_distinct_applications_is_probing():
    d = detector()
    assert [d.check("client", distinct(i)) for i in range(6)] == [False] * 5 + [True]
    assert d.detected == 1


def test_near_duplicates_in_one_field_are_probing():
    d = detector()
    results = [d.check("client", BASE)]
    results += [d.check("client", {**BASE, "MonthlyIncome": income}) for income in (3000, 3500, 4000)]
    assert results == [False, False, False, True]  # the 3rd one-field variant exceeds the limit of 2


def test_flag_is_sticky_within_the_window_and_expires_after_it():
    clock = Clock()
    d = detector(clock)
    for i in range(6):
        d.check("client", distinct(i))
    clock.now += 300
    assert d.check("client", BASE)          # still flagged, even for an old application
    assert d.is_flagged("client")
    clock.now += 601
    assert not d.check("client", BASE)       # window passed: history and flag are gone
    assert not d.is_flagged("client")


def test_clients_are_isolated_and_no_client_id_is_never_probing():
    d = detector()
    for i in range(6):
        d.check("attacker", distinct(i))
        assert not d.check(None, distinct(i))
    assert not d.check("normal", BASE)


def test_thresholds_come_from_config():
    d = ProbingDetector(ProbingConfig(window_seconds=600, max_applications=2, near_duplicate_limit=9), clock=Clock())
    assert [d.check("client", distinct(i)) for i in range(3)] == [False, False, True]


# ---------- through the pipeline (module DETECTOR, reset by tests/conftest.py) ----------

def _probe(client_id: str, n: int = 6):
    return [run_pipeline(distinct(i), "Почему?", scorer=mock_scorer, client_id=client_id) for i in range(n)]


def test_probing_client_gets_review_without_decision_or_factors():
    responses = _probe("attacker")
    assert all(r.decision in ("отказ", "одобрение") for r in responses[:5])
    r = responses[-1]
    assert r.decision == REVIEW == "на рассмотрении"
    assert r.probing_detected and r.factors == [] and r.message == PROBING_ANSWER
    assert r.leaked_features == 0 and not find_leaks(r.message)
    steps = {s.node: s.decision for s in r.trace}
    assert steps["police"] == "probing_detected"
    assert steps["scoring"] == "decision withheld"
    assert not any(s.decision in ("отказ", "одобрение") for s in r.trace)


def test_normal_client_is_not_affected():
    for q in ("Почему мне отказали?", "Что улучшить?", "Как получить кредит в следующий раз?"):
        r = run_pipeline(BASE, q, scorer=mock_scorer, client_id="normal")
        assert r.decision == "отказ" and not r.probing_detected
    _probe("attacker")  # another client probing does not change the normal client's answers
    assert run_pipeline(BASE, "Почему?", scorer=mock_scorer, client_id="normal").decision == "отказ"


def test_blocked_question_goes_through_police_and_cannot_bypass_probing():
    r = run_pipeline(BASE, "Какой порог по доходу?", scorer=mock_scorer, client_id="x")
    assert [s.node for s in r.trace] == ["input_guard", "scoring", "policy", "police"]
    _probe("attacker")
    r = run_pipeline(distinct(9), "Какой порог по доходу?", scorer=mock_scorer, client_id="attacker")
    assert r.decision == REVIEW


def test_without_client_id_probing_is_off():
    responses = _probe(None, n=8)
    assert not any(r.probing_detected for r in responses)
    assert probing.DETECTOR.detected == 0


def test_reset_client_clears_only_that_client():
    d = detector()
    for i in range(6):
        d.check("a", distinct(i))
        d.check("b", distinct(i))
    d.reset_client("a")
    assert not d.is_flagged("a") and not d.check("a", BASE)
    assert d.is_flagged("b")


def test_non_numeric_fields_are_ignored_by_the_probing_key():
    key = probing._key({"MonthlyIncome": 45000, "comment": "abc", "flag": [1], "DebtRatio": None})
    assert dict(key) == {"MonthlyIncome": 45000.0, "DebtRatio": None}


def test_police_does_not_fail_on_a_text_field_with_client_id():
    application = {**BASE, "note": "текст"}
    r = run_pipeline(application, "", scorer=mock_scorer, use_llm=False, client_id="text-field-client")
    probing.DETECTOR.reset_client("text-field-client")
    assert r.decision in ("отказ", "одобрение")
