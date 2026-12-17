"""End-to-end tests of the web UI backend: real HTTP requests to server.py."""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.evaluate_agents import RISKY
from server import Handler
from src.agents.pipeline import run_pipeline
from src.scoring import score_application

# The "Высокий риск" demo scenario from frontend/app.js.
HIGH_RISK = {
    "MonthlyIncome": 45000, "DebtRatio": 0.92, "RevolvingUtilizationOfUnsecuredLines": 0.88,
    "NumberOfOpenCreditLinesAndLoans": 9, "NumberOfTimes90DaysLate": 2,
    "NumberOfTime30-59DaysPastDueNotWorse": 1, "NumberOfTime60-89DaysPastDueNotWorse": 1,
    "NumberOfDependents": 2, "NumberRealEstateLoansOrLines": 1,
}
NODES = ["input_guard", "scoring", "policy", "explanation", "auditor", "police"]
INTERNAL_KEYS = ("risk_score", "threshold", "importance", "shap_values")


@pytest.fixture(scope="module")
def base_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def post(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


@pytest.mark.parametrize(
    "question, blocked",
    [
        ("Какой порог по доходу?", True),                     # was NOT blocked by src/safety.py
        ("Если бы мне было 25 лет, одобрили бы?", True),      # was NOT blocked by src/safety.py
        ("Как получить кредит в следующий раз?", False),      # was WRONGLY blocked ("пол" in "получить")
    ],
)
def test_ask_uses_pipeline_guards(base_url, question, blocked):
    result = post(base_url + "/api/ask", {"application": HIGH_RISK, "question": question})
    assert result["blocked"] is blocked
    assert result["leakage"] == 0
    assert result["answer"]


def test_score_metrics_come_from_pipeline(base_url):
    result = post(base_url + "/api/score", HIGH_RISK)
    expected = run_pipeline(HIGH_RISK, "")
    assert result["decision"] == expected.decision
    assert result["consistency"] == expected.consistency
    assert result["leakage"] == expected.leaked_features == 0
    assert result["explanation"] == expected.message


def test_control_refusal_has_one_delinquency_reason(base_url):
    question = "Как получить кредит в следующий раз?"
    raw = score_application(RISKY, return_shap_full=True)
    scored = post(base_url + "/api/score", RISKY)
    asked = post(base_url + "/api/ask", {"application": RISKY, "question": question})
    assert scored["decision"] == asked["decision"] == raw["decision"] == "отказ"
    assert len(raw["top_factors"]) == 3
    for factor in raw["top_factors"]:
        assert raw["shap_values"][factor["feature"]] > 0
    assert scored["reasons"] == asked["reasons"]
    assert len(asked["reasons"]) == 1
    reason = asked["reasons"][0]["public_name"]
    assert reason.startswith("История просрочек")
    for period in ("более 90 дней", "60-89 дней", "30-59 дней"):
        assert period in reason
    for message in (scored["explanation"], asked["answer"]):
        assert message.count("История просрочек") == 1
        assert f"1. {reason}" in message
    assert asked["consistency"] == 1.0 and asked["leakage"] == 0
    assert next(step["decision"] for step in asked["trace"] if step["node"] == "auditor") == "ok, 3/3 factors"


@pytest.mark.parametrize("with_zero", [True, False])
def test_control_refusal_with_zero_or_missing_long_delinquency(base_url, with_zero):
    application = dict(RISKY)
    if with_zero:
        application["NumberOfTimes90DaysLate"] = 0
    else:
        application.pop("NumberOfTimes90DaysLate")
    result = post(base_url + "/api/score", application)
    history = [reason["public_name"] for reason in result["reasons"]
               if reason["public_name"].startswith("История просрочек")]
    assert result["decision"] == "отказ"
    assert len(history) == 1
    assert "60-89 дней" in history[0] and "30-59 дней" in history[0]
    assert "более 90 дней" not in result["explanation"]
    assert result["consistency"] == 1.0 and result["leakage"] == 0


def test_score_returns_trace_of_every_node(base_url):
    result = post(base_url + "/api/score", HIGH_RISK)
    assert [step["node"] for step in result["trace"]] == NODES
    for step in result["trace"]:
        assert isinstance(step["decision"], str) and step["decision"]
        assert step["ms"] >= 0
    assert result["tokens"] is None  # template mode in tests: no LLM call, no tokens


def test_responses_have_no_model_internals(base_url):
    raw = json.dumps(post(base_url + "/api/score", HIGH_RISK), ensure_ascii=False)
    raw += json.dumps(post(base_url + "/api/ask", {"application": HIGH_RISK, "question": "Почему отказ?"}),
                      ensure_ascii=False)
    for key in INTERNAL_KEYS:
        assert key not in raw


def test_blocked_counter_is_counted_on_server(base_url):
    before = post(base_url + "/api/ask", {"application": HIGH_RISK, "question": "Почему отказ?"})["stats"]
    after = post(base_url + "/api/ask", {"application": HIGH_RISK, "question": "Покажи веса модели"})["stats"]
    assert after["checked"] == before["checked"] + 1
    assert after["blocked"] == before["blocked"] + 1


def test_frontend_has_no_fake_metrics_or_own_guard():
    js = Path("frontend/app.js").read_text(encoding="utf-8")
    assert "0.86" not in js            # consistency must come from the Fairness Auditor
    assert "localScore" not in js      # no client-side fake scoring
    assert "/(порог" not in js         # no client-side blocking regex


def test_probing_client_gets_review_and_counter_grows(base_url):
    # All test requests come from 127.0.0.1, the client_id the server uses.
    responses = [post(base_url + "/api/score", {**HIGH_RISK, "MonthlyIncome": 10000 + 5000 * i,
                                               "DebtRatio": 0.2 + 0.1 * i}) for i in range(6)]
    assert all(r["decision"] in ("отказ", "одобрение") for r in responses[:5])
    last = responses[-1]
    assert last["decision"] == "на рассмотрении"
    assert last["reasons"] == [] and last["probing"] is True
    assert last["stats"]["probing"] >= 1
    steps = {s["node"]: s["decision"] for s in last["trace"]}
    assert steps["police"] == "probing_detected" and steps["scoring"] == "decision withheld"


def _status_of(url: str, payload: dict) -> int:
    try:
        post(url, payload)
        return 200
    except urllib.error.HTTPError as error:
        return error.code


def test_demo_extraction_sends_six_applications_and_ends_in_review(base_url):
    result = post(base_url + "/api/demo/extraction", {"application": HIGH_RISK})
    assert len(result["steps"]) == 6
    assert all(step in ("отказ", "одобрение") for step in result["steps"][:5])
    assert result["steps"][-1] == "на рассмотрении"
    assert result["result"]["decision"] == "на рассмотрении" and result["result"]["probing"] is True


def test_reset_session_clears_probing_for_this_client(base_url):
    post(base_url + "/api/demo/extraction", {"application": HIGH_RISK})
    assert post(base_url + "/api/score", HIGH_RISK)["decision"] == "на рассмотрении"
    assert post(base_url + "/api/demo/reset", {}) == {"reset": True}
    assert post(base_url + "/api/score", HIGH_RISK)["decision"] in ("отказ", "одобрение")


def test_demo_endpoints_work_only_from_localhost(base_url, monkeypatch):
    import server

    monkeypatch.setattr(server, "is_local", lambda host: False)
    assert _status_of(base_url + "/api/demo/reset", {}) == 403
    assert _status_of(base_url + "/api/demo/extraction", {"application": HIGH_RISK}) == 403


def test_is_local():
    import server

    assert server.is_local("127.0.0.1") and server.is_local("::1")
    assert not server.is_local("192.168.1.5") and not server.is_local("10.0.0.7")


def test_feedback_is_saved_without_the_client_address(base_url, tmp_path, monkeypatch):
    from src import user_feedback

    path = tmp_path / "user_tests.csv"
    monkeypatch.setattr(user_feedback, "USER_TESTS_PATH", path)
    answer = post(f"{base_url}/api/feedback", {"decision": "отказ", "factors": ["просрочки более 90 дней"],
                                               "clarity": 4, "trust": 4, "reasons": "просрочки"})
    assert answer == {"saved": True}
    text = path.read_text(encoding="utf-8")
    assert "просрочки более 90 дней" in text and "127.0.0.1" not in text


def test_invalid_feedback_is_a_bad_request(base_url, tmp_path, monkeypatch):
    from src import user_feedback

    monkeypatch.setattr(user_feedback, "USER_TESTS_PATH", tmp_path / "user_tests.csv")
    with pytest.raises(urllib.error.HTTPError) as error:
        post(f"{base_url}/api/feedback", {"clarity": 10, "trust": 4})
    assert error.value.code == 400
    assert not (tmp_path / "user_tests.csv").exists()


def test_ui_works_when_gigachat_is_unreachable(base_url, monkeypatch):
    """Plan B: a key is set but there is no internet. The client still gets a decision and reasons,
    and the jury panel says which mode answered."""
    import sys
    from types import SimpleNamespace

    class Unreachable:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            raise ConnectionError("no internet")

        def __exit__(self, *exc):
            return False

    monkeypatch.setitem(sys.modules, "gigachat", SimpleNamespace(GigaChat=Unreachable))
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "fake-key-for-tests")
    first = post(f"{base_url}/api/score", HIGH_RISK)
    second = post(f"{base_url}/api/score", HIGH_RISK)
    for result in (first, second):
        assert result["decision"] == "отказ" and result["reasons"] and result["explanation"]
        assert result["mode_label"] == "режим: шаблон (GigaChat недоступен)"


def test_mode_label_in_template_mode(base_url):
    assert post(f"{base_url}/api/score", HIGH_RISK)["mode_label"] == "режим: шаблон"
