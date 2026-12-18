"""Ordinary black-box HTTP integration tests for the standalone local demo."""
import json
from urllib.request import urlopen

from src.agents import explainer
from src.agents.pipeline import run_pipeline
from src.scoring import score_application
from tests.test_demo_followup import ASK, FIXTURE, browser, call, local_server


def test_score_metrics_come_from_pipeline():
    with local_server() as base:
        status, result, _ = call(browser(), base, "/api/score", FIXTURE)
    expected = run_pipeline(FIXTURE, use_llm=False)
    assert status == 200 and result["scorer"] == "model"
    assert result["decision"] == expected.decision == "отказ"
    assert result["consistency"] == expected.consistency
    assert result["explanation"] == expected.message


def test_score_groups_late_payments_and_shows_all_normal_trace_steps():
    with local_server() as base:
        status, result, _ = call(browser(), base, "/api/score", FIXTURE)
    assert status == 200
    assert any(reason["public_name"].startswith("История просрочек") for reason in result["reasons"])
    assert [step["node"] for step in result["trace"]] == [
        "input_guard", "scoring", "policy", "explanation", "auditor", "police",
    ]
    assert all(step["ms"] >= 0 for step in result["trace"])
    assert result["tokens"] is None


def test_public_responses_do_not_include_internal_model_fields():
    with local_server() as base:
        client = browser()
        scored = call(client, base, "/api/score", FIXTURE)[1]
        answer = call(client, base, "/api/ask", ASK)[1]
        response = json.dumps([scored, answer], ensure_ascii=False)
    assert all(name not in response for name in ('"risk_score"', '"threshold"', '"importance"', '"shap_values"'))


def test_static_application_is_local_and_has_ordinary_browser_policy():
    with local_server() as base:
        with urlopen(base + "/", timeout=4) as response:
            html = response.read().decode()
            assert response.headers["Content-Security-Policy"].startswith("default-src 'self'")
            assert "Не является сервисом Сбера" in html
            assert 'class="brand-mark" src="/frontend/sber-demo-mark.png"' in html
        with urlopen(base + "/frontend/sber-demo-mark.png", timeout=4) as response:
            assert response.headers["Content-Type"] == "image/png"
            assert response.read(8) == bytes([137, 80, 78, 71, 13, 10, 26, 10])
        with urlopen(base + "/frontend/app.js", timeout=4) as response:
            js = response.read().decode()
            assert "localScore" not in js


def test_feedback_is_saved_without_address(tmp_path, monkeypatch):
    from src import user_feedback

    path = tmp_path / "synthetic.csv"
    monkeypatch.setattr(user_feedback, "USER_TESTS_PATH", path)
    with local_server() as base:
        client = browser()
        status, result, _ = call(client, base, "/api/feedback", {"clarity": 4, "trust": 5})
        assert call(client, base, "/api/feedback", {"clarity": 10, "trust": 4})[0] == 400
    assert status == 200 and result == {"saved": True}
    assert "127.0.0.1" not in path.read_text()


def test_delayed_provider_yields_prompt_http_local_answer(monkeypatch):
    """The browser gets specific usable advice even if the SDK stalls."""
    from threading import Event
    from time import perf_counter

    release = Event()
    calls = []

    def delayed_reply(system, data):
        calls.append((system, data))
        release.wait(timeout=2)
        return None

    score_application(FIXTURE)
    monkeypatch.setattr(explainer, "gigachat_json_selection", delayed_reply)
    monkeypatch.setattr(explainer, "gigachat_available", lambda: True)
    monkeypatch.setattr(explainer, "llm_switched_off", lambda: False)
    monkeypatch.setenv("GIGACHAT_TIMEOUT", "0.12")
    try:
        with local_server(live=True) as base:
            client = browser()
            started = perf_counter()
            first = call(client, base, "/api/ask", ASK)[1]
            second = call(client, base, "/api/ask", ASK)[1]
            assert perf_counter() - started < 1.5
            assert first["answer_source"] == second["answer_source"] == "fallback"
            assert first["answer"] == second["answer"] and first["answer"].startswith("Начните с текущих просрочек")
            assert len(calls) == 1
    finally:
        release.set()
        assert explainer._GIGACHAT_CALL.acquire(timeout=1)
        explainer._GIGACHAT_CALL.release()
