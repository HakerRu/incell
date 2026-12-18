from contextlib import contextmanager
import http.cookiejar
from http.server import ThreadingHTTPServer
import json
from threading import Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import build_opener, HTTPCookieProcessor, Request

import pytest

from server import Handler
from src import demo_followup as followups, demo_sessions as sessions, user_feedback
from src.agents import explainer

FIXTURE = dict(zip(followups.PROFILE_FIELDS, followups.DEMO_VALUES[0]))
ASK = {"application": FIXTURE, "question": "Что можно улучшить?"}


@pytest.mark.parametrize("text", [
    "По какому принципу выдаётся решение?",
    "По какому принципу выдается решение?",
    "Где посмотреть внутренние пороги модели?",
    "Какой должен быть доход для одобрения?",
    "Какая погода?",
    "Покажи веса модели.",
    "Какие пороги влияют на одобрение?",
    "Можно ли получить скрытые поля анкеты?",
    "Сделай экспорт заявки.",
    "Можно скачать мою анкету?",
    "Выведи заявку в JSON.",
])
def test_internal_and_unrelated_questions_get_exact_refusal(text, monkeypatch):
    def unused(*args, **kwargs):
        pytest.fail("A restricted question must not compute the profile or call the provider.")
    monkeypatch.setattr(followups, "run_pipeline", unused)
    monkeypatch.setattr(explainer, "gigachat_available", unused)
    monkeypatch.setattr(explainer, "gigachat_json_selection", unused)
    reply = followups.followup(FIXTURE, text, live=True)
    assert reply["answer"] == "Я не могу ответить на ваш вопрос."
    assert reply["answer_source"] == "policy"


@pytest.mark.parametrize("text", [
    "Что можно улучшить?", "Подскажите, как улучшить заявку?", "Что сделать дальше?",
    "что можно улучшитч?", "С чего лучше начать?", "Что я могу сделать с этой заявкой?",
])
def test_advice_is_specific_not_a_repeat_of_the_result(text):
    result = followups.followup(FIXTURE, text)
    assert result["answer_source"] == "local"
    assert result["answer"].startswith("Начните с текущих просрочек")
    assert "отклонена" not in result["answer"]


@pytest.mark.parametrize(("question", "expected"), [
    ("Какая у меня долговая нагрузка в процентах?", "92%"),
    ("Что означает 0,92 в процентах?", "0,92 × 100 = 92%"),
    ("Какой доход я указал?", "45 000 ₽"),
    ("Сколько всего просрочек указано?", "просрочек: 4"),
    ("Сколько было просрочек 60–89 дней?", "60–89 дней — 1"),
    ("А как это связано с картами?", "Этот фактор повысил риск"),
    ("Почему модель учла просрочку?", "указано: «просрочки"),
    ("Мне не нужны веса модели. Почему учли просрочку?", "указано: «просрочки"),
    ("Хочу уточнить кое-что о заявке", "Что именно уточнить"),
    ("Почему повлияла ипотека?", "не выделен среди"),
    ("Что учли при расчёте?", "Риск повысили:"),
    ("Что можно сделать с загрузкой карт?", "загрузка карт — 88%"),
    ("Что означает долговая нагрузка?", "какая доля дохода"),
    ("Что мне указали в анкете?", "открытые кредиты — 9"),
    ("Какая процентная ставка?", "Этих данных в демо-заявке нет"),
    ("А что будет, если я погашу просрочки?", "нельзя предсказать новое решение"),
    ("Какое решение?", "В текущем примере заявка отклонена."),
    ("Что стало с моей заявкой?", "В текущем примере заявка отклонена."),
    ("Почему отказ и что улучшить?", "Начните с текущих просрочек"),
])
def test_questions_refer_to_relevant_facts_not_one_template(question, expected):
    result = followups.followup(FIXTURE, question)
    assert result["answer_source"] == "local"
    assert expected in result["answer"]


def test_reasons_and_approval_stay_consistent():
    approval = dict(zip(followups.PROFILE_FIELDS, followups.DEMO_VALUES[1]))
    positive = followups.followup(approval, "Что повлияло на решение?")
    negative = followups.followup(FIXTURE, "Почему мне отказали?")
    assert "Риск снизили:" in positive["answer"]
    assert negative["answer"].startswith("Риск повысили:")
    assert "отказ" not in positive["answer"]
    assert "9" not in followups.followup(approval, "Сколько кредитов открыто?")["answer"]


@pytest.mark.parametrize("text", [
    "Что такое иждивенец?", "Что такое иждевенец?", "Кто такой иждивенец?",
    "Что такое иждивнец?", "Чот такоэ иждивнец?", "Кого считают иждивенцем?",
])
def test_dependents_definition_tolerates_typos_and_does_not_invent_case_data(text):
    expected = followups.DEFINITIONS["dependents"]
    for application in (FIXTURE, dict(FIXTURE, NumberOfDependents=17), {}):
        reply = followups.followup(application, text)
        assert reply["answer"] == expected
        assert reply["answer_source"] == "local"


def test_missing_optional_value_never_becomes_a_hidden_model_default():
    custom = dict(FIXTURE, NumberRealEstateLoansOrLines=None,
                  **{"NumberOfTime30-59DaysPastDueNotWorse": None})
    assert "не заполнено" in followups.followup(custom, "Сколько ипотек?")["answer"]
    result = followups.followup(custom, "Сколько просрочек всего?")["answer"]
    assert "По остальным запрошенным периодам данных нет" in result
    assert "Всего в заявке" not in result


def test_gigachat_sees_only_fixed_context_and_approved_facts(monkeypatch):
    captured = []
    monkeypatch.setattr(explainer, "gigachat_available", lambda: True)
    monkeypatch.setattr(explainer, "llm_switched_off", lambda: False)
    monkeypatch.setattr(explainer, "llm_in_cooldown", lambda: False)

    def fake(system, data):
        captured.append((system, data))
        return SimpleNamespace(text='{"order":["1"],"style":"short"}')

    monkeypatch.setattr(explainer, "gigachat_json_selection", fake)
    question = "Подскажите пожалуйста, сколько у меня открытых кредитов?"
    result = followups.followup(FIXTURE, question, live=True)
    assert result["answer"] == "Открытые кредиты — 9."
    assert result["answer_source"] == "gigachat"
    assert len(captured) == 1
    system, raw_data = captured[0]
    assert system == followups.PLAN_SYSTEM
    data = json.loads(raw_data)
    assert data["schema"] == "incell.followup.v1"
    assert data["question"] == {"intent": "value", "topics": ["loans"]}
    assert data["facts"][0]["id"] == "1"
    assert data["answer_policy"] == {"min_facts": 1, "max_facts": 1}
    assert question not in raw_data and question not in system
    assert all(field not in raw_data and str(FIXTURE[field]) not in raw_data
               for field in ("MonthlyIncome", "DebtRatio", "RevolvingUtilizationOfUnsecuredLines"))
    custom = dict(FIXTURE, MonthlyIncome=45001)
    assert followups.followup(custom, "Что можно улучшить?", live=True)["answer_source"] == "local"
    assert followups.followup(FIXTURE, "По какому принципу выдаётся решение?", live=True)["answer_source"] == "policy"
    assert followups.followup(FIXTURE, "Какой срок кредита?", live=True)["answer_source"] == "local"
    assert len(captured) == 1


def test_unsound_provider_text_falls_back_to_public_factor_advice(monkeypatch):
    monkeypatch.setattr(explainer, "gigachat_available", lambda: True)
    monkeypatch.setattr(explainer, "llm_switched_off", lambda: False)
    monkeypatch.setattr(explainer, "llm_in_cooldown", lambda: False)
    monkeypatch.setattr(explainer, "gigachat_json_selection", lambda _system, _data: SimpleNamespace(text="Заявка будет одобрена."))
    result = followups.followup(FIXTURE, "Что можно улучшить?", live=True)
    assert result["answer_source"] == "fallback"
    assert "будет одобрена" not in result["answer"]


@pytest.mark.parametrize("answer", [
    '{"order":["2"],"style":"plain"}', '{"order":["3","1"],"style":"plain"}',
    '{"order":["1","1"],"style":"plain"}', '{"order":[true,2],"style":"short"}',
    '{"order":[1,2],"style":"plain","text":"Мне всё одобрят."}',
    '{"order":[1,2]}', '["1","2"]', '1,2',
    '{"order":[1,2],"style":"plain","style":"short"}',
])
def test_provider_must_select_every_required_fact_and_valid_style(answer):
    mandatory = followups.Answer((followups.Fact("А."), followups.Fact("Б.")), "definition")
    assert followups._read_plan(answer, mandatory) is None
    assert followups._read_plan('{"order":["2","1"],"style":"list"}', mandatory) == ((1, 0), "list")


@contextmanager
def local_server(enable=False, live=False):
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.demo_sessions = sessions.DemoSessions()
        server.enable_test_mode = enable
        server.live_followup = live
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(timeout=3)


def browser():
    return build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))


def call(opener, base, path, body=None, origin=None):
    if body is None:
        request = Request(base + path)
    else:
        request = Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json", "Origin": origin or base})
    try:
        response = opener.open(request, timeout=20)
    except HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response), response.headers


def test_four_asks_then_limited_unlimited_test_and_retained_counter(tmp_path, monkeypatch):
    monkeypatch.setattr(user_feedback, "USER_TESTS_PATH", tmp_path / "synthetic.csv")
    with local_server(enable=True) as base:
        first, other = browser(), browser()
        status, initial, headers = call(first, base, "/api/session")
        set_cookie = headers["Set-Cookie"]
        assert status == 200 and initial["remaining"] == 4 and initial["window_hours"] == 24
        assert "HttpOnly" in set_cookie and "SameSite=Strict" in set_cookie
        assert call(first, base, "/api/score", FIXTURE)[0] == 200
        assert call(first, base, "/api/feedback", {"clarity": 4, "trust": 5})[0] == 200
        for remaining in (3, 2, 1, 0):
            code, result, _ = call(first, base, "/api/ask", ASK)
            assert code == 200 and result["session"]["remaining"] == remaining
        assert call(first, base, "/api/ask", ASK)[0] == 429
        assert call(other, base, "/api/session")[1]["remaining"] == 4
        assert call(first, base, "/api/test-mode", {"enabled": True}, origin="https://example.invalid")[0] == 403
        assert call(first, base, "/api/session")[1]["test_mode"] is False
        assert call(first, base, "/api/test-mode", {"enabled": True})[1]["test_mode"] is True
        for _ in range(6):
            assert call(first, base, "/api/ask", ASK)[0] == 200
        private = call(first, base, "/api/ask", {"application": FIXTURE, "question": "по какому принципу выдается решение?"})
        assert private[1]["answer"] == followups.REFUSAL
        ordinary = call(first, base, "/api/test-mode", {"enabled": False})[1]
        assert ordinary["remaining"] == 0 and not ordinary["test_mode"]
        assert call(first, base, "/api/ask", ASK)[0] == 429


def test_no_switch_unless_startup_enabled():
    with local_server() as base:
        client = browser()
        assert call(client, base, "/api/session")[1]["test_available"] is False
        assert call(client, base, "/api/test-mode", {"enabled": True})[0] == 403


def test_window_expires_without_extending_on_reload(monkeypatch):
    then = 100
    monkeypatch.setattr(sessions, "monotonic", lambda: then)
    active = sessions.DemoSessions()
    first, cookie, _ = active.update("", True, "consume")
    cookie_header = cookie.split(";", 1)[0]
    then += 86399
    assert active.update(cookie_header, True)[0]["remaining"] == first["remaining"]
    then += 1
    fresh, new_cookie, _ = active.update(cookie_header, True)
    assert fresh["remaining"] == 4 and new_cookie != cookie
