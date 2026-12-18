"""Tests for the local demo's normal browser and API contracts."""
from types import SimpleNamespace
import sys
from threading import Event
from time import perf_counter

import pytest

from server import ASSETS
from src.agents import explainer
from src.agents.contracts import SafeExplanationInput


@pytest.mark.parametrize("filename", ["index.html", "styles.css", "app.js", "sber-demo-mark.png"])
def test_frontend_allowlist_covers_public_assets(filename):
    assert ASSETS["/frontend/" + filename][0] == filename


def test_only_frontend_files_are_allowlisted():
    assert {filename for filename, _ in ASSETS.values()} == {
        "index.html", "styles.css", "app.js", "sber-demo-mark.png"
    }


def test_gigachat_uses_official_hosts_and_verified_tls(monkeypatch):
    captured = {}

    class FakeGigaChat:
        def __init__(self, **options):
            captured.update(options)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def chat(self, prompt):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Проверьте платежи."))],
                usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7),
            )

    monkeypatch.setitem(sys.modules, "gigachat", SimpleNamespace(GigaChat=FakeGigaChat))
    monkeypatch.setenv("GIGACHAT_CREDENTIALS", "synthetic-test")
    monkeypatch.setenv("GIGACHAT_CA_BUNDLE_FILE", "/synthetic/trusted-ca.pem")
    monkeypatch.setenv("GIGACHAT_VERIFY_SSL", "false")
    synthetic = SafeExplanationInput(decision="отказ", top_factors=[])
    answer = explainer.llm_explain(synthetic, "Что можно сделать?")
    assert answer.text == "Проверьте платежи."
    assert captured["verify_ssl_certs"] is True
    assert captured["base_url"] == "https://api.giga.chat/v1"
    assert captured["auth_url"] == "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    assert captured["ca_bundle_file"] == "/synthetic/trusted-ca.pem"


def test_provider_system_and_user_data_have_distinct_message_roles(monkeypatch):
    captured = []
    monkeypatch.setattr(explainer, "gigachat_message", captured.append)
    explainer.gigachat_json_selection("trusted-system", '{"question":{"intent":"definition"}}')
    [chat] = captured
    assert [(message.role, message.content) for message in chat.messages] == [
        ("system", "trusted-system"), ("user", '{"question":{"intent":"definition"}}')
    ]
    assert chat.function_call == "none"
    assert chat.functions is None and chat.storage is None


@pytest.mark.parametrize("invalid", ["nan", "inf", "-inf", "0", "never"])
def test_invalid_timeout_uses_the_bounded_default(monkeypatch, invalid):
    monkeypatch.setenv("GIGACHAT_TIMEOUT", invalid)
    assert explainer.llm_timeout() == explainer.DEFAULT_TIMEOUT_SECONDS


def test_whole_provider_call_has_a_deadline_and_no_queue(monkeypatch):
    release = Event()
    started = Event()
    done = Event()
    calls = []

    def delayed_reply(safe, question):
        calls.append(question)
        started.set()
        try:
            release.wait(timeout=2)
            return explainer.LLMResult(text="Поздний ответ", usage=SimpleNamespace())
        finally:
            done.set()

    monkeypatch.setattr(explainer, "llm_explain", delayed_reply)
    monkeypatch.setenv("GIGACHAT_TIMEOUT", "0.12")
    safe = SafeExplanationInput(decision="отказ", top_factors=[])
    try:
        before = perf_counter()
        with pytest.raises(TimeoutError):
            explainer.bounded_llm_explain(safe, "Что можно сделать?")
        assert started.is_set() and perf_counter() - before < 0.75
        with pytest.raises(explainer.ProviderBusy):
            explainer.bounded_llm_explain(safe, "Что можно сделать?")
        assert len(calls) == 1
    finally:
        release.set()
        done.wait(timeout=1)
    # The worker may still be releasing the semaphore just after setting done.
    assert explainer._GIGACHAT_CALL.acquire(timeout=1)
    explainer._GIGACHAT_CALL.release()
