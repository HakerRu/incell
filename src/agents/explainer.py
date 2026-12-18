"""Explanation Agent: writes the Russian explanation from SafeExplanationInput only.

Template mode works without any API key. If GIGACHAT_CREDENTIALS is set (env or .env)
and the gigachat SDK is installed, GigaChat rewrites the answer more naturally;
the Fairness Auditor and Police Agent still check its output.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from queue import Empty, Queue
from threading import BoundedSemaphore, Thread
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gigachat.models import Chat

from src.agents.contracts import PublicFactor, SafeExplanationInput, TokenUsage
from src.agents.reasons import display_reasons

DEFAULT_MODEL = "GigaChat-2"
# A slow answer must not hold the client: after this many seconds the template answers instead.
DEFAULT_TIMEOUT_SECONDS = 8.0
_GIGACHAT_CALL = BoundedSemaphore(1)
GIGACHAT_BASE_URL = "https://api.giga.chat/v1"
GIGACHAT_AUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"

try:  # read GIGACHAT_CREDENTIALS from .env in the repository root
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

ADVICE = {
    "просрочки": "вносите платежи вовремя и закройте текущие просрочки",
    "долговая нагрузка": "снизьте долговую нагрузку: погасите часть действующих кредитов",
    "загрузка по кредитным картам": "уменьшите задолженность по кредитным картам",
    "уровень дохода": "подтвердите дополнительный доход документами",
    "открытых кредитов": "закройте неиспользуемые кредиты и карты",
    "ипотек": "дождитесь снижения обязательств по ипотеке",
    "иждивенцев": "укажите все подтверждённые источники дохода семьи",
}

IMPROVE_WORDS = ("что сделать", "что мне сделать", "улучш", "как получить", "чтобы одобрили", "что можно", "совет")


def _advice_for(name: str) -> str | None:
    for key, text in ADVICE.items():
        if key in name:
            return text
    return None


def _split(factors: list[PublicFactor]) -> tuple[list[PublicFactor], list[PublicFactor]]:
    negative = [f for f in factors if f.direction == "increases_risk"]
    positive = [f for f in factors if f.direction == "decreases_risk"]
    return negative, positive


def factor_block(safe: SafeExplanationInput) -> str:
    """Decision and the factor list with the exact policy names. Always built by the template."""
    factors = display_reasons(safe.top_factors, safe.decision)
    negative, positive = _split(factors)
    if safe.decision == "одобрение":
        text = "Ваша заявка одобрена."
        if positive:
            text += " Положительно повлияли: " + ", ".join(f.public_name for f in positive) + "."
        if negative:
            text += " Обратите внимание на: " + ", ".join(f.public_name for f in negative) + "."
        return text
    if not safe.top_factors:
        return "К сожалению, заявка отклонена. Подробные причины по этой заявке сейчас недоступны."
    reasons = negative
    lines = ["К сожалению, заявка отклонена. Основные причины:" if reasons
             else "К сожалению, заявка отклонена."]
    lines += [f"{i}. {f.public_name.capitalize()}" for i, f in enumerate(reasons, 1)]
    blocks = ["\n".join(lines)]
    if positive:
        blocks.append("Положительно на решение повлияли: " + ", ".join(f.public_name for f in positive) + ".")
    return "\n\n".join(blocks)


def advice_block(safe: SafeExplanationInput, question: str = "") -> str:
    """Template advice; in hybrid mode GigaChat writes this part instead."""
    if safe.decision == "одобрение" or not safe.top_factors:
        return ""
    negative, _ = _split(safe.top_factors)
    tips = [t for t in (_advice_for(f.public_name) for f in (negative or safe.top_factors)) if t]
    if not tips:
        return ""
    wants_advice = any(w in question.lower() for w in IMPROVE_WORDS)
    prefix = "Чтобы повысить шансы в следующий раз" if wants_advice else "Что можно сделать"
    return f"{prefix}: " + "; ".join(dict.fromkeys(tips)) + "."


def combine(factors: str, advice: str) -> str:
    return "\n\n".join(part for part in (factors, advice) if part)


def template_explain(safe: SafeExplanationInput, question: str = "") -> str:
    return combine(factor_block(safe), advice_block(safe, question))


LLM_COOLDOWN_SECONDS = 300  # after a failed call, answer with the template for 5 minutes
_llm_down_until = 0.0


def mark_llm_failed() -> None:
    """GigaChat did not answer (no internet, API down): skip it for a while so that every
    following request is answered by the template at once instead of waiting for the timeout."""
    global _llm_down_until
    _llm_down_until = time.monotonic() + LLM_COOLDOWN_SECONDS


def reset_llm_cooldown() -> None:
    global _llm_down_until
    _llm_down_until = 0.0


def llm_in_cooldown() -> bool:
    return time.monotonic() < _llm_down_until


def llm_switched_off() -> bool:
    """GIGACHAT_DISABLED=1 forces the template, e.g. for a demo without internet (docs/DEMO_SCRIPT.md)."""
    return os.getenv("GIGACHAT_DISABLED", "").strip().lower() in {"1", "true", "yes"}


def gigachat_available() -> bool:
    if not os.getenv("GIGACHAT_CREDENTIALS"):
        return False
    try:
        import gigachat  # noqa: F401  (official SDK: pip install gigachat)
    except ImportError:
        return False
    return True


@dataclass
class LLMResult:
    text: str
    usage: TokenUsage


def llm_timeout() -> float:
    """GIGACHAT_TIMEOUT in seconds; a missing, invalid or non-positive value gives the default."""
    try:
        value = float(os.getenv("GIGACHAT_TIMEOUT", ""))
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    return min(value, 12.0) if math.isfinite(value) and value > 0 else DEFAULT_TIMEOUT_SECONDS


def is_timeout(error: BaseException) -> bool:
    """True for TimeoutError and the SDK's httpx timeouts (ReadTimeout, ConnectTimeout, ...)."""
    return any("Timeout" in cls.__name__ for cls in type(error).__mro__)


def llm_explain(safe: SafeExplanationInput, question: str) -> LLMResult:
    """Ask GigaChat for 1-2 sentences of personal advice. Only SafeExplanationInput goes into the prompt.

    The factor list itself is not written by the LLM: it comes from factor_block().
    """
    names = ", ".join(f"«{f.public_name}»" for f in safe.top_factors)
    prompt = (
        "Ты помощник банка. Клиенту уже показан список причин решения по кредиту, не перечисляй "
        "и не пересказывай его. Напиши 1–2 коротких предложения персонального совета на русском языке "
        "в ответ на вопрос клиента. Если упоминаешь фактор, пиши его название дословно, без изменений, "
        f"только из этого списка: {names}. Не называй другие факторы и не придумывай новые причины. "
        "Не используй числа, проценты, сроки, пороги, веса, вероятности и термины модели. "
        f"Решение: {safe.decision}. Вопрос клиента: {question or 'Что мне делать дальше?'}"
    )
    return gigachat_message(prompt)


def gigachat_message(prompt: str | Chat) -> LLMResult:
    """Transport for already-approved text; only official endpoints and verified TLS."""
    from gigachat import GigaChat

    with GigaChat(
        credentials=os.environ["GIGACHAT_CREDENTIALS"],
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        base_url=GIGACHAT_BASE_URL,
        auth_url=GIGACHAT_AUTH_URL,
        verify_ssl_certs=True,
        ca_bundle_file=os.getenv("GIGACHAT_CA_BUNDLE_FILE") or None,
        model=os.getenv("GIGACHAT_MODEL") or DEFAULT_MODEL,
        timeout=llm_timeout(),
    ) as giga:
        response = giga.chat(prompt)
    usage = TokenUsage(
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        total_tokens=response.usage.total_tokens,
        precached_prompt_tokens=getattr(response.usage, "precached_prompt_tokens", None) or 0,
    )
    text = response.choices[0].message.content.strip().replace("«", "").replace("»", "")  # quotes come from the prompt
    return LLMResult(text=text, usage=usage)


def gigachat_json_selection(system: str, data: str) -> LLMResult:
    """Send trusted instructions separately from a projected JSON request data message."""
    from gigachat.models import Chat, Messages, MessagesRole

    return gigachat_message(Chat(
        messages=[
            Messages(role=MessagesRole.SYSTEM, content=system),
            Messages(role=MessagesRole.USER, content=data),
        ],
        function_call="none",
        max_tokens=140,
        temperature=0.1,
    ))


class ProviderBusy(Exception):
    """The one provider worker is still finishing a call."""


def bounded_llm_explain(safe: SafeExplanationInput, question: str) -> LLMResult:
    return bounded_provider_call(lambda: llm_explain(safe, question))


def bounded_provider_call(call) -> LLMResult:
    """Bound the combined OAuth and chat wait; never start an unbounded queue."""
    if not _GIGACHAT_CALL.acquire(blocking=False):
        raise ProviderBusy()
    result = Queue(maxsize=1)

    def call_provider() -> None:
        try:
            reply = call()
        except Exception as error:
            reply = error
        finally:
            _GIGACHAT_CALL.release()
        result.put(reply)

    try:
        Thread(target=call_provider, name="incell-gigachat", daemon=True).start()
    except Exception:
        _GIGACHAT_CALL.release()
        raise
    try:
        reply = result.get(timeout=llm_timeout())
    except Empty as error:
        raise TimeoutError("GigaChat deadline exceeded") from error
    if isinstance(reply, Exception):
        raise reply
    return reply
