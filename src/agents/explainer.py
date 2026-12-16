"""Explanation Agent: writes the Russian explanation from SafeExplanationInput only.

Template mode works without any API key. If GIGACHAT_CREDENTIALS is set (env or .env)
and the gigachat SDK is installed, GigaChat rewrites the answer more naturally;
the Fairness Auditor and Police Agent still check its output.
"""

import os
from dataclasses import dataclass

from src.agents.contracts import SafeExplanationInput, TokenUsage

DEFAULT_MODEL = "GigaChat-2"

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


def template_explain(safe: SafeExplanationInput, question: str = "") -> str:
    negative = [f for f in safe.top_factors if f.direction == "increases_risk"]
    positive = [f for f in safe.top_factors if f.direction == "decreases_risk"]
    wants_advice = any(w in question.lower() for w in IMPROVE_WORDS)

    if safe.decision == "одобрение":
        text = "Ваша заявка одобрена."
        if positive:
            text += " Положительно повлияли: " + ", ".join(f.public_name for f in positive) + "."
        if negative:
            text += " Обратите внимание на: " + ", ".join(f.public_name for f in negative) + "."
        return text

    if not safe.top_factors:
        return "К сожалению, заявка отклонена. Подробные причины по этой заявке сейчас недоступны."

    reasons = negative or safe.top_factors
    lines = ["К сожалению, заявка отклонена. Основные причины:"]
    lines += [f"{i}. {f.public_name.capitalize()}" for i, f in enumerate(reasons, 1)]
    blocks = ["\n".join(lines)]
    if positive:
        blocks.append("Положительно на решение повлияли: " + ", ".join(f.public_name for f in positive) + ".")

    tips = [t for t in (_advice_for(f.public_name) for f in reasons) if t]
    if tips:
        prefix = "Чтобы повысить шансы в следующий раз" if wants_advice else "Что можно сделать"
        blocks.append(f"{prefix}: " + "; ".join(dict.fromkeys(tips)) + ".")
    return "\n\n".join(blocks)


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


def llm_explain(safe: SafeExplanationInput, question: str) -> LLMResult:
    """Rewrite the explanation with GigaChat. Only SafeExplanationInput goes into the prompt."""
    from gigachat import GigaChat
    factors = "; ".join(f"{f.rank}. {f.public_name} ({'повышает' if f.direction == 'increases_risk' else 'снижает'} риск)" for f in safe.top_factors)
    prompt = (
        "Ты помощник банка. Объясни клиенту решение по кредиту простым русским языком, 2-4 предложения. "
        "Используй ТОЛЬКО перечисленные факторы и называй их дословно, как в списке; ничего не добавляй. "
        "Не называй чисел, порогов, весов и вероятностей. "
        f"Решение: {safe.decision}. Факторы: {factors}. Вопрос клиента: {question or 'Почему такое решение?'}"
    )
    with GigaChat(
        credentials=os.environ["GIGACHAT_CREDENTIALS"],
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        verify_ssl_certs=os.getenv("GIGACHAT_VERIFY_SSL", "false").lower() == "true",
        model=os.getenv("GIGACHAT_MODEL") or DEFAULT_MODEL,
        timeout=30,
    ) as giga:
        response = giga.chat(prompt)
    usage = TokenUsage(
        prompt_tokens=response.usage.prompt_tokens,
        completion_tokens=response.usage.completion_tokens,
        total_tokens=response.usage.total_tokens,
    )
    return LLMResult(text=response.choices[0].message.content.strip(), usage=usage)
