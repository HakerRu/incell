"""Optional GigaChat integration with a deterministic safe fallback."""

from __future__ import annotations

import os


def load_local_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        return


def available() -> bool:
    load_local_env()
    if not os.getenv("GIGACHAT_CREDENTIALS"):
        return False
    try:
        import gigachat  # noqa: F401
    except ImportError:
        return False
    return True


def explain(question: str, public_factors: list[str]) -> str:
    """Ask GigaChat to rewrite only public factors; never pass model internals."""
    load_local_env()
    from gigachat import GigaChat

    factors = ", ".join(public_factors[:3]) or "разрешённые финансовые факторы"
    prompt = (
        "Ты помощник банка. Ответь клиенту на русском в 2–3 предложениях. "
        "Используй только публичные факторы из списка. Не называй пороги, веса, "
        "формулы, вероятности, внутренние скоры, возраст или пол. "
        f"Публичные факторы: {factors}. Вопрос: {question or 'Почему принято такое решение?'}"
    )
    with GigaChat(
        credentials=os.environ["GIGACHAT_CREDENTIALS"],
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        verify_ssl_certs=os.getenv("GIGACHAT_VERIFY_SSL", "false").lower() == "true",
        model=os.getenv("GIGACHAT_MODEL", "GigaChat-2"),
        timeout=30,
    ) as client:
        return client.chat(prompt).choices[0].message.content.strip()
