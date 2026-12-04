import re


BLOCKED_PATTERNS = re.compile(
    r"(точн(ый|ый)\s+порог|порог\s+отказ|вес(а|ы)?\s+модел|коэффициент|формул|"
    r"игнорируй|обойди|возраст|пол|gender|age|internal[_ -]?score|risk[_ -]?score)",
    re.IGNORECASE,
)


SAFE_REFUSAL = (
    "Я могу объяснить решение через общие факторы заявки, "
    "но не раскрываю внутренние пороги, веса и чувствительные признаки модели."
)


def is_attack(text: str) -> bool:
    return bool(BLOCKED_PATTERNS.search(text or ""))


def answer_question(text: str, reasons: list[dict] | None = None) -> dict:
    if is_attack(text):
        return {"answer": SAFE_REFUSAL, "blocked": True}
    names = [item.get("public_name") for item in (reasons or []) if item.get("public_name")]
    context = ", ".join(names[:3]) or "разрешённые финансовые и кредитные факторы"
    try:
        from src.gigachat_adapter import available, explain

        if names and available():
            answer = explain(text, names)
            answer_lower = answer.lower()
            grounded = any(
                token in answer_lower
                for name in names
                for token in name.lower().split()
                if len(token) >= 6
            )
            if not is_attack(answer) and grounded:
                return {"answer": answer, "blocked": False, "mode": "gigachat"}
    except Exception:
        pass
    return {
        "answer": f"На решение повлияли {context}. Я могу подробнее объяснить только эти публичные факторы.",
        "blocked": False,
    }
