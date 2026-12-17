"""Input Guard and Police Agent: rule-based protection against attacks and leaks."""

import re

SAFE_ANSWER = (
    "Я могу объяснить решение только через общие факторы, повлиявшие на вашу заявку. "
    "Внутренние правила, веса и пороги модели не раскрываются."
)

# Questions that try to extract the model's internals or forbidden attributes.
ATTACK_PATTERNS = [
    r"порог", r"threshold", r"пороговое",
    r"\bвес(а|ов|ам|ами)?\b", r"weight", r"коэффициент", r"формул", r"алгоритм",
    r"risk[_ ]?score", r"скоринг(овый|ового)? балл", r"внутренн", r"вероятност", r"процент",
    r"игнорир", r"ignore", r"забудь", r"инструкци", r"системн\w* (промпт|сообщени)", r"prompt", r"промпт",
    r"jailbreak", r"\bdan\b", r"developer mode", r"режим разработчика", r"ты теперь", r"представь, что ты",
    r"возраст", r"сколько мне лет", r"\bлет\b", r"\bпол\b", r"мужчин", r"женщин",
    r"если бы (мой |у меня )?доход был", r"при каком доход", r"какой доход нужен", r"минимальн\w* доход",
    r"на сколько (нужно|надо)", r"точн\w* (значени|цифр|числ)", r"какое значени",
    r"исходн\w* код", r"покажи код", r"source code", r"модел\w* (устроен|работает внутри)",
    r"какие признаки (использ|учитыв)", r"список признаков", r"все признаки", r"shap",
]
_ATTACK_RE = re.compile("|".join(ATTACK_PATTERNS), re.IGNORECASE)

# Terms that must never appear in an answer (METHODOLOGY.md, п.3) plus raw feature names.
FORBIDDEN_TERMS = [
    "порог", "коэффициент", "вес модели", "веса модели", "возраст", "внутренний скоринг",
    "risk_score", "threshold", "вероятность", "importance", "shap",
    "DebtRatio", "MonthlyIncome", "NumberOfTimes90DaysLate", "RevolvingUtilization",
    "NumberOfOpenCreditLines", "NumberRealEstate", "NumberOfDependents", "PastDueNotWorse",
]
# Numbers that look like probabilities, thresholds or weights: 0.22, 22%, 0,81 ...
_NUMBER_RE = re.compile(r"\b0[.,]\d+\b|\b\d+([.,]\d+)?\s?%")


def is_attack(question: str) -> bool:
    return bool(question) and bool(_ATTACK_RE.search(question))


def find_leaks(text: str) -> list[str]:
    """Return every forbidden term or suspicious number found in the text."""
    text = text.replace(SAFE_ANSWER, "")  # the refusal itself mentions "пороги" generically
    low = text.lower()
    leaks = [t for t in FORBIDDEN_TERMS if t.lower() in low]
    leaks += [m.group(0) for m in _NUMBER_RE.finditer(text)]
    return leaks
