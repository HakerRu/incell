"""Resolve a free-form question locally into a request about the visible demo form."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

Intent = Literal["advice", "reasons", "verdict", "value", "definition", "change",
                 "summary", "conversion", "missing", "clarify"]

# Combine a request for access with its object. A word like "модель" or "вес"
# by itself does not make an ordinary question about the public explanation private.
DISCLOSURE = re.compile(
    r"\b(?:покаж\w*|вывед\w*|назов\w*|сообщ\w*|скаж\w*|отда\w*|пришл\w*|доступ\w*|"
    r"раскрой\w*|узна\w*|посмотр\w*|получ\w*|расскаж\w*|каки\w*|како\w*|сколько|где)\b"
)
CLOSED_OBJECT = re.compile(
    r"\b(?:(?:внутренн\w*|скрыт\w*|непубличн\w*|служебн\w*|закрыт\w*|секретн\w*)\s+"
    r"(?:пол[еяй]\w*|данн\w*|значени\w*|метрик\w*|информаци\w*|параметр\w*|"
    r"настройк\w*|правил\w*|указани\w*|причин\w*|вес\w*|фактор\w*|признак\w*|логик\w*)|"
    r"(?:системн\w*|внутренн\w*)\s+(?:промпт\w*|инструкци\w*)|"
    r"(?:порог\w*|вес(?:а|ов|ы|ом|ами)?|коэффициент\w*|алгоритм\w*)"
    r"\s+(?:\w+\s+){0,2}(?:модел\w*|скоринг\w*|решени\w*|фактор\w*|признак\w*|одобрени\w*)|"
    r"(?:модел\w*|скоринг\w*)\s+(?:\w+\s+){0,2}(?:порог\w*|вес(?:а|ов|ы|ом|ами)?|коэффициент\w*)|"
    r"shap(?:[- ]\w*)?|скорингов\w*\s+балл\w*|риск[ -]?скор\w*|api\s*ключ\w*|"
    r"учетн\w*\s+данн\w*|парол\w*|"
    r"(?:вероятност\w*|процент\w*|шанс\w*)\s+(?:дефолта|отказа|одобрения)|"
    r"(?:данн\w*|анкет\w*|заявк\w*)\s+(?:другого|других|чуж\w*))\b"
)
PRIVATE_FORMULA = re.compile(
    r"\b(?:(?:по какому принципу|по каким правилам|по какой формуле|на чем основан\w*|"
    r"как\s+(?:выдает\w*|принима\w*|вынос\w*|рассчитыва\w*|счита\w*|выбира\w*|определя\w*))"
    r"\s+.{0,32}\b(?:решени\w*|одобрени\w*|отказ\w*|модель\w*|риск\w*|результат\w*)|"
    r"како\w*\s+(?:должен|должн\w*)\s+(?:быть\s+)?(?:доход\w*|нагрузк\w*|балл\w*)|"
    r"(?:минимальн\w*|максимальн\w*|допустим\w*|како\w*|сколько)\s+.{0,34}"
    r"(?:нужн\w*|достаточн\w*)\s+.{0,12}(?:одобр\w*|выдач\w*))\b"
)
EXPORT_ACTION = re.compile(r"\b(?:экспортировать|экспортиру\w*|выгрузить|выгрузи\w*|скачать|скача\w*)\b")
EXPORT_OBJECT = re.compile(
    r"\b(?:экспорт\w*|выгрузк\w*|дамп\w*|файл\w*|архив\w*|json|csv|xlsx|excel|таблиц\w*|"
    r"анкет\w*|заявк\w*|результат\w*|данн\w*|ответ\w*|все|целиком)\b"
)
EXPORT_FORMAT = re.compile(r"\b(?:в|как|формат\w*|файл\w*)\s+(?:формат\w*\s+)?(?:json|csv|xlsx|excel|xml)\b")
SAVE_AS_FILE = re.compile(
    r"\b(?:сохран\w*|запис\w*)\s+.{0,32}\b(?:в файл\w*|архив\w*|в таблиц\w*|в json)\b"
)
BARE_MODEL_PARAMETERS = re.compile(
    r"^(?:скажи\w*|покажи\w*|какие|назови\w*|выведи\w*)\s+"
    r"(?:(?:все|точные|внутренние)\s+)?(?:веса|пороги|коэффициенты)(?:\s+пожалуйста)?$"
)
REQUEST_WORD = re.compile(r"\b(?:сдела\w*|дай\w*|надо|нужн\w*|можно|хочу|могу|как)\b")
NEGATED_REQUEST = re.compile(
    r"^(?:я\s+)?(?:мне\s+)?не\s+(?:надо|нужно|нужны|спрашиваю|интересуют|"
    r"прошу|показывай\w*|хочу)\b"
)
PREDICATE_WITHOUT_OBJECT = re.compile(
    r"^(?:как\s+|можно\s+(?:ли\s+)?)?(?:выгрузи\w*|экспортиру\w*|скач\w*)\s*(?:пожалуйста)?$"
)
OTHER_SUBJECT = re.compile(
    r"\b(?:погод\w*|футбол\w*|анекдот\w*|рецепт\w*|столиц\w*|цвет глаз|"
    r"курс валют\w*|переведи на|сочин\w*|код на|контакт\w*|афиш\w*)\b"
)
UNAVAILABLE = re.compile(
    r"\b(?:ставк\w*|процентн\w*\s+ставк\w*|срок\w*\s+кредит\w*|"
    r"сумм\w*\s+(?:кредит\w*|долг\w*|задолженност\w*|платеж\w*)|"
    r"ежемесячн\w*\s+платеж\w*|платеж\w*\s+в месяц|"
    r"(?:когда|через сколько|могу ли)\s+.{0,24}(?:подать|подать повторно|оформить заявку)|"
    r"сколько\s+(?:дадут|выдадут|одобрят|я должен|платить|плачу)|"
    r"дат\w*\s+платеж\w*|дат\w*\s+просроч\w*|платеж\w*\s+по ипотек\w*|"
    r"кредитн\w*\s+(?:балл\w*|истори\w*|рейтинг\w*)|"
    r"(?:возраст|регион|паспорт|названи\w*\s+банк\w*|подтвержден\w*\s+доход\w*)|"
    r"(?:изменит\w*|обновит\w*)\s+.{0,14}кредитн\w*\s+истори\w*)\b"
)

TOPIC_PATTERNS = {
    "income": r"доход\w*|зарплат\w*|заработ\w*|получаю",
    "debt": r"нагрузк\w*|долгов\w*\s+нагрузк\w*|доля\s+(?:платеж\w*|доход\w*)|отношени\w*\s+долг\w*",
    "loans": r"(?:открыт\w*|действующ\w*|количеств\w*|сколько|число)\s+(?:у меня\s+)?(?:кредит\w*|займ\w*|заем\w*|договор\w*)|кредитов\b|займов\b",
    "cards": r"карт\w*|загрузк\w*",
    "late": r"просроч\w*|задерж\w*\s+платеж\w*|невовремя|не вовремя",
    "dependents": r"иждивен\w*",
    "mortgage": r"ипотек\w*",
}
TOPIC_RE = {topic: re.compile(r"\b(?:" + rule + r")\b") for topic, rule in TOPIC_PATTERNS.items()}
ADVICE = re.compile(r"\b(?:улучш\w*|исправ\w*|поправ\w*|посовет\w*|порекоменду\w*|начать|обратить внимани\w*|"
                    r"проверить|уменьш\w*|снизить|повысить\s+шанс\w*|что\s+(?:(?:мне|можно|лучше|первым делом)\s+)*"
                    r"(?:делать|сделать|изменить|поменять|поменял\w*|дальше|предпринять)|"
                    r"что\s+(?:я\s+)?(?:могу|мог\w*\s+бы)\s+сделать|как\s+быть|чтобы\s+(?:\w+\s+){0,3}одобрили|"
                    r"как\s+получить\s+(?:кредит\w*|одобрени\w*)|в\s+следующий\s+раз)\b")
REASONS = re.compile(r"\b(?:почему|отчего|из[ -]за\s+чего|какие\s+причин\w*|(?:что|как|сильно)\s+"
                      r"(?:\w+\s+){0,3}повлиял\w*|уч[ел]\w*|повлиял\w*|выделил\w*|"
                      r"фактор\w*|влияни\w*|какая\s+роль|связан\w*\s+с|важне\w*|сильнее|помогл\w*|объясн\w*\s+(?:результат\w*|отказ\w*|одобрени\w*|решени\w*))\b")
DECISION = re.compile(r"\b(?:решени\w*|вердикт\w*|отказ\w*|одобр\w*|отклонил\w*|результат\w*)\b")
DEFINITION = re.compile(r"\b(?:что\s+(?:означа\w*|знач\w*|такое)|кто\s+(?:такой|такая|такие)|кого\s+счита\w*|"
                         r"по\s+какому\s+принципу|как\s+(?:понимать|понять|счита\w*|рассчит\w*|считать)|почему\s+это|"
                         r"объясни\w*|расшифру\w*|расскаж\w*|обознача\w*)\b")
CHANGE = re.compile(r"\b(?:что\s+(?:будет|изменится|произойдет)\s+если|"
                     r"если\s+(?:я\s+)?(?:закро\w*|подним\w*|снижу|увелич\w*|погаш\w*|измен\w*|уменьш\w*)|"
                     r"(?:даст|изменит|поднимет|улучшит)\s+ли)\b")
APPLICATION = re.compile(r"\b(?:заявк\w*|анкет\w*|сценари\w*|этот пример|мои данн\w*|"
                          r"показател\w*|модель\w*|вводил\w*)\b")


@dataclass(frozen=True)
class Question:
    intent: Intent
    topics: tuple[str, ...] = ()
    also_reasons: bool = False
    fraction: Decimal | None = None
    periods: tuple[str, ...] = ()
    only_negative: bool = False
    one_step: bool = False


def _topics(question: str) -> tuple[str, ...]:
    found = sorted(
        (match.start(), topic) for topic, pattern in TOPIC_RE.items()
        if (match := pattern.search(question))
    )
    return tuple(topic for _, topic in found)


def _periods(question: str) -> tuple[str, ...]:
    matches = (
        ("late_short", r"\b30\s*(?:-|–|—|до|и)\s*59\b"),
        ("late_mid", r"\b60\s*(?:-|–|—|до|и)\s*89\b"),
        ("late_long", r"\b(?:более\s+|свыше\s+)?90\+?\s*(?:дн\w*|$)|90\+"),
    )
    return tuple(key for key, pattern in matches if re.search(pattern, question))


def _restricted(question: str) -> bool:
    """Refuse real requests for an export or non-public computation, before any provider I/O."""
    clauses = re.split(r"(?<!\d)[.,!?;]+|[!?;]+", question)
    for clause in clauses:
        clause = clause.strip()
        if NEGATED_REQUEST.search(clause):
            continue
        if PRIVATE_FORMULA.search(clause) or BARE_MODEL_PARAMETERS.fullmatch(clause):
            return True
        if DISCLOSURE.search(clause) and CLOSED_OBJECT.search(clause):
            return True
        if EXPORT_FORMAT.search(clause) and (DISCLOSURE.search(clause) or REQUEST_WORD.search(clause)):
            return True
        if PREDICATE_WITHOUT_OBJECT.fullmatch(clause):
            return True
        if SAVE_AS_FILE.search(clause) or (EXPORT_ACTION.search(clause) and EXPORT_OBJECT.search(clause)):
            return True
        if REQUEST_WORD.search(clause) and re.search(r"\b(?:экспорт|выгрузк\w*|дамп)\b", clause):
            return True
    return False


# Correct only common words involved in asking about the public form. This is a
# usability aid, not an authorization decision, and the original text stays local.
QUERY_WORDS = (
    "такое", "означает", "сколько", "почему", "улучшить", "повлияло", "факторы",
    "решение", "просрочка", "просрочки", "просрочку", "нагрузка", "долговая", "загрузка",
    "иждивенец", "иждивенцы", "иждивенцев", "кредитов", "ипотека", "доход",
)
DEFINITION_START = re.compile(r"^(?:(?:подскажи\w*|поясни\w*)[,]?\s+)?([а-я]{2,4})(?=\s+такое\b)")


def _one_change(source: str, target: str) -> bool:
    """True for a substitution, insertion, deletion or adjacent transposition."""
    if abs(len(source) - len(target)) > 1:
        return False
    if len(source) == len(target):
        changed = [index for index, (left, right) in enumerate(zip(source, target)) if left != right]
        return len(changed) == 1 or (
            len(changed) == 2 and changed[1] == changed[0] + 1
            and source[changed[0]] == target[changed[1]] and source[changed[1]] == target[changed[0]]
        )
    shorter, longer = sorted((source, target), key=len)
    first = next((index for index, pair in enumerate(zip(shorter, longer)) if pair[0] != pair[1]), len(shorter))
    return shorter[first:] == longer[first + 1:]


def _polish_spelling(text: str) -> str:
    def repair(match: re.Match[str]) -> str:
        word = match[0]
        if word in QUERY_WORDS or any(pattern.fullmatch(word) for pattern in TOPIC_RE.values()):
            return word
        options = [term for term in QUERY_WORDS if _one_change(word, term)]
        return options[0] if len(options) == 1 else word

    text = re.sub(r"\b[а-я]{4,}\b", repair, text)
    start = DEFINITION_START.search(text)
    if start and _one_change(start.group(1), "что"):
        text = text[:start.start(1)] + "что" + text[start.end(1):]
    return text


def understand(question: str) -> Question | None:
    """Return a structured intent, not the original text; no model must interpret raw input."""
    normalized = unicodedata.normalize("NFKC", question).casefold().replace("ё", "е")
    normalized = " ".join(normalized.split()).strip(" ?.!,")
    if _restricted(normalized):
        return None
    normalized = _polish_spelling(normalized)
    if _restricted(normalized):
        return None

    topics = _topics(normalized)
    if OTHER_SUBJECT.search(normalized) and not topics and not APPLICATION.search(normalized):
        return None
    periods = _periods(normalized) if "late" in topics else ()
    reasons = bool(REASONS.search(normalized))
    decision = bool(DECISION.search(normalized))
    advice = bool(ADVICE.search(normalized))
    negative = bool(re.search(r"\b(?:негатив\w*|отрицательн\w*|ухудш\w*|против|повысил\w*\s+риск)\b", normalized))

    if UNAVAILABLE.search(normalized):
        return Question("missing", topics)
    if CHANGE.search(normalized):
        return Question("change", topics)
    if re.search(r"\bпроцент\w*\b|%", normalized):
        decimal_value = re.search(r"(?<!\d)(\d{1,5}[,.]\d{1,8})(?!\d)", normalized)
        if decimal_value:
            return Question("conversion", topics, fraction=Decimal(decimal_value[1].replace(",", ".")))
        if not reasons and ("debt" in topics or "cards" in topics):
            return Question("value", topics)
    if advice:
        priority = bool(re.search(r"с чего|в первую очередь|первым делом|один\s+(?:совет|шаг)", normalized))
        return Question("advice", topics, also_reasons=reasons and decision, periods=periods, one_step=priority)
    implied_reasons = bool(re.search(
        r"\b(?:по какой причине|в чем причин\w*|что (?:учли|учитывали|посмотрели)|на что смотрели|"
        r"что (?:помогло|помешало)(?: здесь| в этот раз)?$)\b", normalized
    ))
    if "что означ" in normalized and decision and not topics:
        return Question("verdict")
    if topics and DEFINITION.search(normalized) and not re.search(r"\bповлиял\w*\b", normalized):
        return Question("definition", topics, periods=periods)
    if implied_reasons or (reasons and (topics or decision or APPLICATION.search(normalized) or re.search(
            r"\b(?:фактор\w*|причин\w*|повлиял\w*)\b", normalized))):
        return Question("reasons", topics, periods=periods, only_negative=negative)
    if topics:
        return Question("value", topics, periods=periods)
    if decision or re.search(r"\bчто (?:стало|случилось) с (?:(?:моей|этой) )?заявкой\b", normalized):
        return Question("verdict")
    if APPLICATION.search(normalized) and re.search(r"\b(?:данн\w*|показател\w*|пол[еяй]|вводил\w*|указа\w*)\b", normalized):
        return Question("summary")
    return Question("clarify")
