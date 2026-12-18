"""Ground demo follow-ups in the submitted form and its displayed result.

grounded_answer() is the answer_fn of run_pipeline: it runs inside the agent graph after the
Input Guard, sees the decision and public factors from the Policy step, and its text is checked
by the Police Agent. Answers are built locally; no LLM sees the application.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Optional

from src.agents.contracts import PublicFactor, SafeExplanationInput
from src.agents.policy import FACTOR_NAMES
from src.config import MAX_VALUES
from src.demo_questions import Question, understand
PROFILE_FIELDS = (
    "MonthlyIncome", "DebtRatio", "NumberOfOpenCreditLinesAndLoans",
    "RevolvingUtilizationOfUnsecuredLines", "NumberOfTimes90DaysLate",
    "NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents", "NumberRealEstateLoansOrLines",
)
DEMO_VALUES = (
    (45000, 0.92, 9, 0.88, 2, 1, 1, 2, 1),
    (150000, 0.22, 3, 0.18, 0, 0, 0, 1, 1),
    (80000, 0.58, 6, 0.52, 0, 1, 0, 2, 1),
)
SOURCE_LABELS = {
    "policy": "Ограничение по раскрытию информации · проверено агентами",
    "local": "Ответ по данным заявки · проверен агентами",
    "review": "Заявка на рассмотрении · решение не показано",
}


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    short: str
    units: str = ""


FIELDS = {
    "income": Field(PROFILE_FIELDS[0], "Доход в месяц", "доход", "₽"),
    "debt": Field(PROFILE_FIELDS[1], "Долговая нагрузка", "долговая нагрузка", "%"),
    "loans": Field(PROFILE_FIELDS[2], "Открытые кредиты", "открытые кредиты"),
    "cards": Field(PROFILE_FIELDS[3], "Загрузка кредитных карт", "загрузка карт", "%"),
    "late_long": Field(PROFILE_FIELDS[4], "Просрочки более 90 дней", "просрочки более 90 дней"),
    "late_short": Field(PROFILE_FIELDS[5], "Просрочки 30–59 дней", "просрочки 30–59 дней"),
    "late_mid": Field(PROFILE_FIELDS[6], "Просрочки 60–89 дней", "просрочки 60–89 дней"),
    "dependents": Field(PROFILE_FIELDS[7], "Иждивенцы", "число иждивенцев"),
    "mortgage": Field(PROFILE_FIELDS[8], "Ипотеки", "число ипотек"),
}
PERIODS = ("late_short", "late_mid", "late_long")
TOPIC_BY_FACTOR = {
    name: ("late" if key in PERIODS else key, key)
    for key, field in FIELDS.items() for name in FACTOR_NAMES[field.name].values()
}
DEFINITIONS = {
    "income": "Доход в месяц — сумма, указанная в анкете. Это не сумма кредита и не расчёт взноса.",
    "debt": "Долговая нагрузка показывает, какая доля дохода приходится на обязательства. В форме она дана долей; умножьте её на 100, чтобы получить проценты.",
    "loans": "Открытые кредиты — это количество действующих кредитов и кредитных линий, указанное в анкете. Это не сумма долга.",
    "cards": "Загрузка карт показывает, какая доля доступного лимита использована. В форме это доля; её также можно записать в процентах.",
    "late": "Просрочки посчитаны отдельно по длительности: 30–59 дней, 60–89 дней и более 90 дней. Это количество случаев, а не даты платежей.",
    "dependents": "Иждивенец — человек, который полностью или в основном находится на материальном обеспечении другого человека.",
    "mortgage": "Поле «Ипотеки» показывает количество таких обязательств; их суммы и платежи в форме не указаны.",
}
ACTIONS = {
    "late": "Начните с текущих просрочек: проверьте, остались ли непогашенные платежи.",
    "debt": "Сверьте ежемесячные обязательства. Если бюджет позволяет, уменьшите остаток по действующим долгам.",
    "cards": "Посмотрите остаток по картам и по возможности уменьшите задолженность.",
    "income": "Сверьте указанный доход с документами, чтобы в анкете не пропал регулярный подтверждённый доход.",
    "loans": "Проверьте список действующих кредитов: погашенные договоры не должны числиться открытыми.",
    "mortgage": "Проверьте, все ли указанные ипотечные договоры ещё действуют.",
    "dependents": "Проверьте, актуально ли указанное в анкете количество иждивенцев.",
}


@dataclass(frozen=True)
class Fact:
    full: str
    concise: str = ""


@dataclass(frozen=True)
class Answer:
    facts: tuple[Fact, ...]
    intent: str
    selectable: bool = False

    def render(self) -> str:
        count = min(len(self.facts), 2) if self.selectable else len(self.facts)
        return " ".join(fact.full for fact in self.facts[:count])


def _project(application: dict) -> dict[str, Decimal | None]:
    fields = {}
    for key, field in FIELDS.items():
        value = application.get(field.name)
        fields[key] = (Decimal(str(value))
                       if type(value) in (int, float) and 0 <= value <= MAX_VALUES[field.name] else None)
    return fields


def _number(value: Decimal) -> str:
    integer, _, part = format(value, "f").partition(".")
    integer = f"{int(integer):,}".replace(",", " ")
    return integer + ("," + part.rstrip("0") if part.rstrip("0") else "")


def _human_value(value: Decimal, field: Field) -> str:
    if field.units == "%":
        return _number(value * 100) + "%"
    return " ".join(filter(None, (_number(value), field.units)))


def _values(topics: tuple[str, ...], values: dict[str, Decimal | None], periods: tuple[str, ...]) -> tuple[Fact, ...]:
    facts = []
    for key in topics:
        if key == "late":
            wanted = periods or PERIODS
            counts = [(FIELDS[period].short.replace("просрочки ", ""), values[period]) for period in wanted]
            known = [period + " — " + _number(count) for period, count in counts if count is not None]
            missing = len(known) < len(counts)
            text = "; ".join(known)
            if not missing and not periods:
                total = sum(count for _, count in counts)
                facts.append(Fact(f"Всего в заявке указано просрочек: {_number(total)}. По длительности: {text}.",
                                  f"Просрочек — {_number(total)} ({text})."))
            elif known:
                facts.append(Fact(f"В заявке указаны просрочки: {text}." +
                                  (" По остальным запрошенным периодам данных нет." if missing else "")))
            else:
                facts.append(Fact("В этой заявке не указано число просрочек за запрошенный период."))
            continue
        field, value = FIELDS[key], values[key]
        if value is None:
            facts.append(Fact(f"Поле «{field.label}» в этой заявке не заполнено."))
        elif field.units == "%":
            # A share is not repeated as a number: the Police Agent treats 0.xx and xx% in a reply as a leak.
            facts.append(Fact(f"Поле «{field.label}» заполнено: значение указано в форме долей. "
                              "Чтобы получить проценты, умножьте её на 100."))
        else:
            amount = _human_value(value, field)
            facts.append(Fact(f"В этой заявке {field.short} — {amount}.", f"{field.label} — {amount}."))
    return tuple(facts)


def _reasons(factors: list[PublicFactor], topics: tuple[str, ...], periods: tuple[str, ...],
             only_negative: bool) -> tuple[Fact, ...]:
    visible = [(TOPIC_BY_FACTOR[f.public_name], f) for f in factors if f.public_name in TOPIC_BY_FACTOR]
    if topics:
        facts = []
        for topic in topics:
            matching = [f for (key, field), f in visible if key == topic and
                        (topic != "late" or not periods or field in periods)]
            if only_negative:
                matching = [f for f in matching if f.direction == "increases_risk"]
            if matching:
                for factor in matching:
                    direction = "повысил" if factor.direction == "increases_risk" else "снизил"
                    facts.append(Fact(f"В открытых причинах указано: «{factor.public_name}». Этот фактор {direction} риск.",
                                      f"«{factor.public_name.capitalize()}» — фактор, который {direction} риск."))
            else:
                label = "Просрочки" if topic == "late" else FIELDS[topic].label
                facts.append(Fact(f"Фактор «{label}» не выделен среди {'неблагоприятных ' if only_negative else ''}открытых причин. По этому нельзя судить о его полном влиянии."))
        return tuple(facts)
    facts = []
    for direction, label in (("increases_risk", "повысили"), ("decreases_risk", "снизили")):
        if only_negative and direction != "increases_risk":
            continue
        names = [factor.public_name for _, factor in visible if factor.direction == direction]
        if names:
            facts.append(Fact(f"Риск {label}: {', '.join(names)}.",
                              f"Риск {label}: {', '.join(names)}."))
    return tuple(facts) or (Fact("В открытом объяснении таких факторов нет."),)


def _answer(request: Question, application: dict, decision: str, factors: list[PublicFactor]) -> Answer:
    intent, topics = request.intent, request.topics
    if intent == "missing":
        return Answer((Fact("Этих данных в демо-заявке нет. Здесь можно уточнить поля анкеты, показанные причины и текущий результат."),), intent)
    if intent == "clarify":
        return Answer((Fact("Что именно уточнить: данные в анкете, причины результата или что можно сделать дальше?"),), intent)
    if intent == "definition":
        return Answer(tuple(Fact(DEFINITIONS[key]) for key in topics), intent)

    values = _project(application)
    if intent == "summary":
        return Answer(_values(("income", "debt", "loans"), values, ()), intent)
    if intent == "value":
        return Answer(_values(topics, values, request.periods), intent)
    if intent == "conversion":
        matching = tuple(key for key in (topics or ("debt", "cards"))
                         if key in {"debt", "cards"} and values[key] == request.fraction)
        if not matching:
            return Answer((Fact("Такой доли в этой заявке нет. Уточните, какое поле нужно перевести в проценты."),), intent)
        return Answer(_values(matching, values, ()), intent)
    if intent == "change":
        return Answer((Fact("По текущей заявке нельзя предсказать новое решение. Измените данные в демо и сделайте новый расчёт; это не гарантия одобрения."),)
                      + _values(topics, values, request.periods), intent)

    # Decision and public factors come from the Policy step of the same pipeline run.
    if intent == "verdict":
        copy = {"отказ": "В текущем примере заявка отклонена.",
                "одобрение": "В текущем примере заявка одобрена. Это не предложение кредита.",
                "на рассмотрении": "Для текущего примера решение не показано."}
        return Answer((Fact(copy[decision]),), intent)
    if intent == "reasons":
        return Answer(_reasons(factors, topics, request.periods, request.only_negative), intent)

    adverse = tuple(dict.fromkeys(TOPIC_BY_FACTOR[f.public_name][0] for f in factors
                                 if f.direction == "increases_risk" and f.public_name in TOPIC_BY_FACTOR))
    advice = tuple(Fact(ACTIONS[key]) for key in (topics or adverse))
    advice = advice or (Fact("Сверьте поля анкеты с актуальными данными. Это не гарантирует другой результат."),)
    if request.also_reasons:
        return Answer(_reasons(factors, topics, request.periods, False) + advice[:2], "reasons_and_advice")
    if topics:
        return Answer(advice + _values(topics, values, request.periods), intent)
    return Answer(advice[:1], intent) if request.one_step else Answer(advice, intent, selectable=True)


def grounded_answer(application: dict, safe: SafeExplanationInput, question: str) -> Optional[str]:
    """answer_fn for run_pipeline: a local answer from the form and the public factors, or None to refuse."""
    request = understand(question)
    if request is None:  # closed parameters, export or an unrelated topic
        return None
    return _answer(request, application, safe.decision, list(safe.top_factors)).render()
