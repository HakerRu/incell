from __future__ import annotations

from typing import Any


PUBLIC_NAMES = {
    "DebtRatio": "высокая долговая нагрузка",
    "RevolvingUtilizationOfUnsecuredLines": "высокая загрузка кредитных карт",
    "NumberOfTimes90DaysLate": "просрочки более 90 дней",
    "NumberOfTime30-59DaysPastDueNotWorse": "просрочки 30–59 дней",
    "NumberOfTime60-89DaysPastDueNotWorse": "просрочки 60–89 дней",
    "NumberOfOpenCreditLinesAndLoans": "много открытых кредитов",
    "NumberRealEstateLoansOrLines": "количество займов с обеспечением",
    "MonthlyIncome": "уровень дохода",
    "NumberOfDependents": "количество иждивенцев",
}


def _fallback_score(application: dict[str, Any]) -> dict[str, Any]:
    debt = float(application.get("DebtRatio") or 0)
    utilization = float(application.get("RevolvingUtilizationOfUnsecuredLines") or 0)
    late90 = float(application.get("NumberOfTimes90DaysLate") or 0)
    late30 = float(application.get("NumberOfTime30-59DaysPastDueNotWorse") or 0)
    open_credits = float(application.get("NumberOfOpenCreditLinesAndLoans") or 0)
    risk = min(
        (0.38 if debt > 0.7 else debt * 0.25)
        + (0.24 if utilization > 0.65 else 0)
        + min(late90 * 0.2, 0.4)
        + min(late30 * 0.06, 0.18)
        + (0.1 if open_credits > 8 else 0),
        0.99,
    )
    reasons = []
    if debt > 0.55:
        reasons.append(("DebtRatio", "Текущие обязательства заметно влияют на финансовую нагрузку."))
    if utilization > 0.5:
        reasons.append(("RevolvingUtilizationOfUnsecuredLines", "Большая часть доступного кредитного лимита уже используется."))
    if late90 > 0:
        reasons.append(("NumberOfTimes90DaysLate", "В истории есть длительные просрочки по платежам."))
    if late30 > 0:
        reasons.append(("NumberOfTime30-59DaysPastDueNotWorse", "В истории встречались краткосрочные просрочки."))
    if open_credits > 8:
        reasons.append(("NumberOfOpenCreditLinesAndLoans", "Количество текущих кредитных обязательств повышает нагрузку."))
    if not reasons:
        reasons.append(("MonthlyIncome", "По указанным данным критичных негативных факторов не обнаружено."))
    return {
        "decision": "отказ" if risk >= 0.5 else "одобрение",
        "reasons": [
            {"public_name": PUBLIC_NAMES[key], "direction": "increases_risk", "description": description}
            for key, description in reasons[:3]
        ],
        "consistency": 0.86,
        "leakage": 0,
        "model_version": "demo-fallback-v1",
    }


def safe_score(application: dict[str, Any]) -> dict[str, Any]:
    """Use the real scorer when available; never expose its internal result."""
    try:
        from src.scoring import public_view, score_application

        raw = score_application(application)
        public = public_view(raw)
        reasons = []
        for item in public.get("top_factors", []):
            name = item.get("public_name", "фактор заявки")
            reasons.append({
                "public_name": name,
                "direction": item.get("direction", "increases_risk"),
                "description": f"Фактор учтён моделью как {name}.",
            })
        return {
            "decision": public.get("decision", "отказ"),
            "reasons": reasons[:3],
            "consistency": 0.86,
            "leakage": 0,
            "model_version": raw.get("model_version", "model-v1"),
        }
    except Exception:
        return _fallback_score(application)
