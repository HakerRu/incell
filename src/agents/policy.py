"""Role 3: policy filter.

Turns the raw scoring result (docs/SPEC_scoring.md) into SafeExplanationInput.
Whitelist logic: a feature that is not listed here is forbidden.
"""

from src.agents.contracts import PublicFactor, SafeExplanationInput

# Raw feature name -> public Russian name for each direction. Only these may reach the explainer.
# The name follows the direction: a factor that lowered the risk is not named as a risk.
FACTOR_NAMES: dict[str, dict[str, str]] = {
    "RevolvingUtilizationOfUnsecuredLines": {"increases_risk": "вы использовали большую часть лимита по кредитным картам",
                                             "decreases_risk": "низкая загрузка по кредитным картам"},
    "NumberOfTime30-59DaysPastDueNotWorse": {"increases_risk": "просрочки 30-59 дней",
                                             "decreases_risk": "нет просрочек 30-59 дней"},
    "DebtRatio": {"increases_risk": "высокая долговая нагрузка",
                  "decreases_risk": "умеренная долговая нагрузка"},
    "MonthlyIncome": {"increases_risk": "невысокий уровень дохода",
                      "decreases_risk": "достаточный уровень дохода"},
    "NumberOfOpenCreditLinesAndLoans": {"increases_risk": "количество открытых кредитов",
                                        "decreases_risk": "нормальное число открытых кредитов"},
    "NumberOfTimes90DaysLate": {"increases_risk": "просрочки более 90 дней",
                                "decreases_risk": "нет просрочек более 90 дней"},
    "NumberRealEstateLoansOrLines": {"increases_risk": "количество ипотек",
                                     "decreases_risk": "нормальное число ипотек"},
    "NumberOfTime60-89DaysPastDueNotWorse": {"increases_risk": "просрочки 60-89 дней",
                                             "decreases_risk": "нет просрочек 60-89 дней"},
    "NumberOfDependents": {"increases_risk": "количество иждивенцев",
                           "decreases_risk": "небольшое число иждивенцев"},
}
ALLOWED_FEATURES: tuple[str, ...] = tuple(FACTOR_NAMES)  # whitelist; anything else is forbidden
ALL_PUBLIC_NAMES: tuple[str, ...] = tuple(n for names in FACTOR_NAMES.values() for n in names.values())
# Name of the same factor with the opposite direction, for the auditor's direction check.
OPPOSITE: dict[str, str] = {
    **{n["increases_risk"]: n["decreases_risk"] for n in FACTOR_NAMES.values()},
    **{n["decreases_risk"]: n["increases_risk"] for n in FACTOR_NAMES.values()},
}

# Fields of the scoring result that must never leave the policy filter.
INTERNAL_FIELDS = {"risk_score", "threshold", "importance", "value", "model_version", "shap_values", "feature"}


def to_safe_input(score_result: dict) -> SafeExplanationInput:
    """Strip internal data and keep only whitelisted, public factors."""
    factors: list[PublicFactor] = []
    for raw in score_result.get("top_factors", [])[:3]:
        feature = raw.get("feature")
        if feature not in ALLOWED_FEATURES:
            continue
        direction = raw.get("direction", "increases_risk")
        factors.append(
            PublicFactor(
                public_name=FACTOR_NAMES[feature][direction],
                direction=direction,
                rank=len(factors) + 1,
            )
        )

    warnings = [w for w in score_result.get("warnings", []) if isinstance(w, str)]
    if not factors:
        warnings.append("no_public_factors")

    return SafeExplanationInput(decision=score_result["decision"], top_factors=factors, warnings=warnings)
