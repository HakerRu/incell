"""Role 3: policy filter.

Turns the raw scoring result (docs/SPEC_scoring.md) into SafeExplanationInput.
Whitelist logic: a feature that is not listed here is forbidden.
"""

from src.agents.contracts import PublicFactor, SafeExplanationInput

# Raw feature name -> public Russian name. Only these may reach the explainer.
ALLOWED_FEATURES: dict[str, str] = {
    "RevolvingUtilizationOfUnsecuredLines": "высокая загрузка по кредитным картам",
    "NumberOfTime30-59DaysPastDueNotWorse": "просрочки 30-59 дней",
    "DebtRatio": "высокая долговая нагрузка",
    "MonthlyIncome": "уровень дохода",
    "NumberOfOpenCreditLinesAndLoans": "количество открытых кредитов",
    "NumberOfTimes90DaysLate": "просрочки более 90 дней",
    "NumberRealEstateLoansOrLines": "количество ипотек",
    "NumberOfTime60-89DaysPastDueNotWorse": "просрочки 60-89 дней",
    "NumberOfDependents": "количество иждивенцев",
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
        factors.append(
            PublicFactor(
                public_name=ALLOWED_FEATURES[feature],
                direction=raw.get("direction", "increases_risk"),
                rank=len(factors) + 1,
            )
        )

    warnings = [w for w in score_result.get("warnings", []) if isinstance(w, str)]
    if not factors:
        warnings.append("no_public_factors")

    return SafeExplanationInput(decision=score_result["decision"], top_factors=factors, warnings=warnings)
