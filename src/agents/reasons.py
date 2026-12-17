"""Group client-facing reasons without changing the auditor's SHAP factors."""

from src.agents.contracts import PublicFactor
from src.agents.policy import FACTOR_NAMES

DELINQUENCY_FEATURES = (
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
)
DELINQUENCY_NAMES = {
    name
    for feature in DELINQUENCY_FEATURES
    for name in FACTOR_NAMES[feature].values()
}


def display_reasons(factors: list[PublicFactor], decision: str) -> list[PublicFactor]:
    if decision != "отказ":
        return factors
    delinquency = [factor for factor in factors if factor.public_name in DELINQUENCY_NAMES]
    if not delinquency:
        return factors

    anchor = next((factor for factor in delinquency if factor.direction == "increases_risk"), delinquency[0])
    names = ", ".join(factor.public_name for factor in delinquency if factor.direction == anchor.direction)
    favorable = [factor.public_name for factor in delinquency if factor.direction != anchor.direction]
    if favorable:
        names += "; положительно повлияли: " + ", ".join(favorable)
    grouped = anchor.model_copy(update={"public_name": f"История просрочек ({names})"})
    return [
        grouped if factor is anchor else factor
        for factor in factors
        if factor is anchor or factor.public_name not in DELINQUENCY_NAMES
    ]
