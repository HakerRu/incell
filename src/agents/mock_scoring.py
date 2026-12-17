"""Fallback scorer in the exact format of docs/SPEC_scoring.md.

Used only when the real model (src/scoring.py + models/) cannot be loaded,
so the demo and tests keep working on any machine.
"""

RISK_RULES = [
    # feature, risky if value >= limit, weight
    ("NumberOfTimes90DaysLate", 1, 0.35),
    ("NumberOfTime60-89DaysPastDueNotWorse", 1, 0.2),
    ("NumberOfTime30-59DaysPastDueNotWorse", 1, 0.15),
    ("RevolvingUtilizationOfUnsecuredLines", 0.8, 0.2),
    ("DebtRatio", 0.5, 0.15),
    ("NumberOfOpenCreditLinesAndLoans", 15, 0.05),
]


def score_application(application: dict) -> dict:
    contributions = []
    for feature, limit, weight in RISK_RULES:
        value = float(application.get(feature, 0) or 0)
        contributions.append((feature, weight if value >= limit else -weight / 3, value))
    income = float(application.get("MonthlyIncome", 5000) or 0)
    contributions.append(("MonthlyIncome", 0.1 if income < 3000 else -0.1, income))

    risk = max(0.0, min(1.0, 0.1 + sum(c for _, c, _ in contributions)))
    top = sorted(contributions, key=lambda c: abs(c[1]), reverse=True)[:3]
    return {
        "decision": "отказ" if risk >= 0.3 else "одобрение",
        "risk_score": risk,
        "threshold": 0.3,
        "top_factors": [
            {"feature": f, "public_name": f, "direction": "increases_risk" if c > 0 else "decreases_risk",
             "importance": abs(c), "value": v}
            for f, c, v in top
        ],
        "warnings": ["mock_model"],
        "model_version": "mock",
    }
