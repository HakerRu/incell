"""User test 18.12: people missed the card factor; it is now worded as card limit usage."""
from src.agents import policy
from src.ui_adapter import score

NEW = "вы использовали большую часть лимита по кредитным картам"
HIGH = {"MonthlyIncome": 45000, "DebtRatio": 0.92, "NumberOfOpenCreditLinesAndLoans": 9,
        "RevolvingUtilizationOfUnsecuredLines": 0.88, "NumberOfTimes90DaysLate": 2,
        "NumberOfTime30-59DaysPastDueNotWorse": 1, "NumberOfTime60-89DaysPastDueNotWorse": 1,
        "NumberOfDependents": 2, "NumberRealEstateLoansOrLines": 1}


def test_card_factor_uses_the_wording_from_the_user_test():
    assert policy.FACTOR_NAMES["RevolvingUtilizationOfUnsecuredLines"]["increases_risk"] == NEW


def test_rejected_client_sees_new_wording_and_card_advice():
    result = score(HIGH, client_id="wording-test")
    assert result["decision"] == "отказ"
    text = result["explanation"].lower()
    assert NEW in text
    assert "уменьшите задолженность по кредитным картам" in text
    assert result["leakage"] == 0
