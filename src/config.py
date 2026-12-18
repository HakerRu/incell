# src/config.py
FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

MAX_VALUES = {
    "RevolvingUtilizationOfUnsecuredLines": 1e5,
    "NumberOfTime30-59DaysPastDueNotWorse": 100,
    "DebtRatio": 1e6,
    "MonthlyIncome": 1e7,
    "NumberOfOpenCreditLinesAndLoans": 100,
    "NumberOfTimes90DaysLate": 100,
    "NumberRealEstateLoansOrLines": 100,
    "NumberOfTime60-89DaysPastDueNotWorse": 100,
    "NumberOfDependents": 50,
}

TARGET = "SeriousDlqin2yrs"

PUBLIC_NAMES = {
    "RevolvingUtilizationOfUnsecuredLines": "вы использовали большую часть лимита по кредитным картам",
    "NumberOfTime30-59DaysPastDueNotWorse": "просрочки 30-59 дней",
    "DebtRatio": "высокая долговая нагрузка",
    "MonthlyIncome": "уровень дохода",
    "NumberOfOpenCreditLinesAndLoans": "количество открытых кредитов",
    "NumberOfTimes90DaysLate": "просрочки более 90 дней",
    "NumberRealEstateLoansOrLines": "количество ипотек",
    "NumberOfTime60-89DaysPastDueNotWorse": "просрочки 60-89 дней",
    "NumberOfDependents": "количество иждивенцев"
}