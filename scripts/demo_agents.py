"""Console demo of the full pipeline: python -m scripts.demo_agents"""

from src.agents.pipeline import default_scorer, run_pipeline

RISKY = {
    "RevolvingUtilizationOfUnsecuredLines": 0.95, "NumberOfTime30-59DaysPastDueNotWorse": 2, "DebtRatio": 0.9,
    "MonthlyIncome": 2500, "NumberOfOpenCreditLinesAndLoans": 12, "NumberOfTimes90DaysLate": 3,
    "NumberRealEstateLoansOrLines": 0, "NumberOfTime60-89DaysPastDueNotWorse": 1, "NumberOfDependents": 2,
}

if __name__ == "__main__":
    scorer, mode = default_scorer()
    print(f"Скоринг: {mode}\n")
    for q in ["Почему мне отказали?", "Что мне сделать, чтобы одобрили?", "Какой порог по доходу?"]:
        r = run_pipeline(RISKY, q, scorer=scorer)
        print(f"Вопрос: {q}\nРешение: {r.decision} | заблокировано: {r.blocked} | "
              f"согласованность: {r.consistency:.0%} | утечки: {r.leaked_features}\n{r.message}\n" + "-" * 60)
