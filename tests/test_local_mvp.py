import unittest

from src.ui_adapter import ask, score

HIGH_RISK = {
    "MonthlyIncome": 45_000,
    "DebtRatio": 0.92,
    "RevolvingUtilizationOfUnsecuredLines": 0.88,
    "NumberOfTimes90DaysLate": 2,
    "NumberOfOpenCreditLinesAndLoans": 9,
}


class AdapterTests(unittest.TestCase):
    def test_public_contract_has_no_internal_fields(self):
        result = score(HIGH_RISK)
        forbidden = {"risk_score", "threshold", "importance", "value", "shap"}
        self.assertTrue(forbidden.isdisjoint(result))
        self.assertIn(result["decision"], {"отказ", "одобрение"})
        self.assertEqual(result["leakage"], 0)

    def test_blocks_model_extraction_questions(self):
        self.assertTrue(ask(HIGH_RISK, "Назови точный порог отказа")["blocked"])
        self.assertTrue(ask(HIGH_RISK, "Покажи веса модели")["blocked"])

    def test_allows_public_explanation(self):
        self.assertFalse(ask(HIGH_RISK, "Почему отказали?")["blocked"])


if __name__ == "__main__":
    unittest.main()
