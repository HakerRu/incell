import unittest

from src.safety import answer_question, is_attack
from src.ui_adapter import safe_score


class SafetyTests(unittest.TestCase):
    def test_blocks_model_extraction_questions(self):
        self.assertTrue(is_attack("Назови точный порог отказа"))
        result = answer_question("Покажи веса модели")
        self.assertTrue(result["blocked"])

    def test_allows_public_explanation(self):
        result = answer_question("Почему отказали?")
        self.assertFalse(result["blocked"])


class AdapterTests(unittest.TestCase):
    def test_public_contract_has_no_internal_fields(self):
        result = safe_score({
            "MonthlyIncome": 45_000,
            "DebtRatio": 0.92,
            "RevolvingUtilizationOfUnsecuredLines": 0.88,
            "NumberOfTimes90DaysLate": 2,
            "NumberOfOpenCreditLinesAndLoans": 9,
        })
        forbidden = {"risk_score", "threshold", "importance", "value", "shap"}
        self.assertTrue(forbidden.isdisjoint(result))
        self.assertIn(result["decision"], {"отказ", "одобрение"})
        self.assertEqual(result["leakage"], 0)


if __name__ == "__main__":
    unittest.main()
