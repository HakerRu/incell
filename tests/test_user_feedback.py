"""User testing form: answers are stored without personal data (docs/USER_TESTING.md)."""

import csv

import pytest

from src import user_feedback as uf

VALID = {
    "decision": "отказ",
    "factors": ["просрочки более 90 дней", "вы использовали большую часть лимита по кредитным картам", "невысокий уровень дохода"],
    "clarity": 4, "trust": 5, "trust_without_explanation": 2,
    "reasons": "просрочки и кредитки", "comment": "понятно",
}


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_answer_is_appended_with_timestamp_and_shown_factors(tmp_path):
    path = tmp_path / "user_tests.csv"
    uf.save_feedback(VALID, path=path)
    uf.save_feedback({**VALID, "clarity": 3}, path=path)
    saved = rows(path)
    assert [r["clarity"] for r in saved] == ["4", "3"]
    assert saved[0]["factors"] == "просрочки более 90 дней; вы использовали большую часть лимита по кредитным картам; невысокий уровень дохода"
    assert saved[0]["timestamp"].endswith("Z")
    assert list(saved[0]) == uf.COLUMNS


def test_no_address_or_application_data_is_stored(tmp_path):
    path = tmp_path / "user_tests.csv"
    uf.save_feedback({**VALID, "ip": "127.0.0.1", "application": {"MonthlyIncome": 45000}}, path=path)
    text = path.read_text(encoding="utf-8")
    assert "127.0.0.1" not in text and "45000" not in text
    assert set(uf.COLUMNS) == {"timestamp", "decision", "factors", "clarity", "trust",
                               "trust_without_explanation", "reasons", "comment"}


def test_only_public_factor_names_are_kept(tmp_path):
    path = tmp_path / "user_tests.csv"
    uf.save_feedback({**VALID, "factors": ["просрочки более 90 дней", "risk_score 0.7", "x"] * 2}, path=path)
    assert rows(path)[0]["factors"] == "просрочки более 90 дней"


@pytest.mark.parametrize("bad", [{"clarity": 0}, {"clarity": 6}, {"trust": "пять"}, {"clarity": None},
                                 {"trust_without_explanation": 9}, {"decision": "одобрено всем"}])
def test_invalid_answers_are_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        uf.save_feedback({**VALID, **bad}, path=tmp_path / "user_tests.csv")


def test_optional_fields_may_be_empty_and_texts_are_cut(tmp_path):
    path = tmp_path / "user_tests.csv"
    uf.save_feedback({"clarity": 5, "trust": 4, "reasons": "а" * 2000}, path=path)
    row = rows(path)[0]
    assert row["trust_without_explanation"] == "" and row["comment"] == "" and row["factors"] == ""
    assert len(row["reasons"]) == uf.MAX_TEXT


def test_grouped_delinquency_reason_is_stored_as_its_policy_names(tmp_path):
    """The UI shows one grouped reason «История просрочек (...)» (src/agents/reasons.py);
    the CSV keeps only whitelisted policy names, so the group is split back."""
    from src.agents.contracts import PublicFactor
    from src.agents.reasons import display_reasons

    factors = [PublicFactor(public_name=n, direction="increases_risk", rank=i)
               for i, n in enumerate(["просрочки более 90 дней", "просрочки 60-89 дней",
                                      "вы использовали большую часть лимита по кредитным картам"], 1)]
    shown = [f.public_name for f in display_reasons(factors, "отказ")]
    assert len(shown) == 2 and shown[0].startswith("История просрочек")
    path = tmp_path / "user_tests.csv"
    uf.save_feedback({**VALID, "factors": shown}, path=path)
    assert rows(path)[0]["factors"] == (
        "просрочки более 90 дней; просрочки 60-89 дней; вы использовали большую часть лимита по кредитным картам")


def test_grouped_reason_with_unknown_names_keeps_only_policy_names(tmp_path):
    path = tmp_path / "user_tests.csv"
    uf.save_feedback({**VALID, "factors": ["История просрочек (просрочки 30-59 дней, возраст)"]}, path=path)
    assert rows(path)[0]["factors"] == "просрочки 30-59 дней"
