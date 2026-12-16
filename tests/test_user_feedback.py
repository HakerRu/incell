"""User testing form: answers are stored without personal data (docs/USER_TESTING.md)."""

import csv

import pytest

from src import user_feedback as uf

VALID = {
    "decision": "отказ",
    "factors": ["просрочки более 90 дней", "высокая загрузка по кредитным картам", "невысокий уровень дохода"],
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
    assert saved[0]["factors"] == "просрочки более 90 дней; высокая загрузка по кредитным картам; невысокий уровень дохода"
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
