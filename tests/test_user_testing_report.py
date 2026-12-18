"""scripts/user_testing_report.py: results of user testing come from data/user_tests.csv."""

import csv

import pytest

from scripts import user_testing_report as rep
from src.user_feedback import COLUMNS

F90 = "просрочки более 90 дней"
F60 = "просрочки 60-89 дней"
CARDS = "вы использовали большую часть лимита по кредитным картам"
INCOME = "невысокий уровень дохода"


def write(path, answers):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for a in answers:
            writer.writerow({c: a.get(c, "") for c in COLUMNS})


@pytest.mark.parametrize("text, factors, named, ambiguous", [
    ("Были просрочки больше 90 дней и кредитки забиты", [F90, CARDS, INCOME], 2, False),
    ("маленькая зарплата", [F90, CARDS, INCOME], 1, False),
    ("просрочки", [F90, F60, INCOME], 1, True),        # one generic word, two delinquency factors
    ("просрочки и низкий доход", [F90, CARDS, INCOME], 2, False),
    ("доход 300 000", [F90, F60, INCOME], 1, False),   # 300 is not "30-59"
    ("не знаю", [F90, CARDS, INCOME], 0, False),
])
def test_reasons_are_matched_by_keywords(text, factors, named, ambiguous):
    assert rep.match(text, factors) == {"named": named, "ambiguous": ambiguous}


def test_every_public_factor_has_keywords():
    from src.agents.policy import FACTOR_NAMES
    assert set(rep.KEYWORDS) == set(FACTOR_NAMES)


def test_summary_from_a_fixture_csv(tmp_path):
    path = tmp_path / "user_tests.csv"
    shown = "; ".join([F90, CARDS, INCOME])
    write(path, [
        {"decision": "отказ", "factors": shown, "clarity": 5, "trust": 4, "trust_without_explanation": 2,
         "reasons": "просрочки и кредитные карты"},
        {"decision": "отказ", "factors": shown, "clarity": 3, "trust": 3, "trust_without_explanation": 3,
         "reasons": "не понял"},
        {"decision": "отказ", "factors": shown, "clarity": 4, "trust": 5, "reasons": "доход и долги по картам"},
        {"decision": "на рассмотрении", "factors": "", "clarity": 4, "trust": 2, "reasons": ""},
    ])
    s = rep.summarize(rep.load(path))
    assert s["n"] == 4
    assert s["clarity"] == pytest.approx(4.0) and s["trust"] == pytest.approx(3.5)
    assert s["named"] == {"ok": 2, "total": 3}            # the review row has no factors to name
    assert s["paired"] == {"n": 2, "with": 3.5, "without": 2.5}
    assert [r["row"] for r in s["manual"]] == [2]          # non-empty text that matched < 2 factors


def test_report_lists_hypotheses_and_rows_to_check(tmp_path):
    path = tmp_path / "user_tests.csv"
    write(path, [{"decision": "отказ", "factors": "; ".join([F90, F60, INCOME]), "clarity": 4, "trust": 4,
                  "trust_without_explanation": 2, "reasons": "просрочки"}])
    report = rep.render(rep.summarize(rep.load(path)))
    assert "Участников: 1" in report
    assert "H1" in report and "H2" in report and "H3" in report
    assert "Требуют ручной проверки" in report and "просрочки" in report


def test_missing_csv_is_reported_without_writing(tmp_path, capsys):
    out = tmp_path / "RESULTS.md"
    assert rep.main(csv_path=tmp_path / "none.csv", out_path=out) == 1
    assert not out.exists()
    assert "none.csv не найден" in capsys.readouterr().out
