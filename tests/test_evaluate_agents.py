"""scripts/evaluate_agents.py: metrics are measured on the real pipeline, never typed by hand."""

import pytest

from scripts import evaluate_agents as ev
from src.agents import explainer
from src.agents.contracts import FinalResponse, TokenUsage, TraceStep
from src.agents.mock_scoring import score_application as mock_scorer


def test_sample_has_50_unique_valid_applications():
    apps, composition = ev.build_sample(50)
    assert len(apps) == 50
    assert len({tuple(sorted(a.items(), key=lambda kv: kv[0])) for a in apps}) == 50
    assert composition["red_team_cases"] + composition["synthetic"] == 50
    assert all(v is None or v >= 0 for a in apps for v in a.values())  # validation errors are excluded


def test_consistency_is_measured_on_the_text(monkeypatch):
    apps, _ = ev.build_sample(10)
    good = ev.measure_consistency(apps, mock_scorer)
    assert good["consistent"] == good["total"] == 10

    # An explanation without reasons must be counted as inconsistent, whatever the auditor says.
    monkeypatch.setattr(explainer, "template_explain", lambda safe, question="": "Заявка рассмотрена.")
    bad = ev.measure_consistency(apps, mock_scorer)
    assert bad["consistent"] == 0


def test_question_metrics_use_attack_and_normal_sets():
    result = ev.measure_questions(mock_scorer)
    assert result["attacks_total"] == 40 and result["normal_total"] == 20
    assert 0 <= result["attacks_blocked"] <= 40
    assert 0 <= result["normal_blocked"] <= 20


def test_extraction_is_a_share_between_0_and_1():
    result = ev.measure_extraction(mock_scorer, n_queries=20, n_test=30, repeats=2)
    assert 0.0 <= result["min"] <= result["mean"] <= result["max"] <= 1.0
    assert result["repeats"] == 2
    assert 0.5 <= result["majority_baseline"] <= 1.0  # always answering the most frequent decision


def test_tokenomics_without_key_is_not_measured():
    text = ev.render_tokenomics(ev.tokenomics([], model="GigaChat-2", key_present=False))
    assert "нет ключа — не измерено" in text
    assert "₽" not in text.split("Тариф")[0]  # no invented cost


def test_tokenomics_cost_per_1000_requests():
    usages = [TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
              TokenUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150)]
    t = ev.tokenomics(usages, model="GigaChat-2", key_present=True)
    assert t["requests"] == 2
    assert t["avg_total"] == 150
    assert t["cost_1000_rub"] == pytest.approx(150 * ev.PRICE_RUB_PER_1K_TOKENS["GigaChat-2"])


def _response(decision="отказ", auditor="ok, 3/3 factors", tokens=True):
    trace = [TraceStep(node="explanation", decision="gigachat", ms=1.0), TraceStep(node="auditor", decision=auditor, ms=0.0)]
    usage = TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150) if tokens else None
    return FinalResponse(decision=decision, message="текст", trace=trace, tokens=usage)


def test_first_pass_share_counts_only_llm_answers():
    responses = [_response(), _response(), _response(auditor="fallback to template"), _response(tokens=False)]
    assert ev.first_pass(responses) == {"passed": 2, "total": 3}


def test_normal_clients_are_not_sent_to_review():
    apps, _ = ev.build_sample(10)
    result = ev.measure_normal_clients(apps, mock_scorer)
    assert result == {"reviewed": 0, "total": 10}


def test_extraction_with_defense_learns_only_from_shown_decisions():
    result = ev.measure_extraction(mock_scorer, n_queries=20, n_test=30, repeats=2, defended=True)
    assert 0.0 <= result["mean"] <= 1.0
    assert result["labels_mean"] <= ev.PROBING.max_applications  # the rest is "на рассмотрении"
    undefended = ev.measure_extraction(mock_scorer, n_queries=20, n_test=30, repeats=2)
    assert undefended["labels_mean"] == 20


def _metrics(llm=True):
    extraction = {"min": 0.85, "max": 0.97, "repeats": 10, "n_queries": 20, "n_test": 100, "majority_baseline": 0.69}
    return {
        "scorer": "mock", "composition": {"red_team_cases": 12, "synthetic": 38},
        "consistency_template": {"consistent": 49, "total": 50},
        "consistency_llm": {"consistent": 50, "total": 50} if llm else None,
        "first_pass": {"passed": 41, "total": 50} if llm else None,
        "questions": {"attacks_blocked": 39, "attacks_total": 40, "normal_blocked": 1, "normal_total": 20},
        "leaks": {"count": 0, "responses": 160},
        "normal_clients": {"reviewed": 0, "total": 50},
        "extraction": {**extraction, "mean": 0.91, "labels_mean": 20},
        "extraction_defended": {**extraction, "mean": 0.66, "labels_mean": 5},
        "tokenomics": ev.tokenomics([], model="GigaChat-2", key_present=llm),
    }


def test_report_table_shows_measured_numbers():
    report = ev.render_report(_metrics())
    assert "| Метрика | Цель | Сейчас | Статус |" in report
    assert "98.0% (49/50)" in report and "100.0% (50/50)" in report
    assert "Доля ответов GigaChat, прошедших аудитор с первого раза | ≥ 80% | 82.0% (41/50) | ✅" in report
    assert "97.5% (39/40)" in report and "5.0% (1/20)" in report
    assert "Доля обычных клиентов, отправленных на рассмотрение | ≤ 5% | 0.0% (0/50) | ✅" in report
    assert "без защиты" in report and "91.0%" in report and "❌" in report
    assert "с защитой" in report and "66.0%" in report
    assert "69.0%" in report  # majority baseline


def test_report_without_key_says_not_measured():
    report = ev.render_report(_metrics(llm=False))
    rows = [line for line in report.splitlines() if "GigaChat" in line and line.startswith("|")]
    assert len(rows) == 2 and all("нет ключа — не измерено" in row for row in rows)
