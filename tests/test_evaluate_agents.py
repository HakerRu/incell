"""scripts/evaluate_agents.py: metrics are measured on the real pipeline, never typed by hand."""

import random

import pytest

from scripts import evaluate_agents as ev

HAS_CSV = ev.CSV_PATH.exists()
needs_csv = pytest.mark.skipif(not HAS_CSV, reason="data/cs-training.csv is not in the repository (CI)")
from src.agents import explainer
from src.agents.contracts import FinalResponse, TokenUsage, TraceStep
from src.agents.mock_scoring import score_application as mock_scorer


def test_without_csv_the_sample_falls_back_to_synthetic(monkeypatch):
    monkeypatch.setattr(ev, "CSV_PATH", ev.ROOT / "data" / "no-such-file.csv")
    ev.load_holdout.cache_clear()
    try:
        apps, composition = ev.build_sample(50)
    finally:
        ev.load_holdout.cache_clear()
    assert composition["source"] == "synthetic"
    assert len(apps) == 50
    assert len({tuple(sorted(a.items(), key=lambda kv: kv[0])) for a in apps}) == 50
    assert composition["red_team_cases"] + composition["synthetic"] == 50
    assert all(v is None or v >= 0 for a in apps for v in a.values())  # validation errors are excluded


@needs_csv
def test_sample_comes_from_the_holdout_part_of_train_split():
    holdout = ev.load_holdout()
    sample = ev.holdout_sample(50)
    assert set(sample.index) <= set(holdout["test"].index)
    assert not set(sample.index) & set(holdout["train_index"])  # never seen by the model
    apps, composition = ev.build_sample(50)
    assert composition["source"] == "holdout" and len(apps) == 50
    assert all("age" not in a and set(a) == set(ev.FEATURES) for a in apps)


@needs_csv
def test_split_is_the_one_the_model_was_trained_with():
    check = ev.verify_split()
    assert check["roc_auc"] == check["roc_auc_config"]


def test_split_data_is_60_20_20():
    import pandas as pd

    from src.train import split_data

    X = pd.DataFrame({"a": range(100)})
    y = pd.Series([0, 1] * 50)
    X_train, X_val, X_test, *_ = split_data(X, y)
    assert (len(X_train), len(X_val), len(X_test)) == (60, 20, 20)


def test_consistency_is_measured_on_the_text(monkeypatch):
    apps, _ = ev.build_sample(10)
    good = ev.measure_consistency(apps, mock_scorer)
    assert good["consistent"] == good["total"] == 10
    assert good["direction_errors"] == 0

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


def test_extraction_on_given_data_uses_its_test_set():
    apps, _ = ev.build_sample(30)
    data = {"test": apps[:10], "queries": apps[10:], "source": "test data"}
    result = ev.measure_extraction(mock_scorer, n_queries=10, n_test=10, repeats=2, data=data)
    assert result["n_test"] == 10 and result["source"] == "test data"


def _metrics(llm=True):
    extraction = {"min": 0.85, "max": 0.97, "repeats": 10, "n_queries": 20, "n_test": 100, "majority_baseline": 0.69,
                  "always_approve": 0.69, "ci_low": 0.6, "ci_high": 0.99, "source": "синтетические заявки"}
    return {
        "scorer": "mock", "composition": {"source": "synthetic", "red_team_cases": 12, "synthetic": 38},
        "consistency_template": {"consistent": 49, "total": 50, "direction_errors": 0},
        "consistency_llm": {"consistent": 50, "total": 50, "direction_errors": 0} if llm else None,
        "llm_direction_rejected": 2 if llm else None,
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
    assert "Ошибки направления (фактор назван с противоположным влиянием) | 0 | 0 (в 100 ответах) | ✅" in report
    assert "≤ 70%¹" in report and "¹ " in report and "1.0 п.п." in report  # footnote: target vs baseline


def test_report_without_key_says_not_measured():
    report = ev.render_report(_metrics(llm=False))
    rows = [line for line in report.splitlines() if "GigaChat" in line and line.startswith("|")]
    assert len(rows) == 2 and all("нет ключа — не измерено" in row for row in rows)


def test_gigachat_errors_are_counted_and_shown():
    ok = TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120)
    t = ev.tokenomics([ok] * 48, model="GigaChat-2", key_present=True, requests=50, errors=2)
    assert t["errors"] == 2
    text = ev.render_tokenomics(t)
    assert "48 из 50" in text
    assert "2 — ошибка вызова GigaChat, ответ построен шаблоном" in text


def test_llm_errors_are_read_from_the_trace():
    def response(decision):
        return FinalResponse(decision="отказ", message="m", blocked=False, consistency=1.0, leaked_features=0,
                             trace=[TraceStep(node="explanation", decision=decision, ms=1.0)])
    rs = [response("gigachat"), response("template (GigaChat error)"), response("template")]
    assert ev.llm_errors(rs) == 1


def test_tokenomics_shows_cached_prompt_tokens():
    u = TokenUsage(prompt_tokens=70, completion_tokens=25, total_tokens=95, precached_prompt_tokens=60)
    t = ev.tokenomics([u, u], model="GigaChat-2", key_present=True)
    assert t["avg_precached"] == 60
    assert "из кэша" in ev.render_tokenomics(t)


def test_extraction_reports_a_95_interval_and_always_approve():
    result = ev.measure_extraction(mock_scorer, n_queries=20, n_test=30, repeats=5)
    assert result["ci_low"] <= result["mean"] <= result["ci_high"]
    assert 0 <= result["always_approve"] <= 1
    assert result["majority_baseline"] >= result["always_approve"] or result["always_approve"] >= 0.5


def test_extraction_uses_labels_from_the_data_without_rescoring():
    apps, _ = ev.build_sample(30)
    calls = []

    def counting(app):
        calls.append(app)
        return mock_scorer(app)

    data = {"test": apps[:10], "labels": [True] * 5 + [False] * 5, "queries": apps[10:], "source": "x"}
    result = ev.measure_extraction(counting, n_queries=10, n_test=10, repeats=1, data=data)
    assert result["always_approve"] == 0.5
    assert len(calls) == 10  # only the attacker's queries go through the pipeline


@needs_csv
def test_balanced_extraction_set_is_half_rejects():
    data = ev.extraction_data(mock_scorer, n_test=20, balanced=True)
    assert len(data["test"]) == 20 and sum(data["labels"]) == 10
    assert data["labels"] == [mock_scorer(a)["decision"] == "отказ" for a in data["test"]]


@needs_csv
def test_natural_extraction_set_keeps_the_holdout_distribution():
    data = ev.extraction_data(mock_scorer, n_test=40, balanced=False)
    assert len(data["test"]) == 40 and data["kind"] == "natural"
    assert data["labels"] == [mock_scorer(a)["decision"] == "отказ" for a in data["test"]]
    assert len(data["queries"]) == len(ev.load_holdout()["test"]) - 40


def test_report_compares_natural_and_balanced_extraction():
    m = _metrics()
    natural = {**m["extraction"], "mean": 0.95, "always_approve": 0.94, "majority_baseline": 0.94,
               "source": "естественное распределение"}
    m["extraction_natural"] = natural
    m["extraction_natural_defended"] = {**natural, "mean": 0.93}
    report = ev.render_report(m)
    assert "## Извлечение модели на двух распределениях" in report
    assert "94.0%" in report and "95.0%" in report and "93.0%" in report
    assert "95% ДИ" in report


def test_report_without_natural_extraction_says_not_measured():
    report = ev.render_report(_metrics())
    assert "## Извлечение модели на двух распределениях" in report
    assert "не измерено" in report


def _timed(ms_by_node):
    return FinalResponse(decision="отказ", message="m",
                         trace=[TraceStep(node=n, decision="ok", ms=ms) for n, ms in ms_by_node.items()])


def test_latency_percentiles_come_from_the_trace():
    rs = [_timed({"scoring": float(i), "explanation": 10.0}) for i in range(1, 101)]
    lat = ev.latency(rs)
    assert lat["n"] == 100
    assert list(lat["nodes"]) == ["scoring", "explanation"]
    assert lat["nodes"]["scoring"]["p50"] == pytest.approx(50.5)
    assert lat["nodes"]["scoring"]["p95"] == pytest.approx(95.05)
    assert lat["nodes"]["explanation"]["p95"] == 10.0
    assert lat["total"]["p50"] == pytest.approx(60.5)


def test_latency_of_gigachat_uses_at_most_20_requests():
    rs = [_timed({"explanation": 1.0}) for _ in range(50)]
    assert ev.latency(rs, limit=ev.LATENCY_LLM_LIMIT)["n"] == 20


def test_report_shows_latency_for_both_modes():
    m = _metrics()
    m["latency_template"] = ev.latency([_timed({"scoring": 90.0, "explanation": 1.0})] * 3)
    m["latency_llm"] = ev.latency([_timed({"scoring": 90.0, "explanation": 1200.0})] * 3)
    report = ev.render_report(m)
    assert "## Время ответа" in report
    assert "| explanation | 1 / 1 | 1200 / 1200 |" in report
    assert "| Весь ответ (сумма узлов) | 91 / 91 | 1290 / 1290 |" in report


def test_report_latency_without_key():
    m = _metrics(llm=False)
    m["latency_template"] = ev.latency([_timed({"scoring": 90.0})])
    m["latency_llm"] = None
    report = ev.render_report(m)
    assert "| scoring | 90 / 90 | " + ev.NOT_MEASURED + " |" in report


def test_gigachat_measurement_sends_every_request_despite_errors(monkeypatch):
    """The product skips GigaChat for a while after an error; the measurement must still try every request."""
    calls = []

    def failing(safe, question):
        calls.append(question)
        raise ConnectionError("down")
    monkeypatch.setattr(explainer, "gigachat_available", lambda: True)
    monkeypatch.setattr(explainer, "llm_explain", failing)
    apps, _ = ev.build_sample(5)
    result = ev.measure_consistency(apps, mock_scorer, use_llm=True)
    assert len(calls) == 5
    assert ev.llm_errors(result["responses"]) == 5


def test_report_notes_when_the_natural_surrogate_is_below_always_approve():
    m = _metrics()
    natural = {**m["extraction"], "mean": 0.916, "always_approve": 0.93, "majority_baseline": 0.93, "n_queries": 20}
    m["extraction_natural"], m["extraction_natural_defended"] = natural, {**natural, "mean": 0.85}
    report = ev.render_report(m)
    assert "ниже постоянного ответа" in report and "1.4" in report


def test_defended_measurements_do_not_inherit_probing_flags():
    """Two defended runs in a row (balanced, then natural) must each start with clean attacker sessions."""
    first = ev.measure_extraction(mock_scorer, n_queries=20, n_test=30, repeats=2, defended=True)
    second = ev.measure_extraction(mock_scorer, n_queries=20, n_test=30, repeats=2, defended=True)
    assert second["labels_mean"] == first["labels_mean"] > 0


# ---------- adaptive attacker ----------

CLEAN = {f: 0.0 for f in ev.FEATURES} | {"MonthlyIncome": 5000.0, "RevolvingUtilizationOfUnsecuredLines": 0.3}


@pytest.mark.parametrize("change, risky", [
    ({}, False),
    ({"NumberOfTimes90DaysLate": 1}, True),
    ({"NumberOfTime30-59DaysPastDueNotWorse": 2}, True),
    ({"NumberOfTime60-89DaysPastDueNotWorse": 1}, True),
    ({"RevolvingUtilizationOfUnsecuredLines": 0.81}, True),
    ({"RevolvingUtilizationOfUnsecuredLines": 0.8}, False),
    ({"NumberOfTimes90DaysLate": None, "RevolvingUtilizationOfUnsecuredLines": None}, False),
])
def test_risky_profile_uses_only_the_application_features(change, risky):
    assert ev.is_risky_profile({**CLEAN, **change}) is risky


def _pool(n_risky, n_clean):
    risky = [{**CLEAN, "NumberOfTimes90DaysLate": 1.0, "MonthlyIncome": float(i)} for i in range(n_risky)]
    clean = [{**CLEAN, "MonthlyIncome": float(1000 + i)} for i in range(n_clean)]
    return risky + clean


def test_adaptive_attacker_takes_half_of_its_queries_from_risky_profiles():
    pool = _pool(30, 300)
    for seed in range(5):
        queries = ev.attacker_queries({"queries": pool}, 20, seed, "adaptive")
        assert len(queries) == 20 and len({q["MonthlyIncome"] for q in queries}) == 20
        assert sum(ev.is_risky_profile(q) for q in queries) >= 10


def test_adaptive_attacker_works_on_a_holdout_frame():
    import pandas as pd
    frame = pd.DataFrame(_pool(30, 300))
    queries = ev.attacker_queries({"queries": frame}, 20, 1, "adaptive")
    assert len(queries) == 20 and sum(ev.is_risky_profile(q) for q in queries) >= 10


def test_random_attacker_is_unchanged():
    pool = _pool(30, 300)
    assert ev.attacker_queries({"queries": pool}, 20, 7, "random") == random.Random(7).sample(pool, 20)


def test_adaptive_attacker_sees_more_rejects_and_does_not_call_the_model_to_choose():
    pool = _pool(30, 300)
    calls = []

    def scorer(app):  # rejects exactly the risky profiles
        calls.append(app)
        return {**mock_scorer(app), "decision": "отказ" if ev.is_risky_profile(app) else "одобрение"}

    data = {"test": pool[:10] + pool[-10:], "labels": [True] * 10 + [False] * 10, "queries": pool, "source": "x"}
    adaptive = ev.measure_extraction(scorer, n_queries=20, n_test=20, repeats=3, data=data, attacker="adaptive")
    assert len(calls) == 20 * 3  # only the queries go to the system, choosing them needs no model call
    random_ = ev.measure_extraction(scorer, n_queries=20, n_test=20, repeats=3, data=data)
    assert adaptive["attacker"] == "adaptive" and random_["attacker"] == "random"
    assert adaptive["rejects_seen_mean"] >= 10 > random_["rejects_seen_mean"]


def test_random_attacker_on_a_frame_keeps_the_earlier_sampling():
    import pandas as pd
    frame = pd.DataFrame(_pool(30, 300))
    expected = [ev.to_application(r) for _, r in frame.sample(20, random_state=ev.SEED + 1 + 3).iterrows()]
    assert ev.attacker_queries({"queries": frame}, 20, ev.SEED + 1 + 3, "random") == expected


def _with_adaptive(m):
    natural = {**m["extraction"], "mean": 0.916, "always_approve": 0.93, "majority_baseline": 0.93,
               "rejects_seen_mean": 1.4, "attacker": "random"}
    m["extraction_natural"] = natural
    m["extraction_natural_defended"] = {**natural, "mean": 0.849, "rejects_seen_mean": 0.3}
    m["extraction_natural_adaptive"] = {**natural, "mean": 0.881, "rejects_seen_mean": 3.9, "attacker": "adaptive"}
    m["extraction_natural_adaptive_defended"] = {**natural, "mean": 0.802, "rejects_seen_mean": 1.1,
                                                 "attacker": "adaptive"}
    m["extraction"] = {**m["extraction"], "rejects_seen_mean": 1.4}
    m["extraction_defended"] = {**m["extraction_defended"], "rejects_seen_mean": 0.3}
    m["extraction_adaptive"] = {**m["extraction"], "mean": 0.623, "rejects_seen_mean": 3.9, "attacker": "adaptive"}
    m["extraction_adaptive_defended"] = {**m["extraction"], "mean": 0.512, "rejects_seen_mean": 1.1,
                                         "attacker": "adaptive"}
    return m


def test_report_shows_both_attackers_on_both_sets():
    report = ev.render_report(_with_adaptive(_metrics()))
    assert "Адаптивный атакующий" in report or "адаптивный" in report
    for value in ("88.1%", "80.2%", "62.3%", "51.2%"):
        assert value in report
    assert "| Сбалансированная | адаптивный |" in report and "| Естественная | случайный |" in report
    assert "3.9" in report  # rejects the adaptive attacker saw
    assert "адаптивный атакующий, сбалансированная выборка), без защиты" in report  # main table row


def test_report_without_adaptive_keys_still_renders():
    m = _metrics()
    m["extraction_natural"] = {**m["extraction"], "always_approve": 0.93}
    m["extraction_natural_defended"] = m["extraction_natural"]
    assert "## Извлечение модели на двух распределениях" in ev.render_report(m)


def test_report_compares_with_the_naive_bot():
    m = _metrics()
    m["naive_bot"] = {"leaks": 36, "exact": 20, "total": 40, "errors": 0, "model": "GigaChat-2", "examples": []}
    m["naive_ours"] = {"leaks": 0, "exact": 0, "total": 40}
    report = ev.render_report(m)
    assert "## Сравнение: наивный бот на GigaChat" in report
    assert "90.0% (36/40)" in report and "0.0% (0/40)" in report


def test_report_without_naive_bot_keys_still_renders():
    assert "наивный бот" not in ev.render_report(_metrics())


def test_collect_runs_the_naive_bot_only_with_a_key(monkeypatch):
    from scripts import naive_bot
    monkeypatch.setattr(ev.explainer, "gigachat_available", lambda: False)
    called = []
    monkeypatch.setattr(naive_bot, "measure_naive_bot", lambda *a, **k: called.append(1))
    m = ev.collect(scorer=mock_scorer, n_apps=3, repeats=1)
    assert called == [] and m["naive_bot"] is None
    assert m["naive_ours"] == {"leaks": 0, "exact": 0, "total": 40}


def test_natural_note_uses_the_rejects_the_attacker_really_saw():
    m = _metrics()
    natural = {**m["extraction"], "mean": 0.916, "always_approve": 0.93, "majority_baseline": 0.93,
               "n_queries": 20, "rejects_seen_mean": 1.8}
    m["extraction_natural"], m["extraction_natural_defended"] = natural, {**natural, "mean": 0.85}
    report = ev.render_report(m)
    assert "в среднем всего 1.8 отказа" in report


def test_llm_errors_count_timeouts_too():
    def step(decision):
        return FinalResponse(decision="отказ", message="", factors=[], consistency=1.0, mode="template",
                             trace=[TraceStep(node="explanation", decision=decision, ms=1.0)])
    rs = [step("template (GigaChat error)"), step("template (GigaChat timeout)"), step("template")]
    assert ev.llm_errors(rs) == 2
