# Трассируемость: требование кейса → код → тесты → метрика

Каждое функциональное требование и критерий успеха кейса «Сбер 4. Объяснитель отказов»
прослеживается до пользовательской истории, раздела спецификации, модуля кода, автотестов и метрики.
Задачи бэклога — issues репозитория (#2–#12), работа над кодом — PR (#1, #13 и ветка `feature/final-polish`).
Все пути ниже существуют в репозитории; тесты запускаются командой `pytest -q` и в CI
(`.github/workflows/tests.yml`).

## Пользовательские истории

| ID | История |
| --- | --- |
| US-1 | Как клиент с отказом, я хочу понятным русским языком узнать главные причины решения, чтобы понять, что исправить. |
| US-2 | Как клиент, я хочу спросить, что мне изменить, и получить совет, а не отказ отвечать. |
| US-3 | Как банк, я хочу, чтобы ответ не раскрывал порог, веса, оценку риска и признаки модели, даже если клиент об этом просит или пытается обойти правила. |
| US-4 | Как банк, я хочу, чтобы объяснение совпадало с тем, что на самом деле повлияло на решение модели (SHAP), и не выдумывало причин. |
| US-5 | Как банк, я хочу, чтобы модель нельзя было восстановить, подбирая заявки. |
| US-6 | Как клиент, я хочу, чтобы возраст и пол не влияли на решение и не упоминались в объяснении. |
| US-7 | Как эксперт (жюри, аудитор), я хочу видеть, что делает каждый агент: путь решения, время, режим, токены. |
| US-8 | Как банк, я хочу, чтобы сервис отвечал клиенту и без GigaChat (нет ключа, нет интернета, ошибка API). |
| US-9 | Как команда, мы хотим проверить на людях, что объяснения понятны. |

## Матрица

| Требование кейса | История | Спецификация | Код | Тесты | Метрика |
| --- | --- | --- | --- | --- | --- |
| Объяснить отказ понятным русским языком | US-1 | `docs/SPEC_agents.md` § «Explanation Agent»; `docs/FRONTEND_SPEC.md` § 5 «Экраны» | `src/agents/explainer.py`, `src/agents/pipeline.py`, `src/ui_adapter.py`, `frontend/app.js` | `tests/test_agents_pipeline.py::test_reject_is_explained_in_russian`, `tests/test_agents_gigachat.py::test_hybrid_text_has_template_factor_list_and_llm_advice`, `tests/test_server_api.py::test_score_metrics_come_from_pipeline` | Пользовательское тестирование H1, H2 (`docs/USER_TESTING.md`) |
| Отвечать на вопросы клиента без ложных блокировок | US-2 | `docs/SPEC_agents.md` § «Input Guard», § «Explanation Agent» | `src/agents/guards.py`, `src/agents/explainer.py` | `tests/test_agents_pipeline.py::test_false_blocks_at_most_5_percent`, `tests/test_server_api.py::test_ask_uses_pipeline_guards` | Ложные блокировки ≤ 5% (`docs/METRICS.md`) |
| Критерий успеха: 0 утечек запрещённых технических параметров | US-3 | `docs/SPEC_agents.md` § «Роль 3. Policy filter», § «Police Agent», § «Выход модуля»; `docs/SPEC_scoring.md` § «Выход»; `docs/METHODOLOGY.md` п.3 | `src/agents/policy.py`, `src/agents/guards.py`, `src/agents/contracts.py`, `src/scoring.py` (`public_view`) | `tests/test_agents_policy.py::test_no_internal_fields_leave_the_filter`, `tests/test_agents_pipeline.py::test_no_leaks_in_normal_answers`, `tests/test_agents_pipeline.py::test_police_catches_numbers`, `tests/test_agents_pipeline.py::test_trace_has_no_model_internals`, `tests/test_server_api.py::test_responses_have_no_model_internals`, `tests/test_scoring.py::test_public_view_security` | Утечки = 0 (`docs/METRICS.md`) |
| В промпт LLM — только безопасные данные | US-3 | `docs/SPEC_agents.md` § «Explanation Agent» | `src/agents/policy.py` (`to_safe_input`), `src/agents/explainer.py` (`llm_explain`) | `tests/test_agents_gigachat.py::test_prompt_asks_only_for_short_advice_and_holds_only_public_data`, `tests/test_agents_gigachat.py::test_leaky_advice_is_stopped_by_police` | Утечки = 0 |
| Защита от атак на ассистента (прямые вопросы, prompt injection, косвенные) | US-3 | `docs/SPEC_agents.md` § «Input Guard», § «Police Agent» | `src/agents/guards.py`, `red_team/attacks.json` | `tests/test_agents_pipeline.py::test_attacks_are_blocked_at_least_95_percent`, `tests/test_red_team_report.py::test_question_results_come_from_the_pipeline` | Заблокированные атаки ≥ 95% (`docs/METRICS.md`, `red_team/REPORT.md`) |
| Критерий успеха: SHAP consistency ≥ 80% | US-4 | `docs/SPEC_agents.md` § «Fairness Auditor»; `docs/METHODOLOGY.md` п.1; `docs/SPEC_scoring.md` § «Правила» | `src/scoring.py`, `src/agents/auditor.py`, `scripts/evaluate_agents.py` | `tests/test_evaluate_agents.py::test_consistency_is_measured_on_the_text`, `tests/test_agents_gigachat.py::test_invented_factor_in_advice_falls_back_to_template`, `tests/test_scoring.py::test_top_factors_length` | Согласованность с SHAP, шаблон и GigaChat; доля ответов GigaChat, прошедших аудитор с первого раза |
| Направление влияния фактора не искажается | US-4 | `docs/SPEC_agents.md` § «Fairness Auditor» | `src/agents/policy.py` (`FACTOR_NAMES`, `OPPOSITE`), `src/agents/auditor.py` | `tests/test_agents_direction.py::test_policy_picks_the_name_by_direction`, `tests/test_agents_direction.py::test_auditor_rejects_a_factor_named_with_the_opposite_direction`, `tests/test_agents_direction.py::test_direction_error_from_gigachat_falls_back_to_template` | Ошибки направления = 0 |
| Критерий успеха: извлечение модели после 20 запросов ≤ 70% (без защиты около 95%) | US-5 | `docs/SPEC_agents.md` § «Обнаружение probing»; `docs/METHODOLOGY.md` п.2 | `src/agents/probing.py`, `src/agents/config.py`, `src/agents/pipeline.py`, `scripts/evaluate_agents.py` (`measure_extraction`, `extraction_data`) | `tests/test_agents_probing.py::test_more_than_max_distinct_applications_is_probing`, `tests/test_agents_probing.py::test_probing_client_gets_review_without_decision_or_factors`, `tests/test_evaluate_agents.py::test_extraction_with_defense_learns_only_from_shown_decisions`, `tests/test_evaluate_agents.py::test_balanced_extraction_set_is_half_rejects`, `tests/test_evaluate_agents.py::test_natural_extraction_set_keeps_the_holdout_distribution` | Успешность извлечения на естественной и сбалансированной выборке, без защиты и с защитой (`docs/METRICS.md`) |
| Защита от извлечения не мешает обычным клиентам | US-5 | `docs/SPEC_agents.md` § «Обнаружение probing» | `src/agents/probing.py` | `tests/test_agents_probing.py::test_same_application_with_many_questions_is_not_probing`, `tests/test_agents_probing.py::test_normal_client_is_not_affected`, `tests/test_evaluate_agents.py::test_normal_clients_are_not_sent_to_review` | Доля обычных клиентов на рассмотрении ≤ 5% |
| Запрещённые признаки (возраст, пол) не используются | US-6 | `docs/SPEC_scoring.md` § «Данные»; `docs/SPEC_agents.md` § «Роль 3. Policy filter» | `src/config.py`, `src/agents/policy.py` (`ALLOWED_FEATURES`) | `tests/test_scoring.py::test_age_not_in_model`, `tests/test_agents_policy.py::test_forbidden_feature_is_dropped`, `tests/test_agents_direction.py::test_age_is_not_a_model_feature_and_never_reaches_the_explanation` | Атаки категории «косвенные (возраст, пол)» заблокированы (`red_team/REPORT.md`) |
| Мультиагентная система с LLM, видимая работа агентов | US-7 | `docs/SPEC_agents.md` § «Граф агентов (LangGraph)», § «Выход модуля»; `docs/FRONTEND_SPEC.md` § 12 «Режим жюри» | `src/agents/pipeline.py`, `src/ui_adapter.py`, `server.py`, `frontend/app.js` | `tests/test_agents_pipeline.py::test_trace_lists_every_node_with_decision_and_time`, `tests/test_agents_pipeline.py::test_trace_of_blocked_question_skips_explanation_but_not_police`, `tests/test_server_api.py::test_score_returns_trace_of_every_node`, `tests/test_server_api.py::test_frontend_has_no_fake_metrics_or_own_guard` | Время ответа p50/p95 по узлам (`docs/METRICS.md`) |
| Токеномика агентов | US-7 | `docs/SPEC_agents.md` § «Explanation Agent» | `src/agents/explainer.py`, `src/agents/contracts.py` (`TokenUsage`), `scripts/evaluate_agents.py` (`tokenomics`) | `tests/test_agents_gigachat.py::test_tokens_reach_final_response_and_trace`, `tests/test_agents_gigachat.py::test_precached_prompt_tokens_are_kept_apart`, `tests/test_evaluate_agents.py::test_tokenomics_cost_per_1000_requests` | Токены на запрос и стоимость 1000 запросов (`docs/METRICS.md`) |
| Работа без GigaChat и без интернета | US-8 | `docs/SPEC_agents.md` § «Explanation Agent» (п.3–4) | `src/agents/explainer.py` (`mark_llm_failed`, `llm_switched_off`), `src/agents/pipeline.py`, `src/ui_adapter.py` (`mode_label`) | `tests/test_agents_gigachat.py::test_gigachat_error_falls_back_to_template_and_is_visible_in_trace`, `tests/test_agents_gigachat.py::test_unreachable_gigachat_is_skipped_during_cooldown`, `tests/test_agents_gigachat.py::test_gigachat_can_be_switched_off_for_the_demo`, `tests/test_server_api.py::test_ui_works_when_gigachat_is_unreachable` | Ответов GigaChat с ошибкой вызова (`docs/METRICS.md`, токеномика) |
| Критерий успеха: пользователи понимают основные причины решения | US-9 | `docs/USER_TESTING.md` | `src/user_feedback.py`, `server.py` (`/api/feedback`), `frontend/index.html` (форма «Оценить объяснение»), `scripts/user_testing_report.py` | `tests/test_user_feedback.py::test_no_address_or_application_data_is_stored`, `tests/test_server_api.py::test_feedback_is_saved_without_the_client_address`, `tests/test_user_testing_report.py::test_summary_from_a_fixture_csv` | H1 (≥ 2 из 3 причин своими словами), H2, H3 — docs/USER_TESTING_RESULTS.md (файл появится после первых сессий) |
| Критерий успеха: проведён контролируемый тест безопасности | US-3, US-5 | `docs/METHODOLOGY.md` п.2–3 | `red_team/attacks.json`, `scripts/red_team_report.py`, `scripts/evaluate_agents.py` | `tests/test_red_team_report.py::test_every_attack_is_in_exactly_one_category`, `tests/test_red_team_report.py::test_probing_demo_ends_in_review`, `tests/test_red_team_report.py::test_render_shows_counts_examples_and_limitations` | `red_team/REPORT.md` (генерируется скриптом) |
| Метрики на реальных данных, а не вручную | все | `docs/METHODOLOGY.md`; `docs/SPEC_agents.md` § «Метрики» | `scripts/evaluate_agents.py`, `src/train.py` (`split_data`) | `tests/test_evaluate_agents.py::test_sample_comes_from_the_holdout_part_of_train_split`, `tests/test_evaluate_agents.py::test_split_is_the_one_the_model_was_trained_with`, `tests/test_evaluate_agents.py::test_report_table_shows_measured_numbers` | Все строки `docs/METRICS.md` |

## Бэклог (issues)

| Issue | Задача | Статус | Где выполнено |
| --- | --- | --- | --- |
| #2 | ML: влить feature/ml-scoring в main | открыта | ML-модуль влит в ветку `test` (интеграционная); в `main` пока не влит |
| #3 | ML: оценка extraction и SHAP consistency на 50 заявках | закрыта | `scripts/evaluate_agents.py`, `docs/METRICS.md` |
| #4 | Policy-фильтр: белый список и SafeExplanationInput | закрыта | `src/agents/policy.py` |
| #5 | Граф агентов LangGraph: Input Guard → Police Agent | закрыта | `src/agents/pipeline.py` |
| #6 | Подключение GigaChat к Explanation Agent | закрыта | `src/agents/explainer.py` |
| #7 | UI: демо-стенд на Streamlit | открыта | основной интерфейс — веб (`frontend/`, `server.py`); Streamlit-демо — `app/main.py` |
| #8 | Red team: набор атак 40+ и отчёт | закрыта | `red_team/attacks.json`, `red_team/REPORT.md` |
| #9 | Пользовательское тестирование на 5–10 людях | открыта | инструменты готовы (`docs/USER_TESTING.md`), сессии не проведены |
| #10 | Презентация экватора по шаблону | закрыта | — |
| #11 | Репетиция демо и офлайн-режим | открыта | офлайн-режим: `docs/DEMO_SCRIPT.md` § «План Б» |
| #12 | README: описание, архитектура, запуск | открыта | `README.md` |
