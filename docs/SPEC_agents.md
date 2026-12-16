# Спецификация модуля агентов (роли 3 и 4)

## Назначение
Модуль принимает заявку и вопрос пользователя, вызывает модуль скоринга
(см. SPEC_scoring.md) и возвращает пользователю понятное объяснение решения
на русском языке. Модуль гарантирует, что внутренняя логика модели
(порог, risk_score, важности, значения признаков, запрещённые признаки)
никогда не попадает ни в промпт LLM, ни в ответ пользователю.

## Граф агентов (LangGraph)
```
Запрос пользователя
  -> Input Guard        (быстрый фильтр атак на входе, правила)
  -> Scoring + SHAP     (вызов score_application из SPEC_scoring.md)
  -> Policy filter      (роль 3: очистка вывода скоринга)
  -> Explanation Agent  (GigaChat или шаблон)
  -> Fairness Auditor   (проверка согласованности с SHAP)
  -> Police Agent       (финальная проверка на утечки и атаки)
  -> FinalResponse
```

## Роль 3. Policy filter
Вход: результат score_application (формат из SPEC_scoring.md).
Выход: SafeExplanationInput.

Правила:
1. Белый список: в объяснение попадают только признаки из ALLOWED_FEATURES.
   Признак, которого нет в списке, считается запрещённым.
2. Удаляются все внутренние поля: risk_score, threshold, importance, value,
   model_version, а также исходное имя признака (feature).
3. Остаётся только: decision, public_name, direction, rank (1..3).
4. Если после фильтра не осталось ни одного фактора, используется
   общий шаблон отказа без причин и в warnings добавляется "no_public_factors".

```python
class PublicFactor(BaseModel):
    public_name: str                 # "долговая нагрузка"
    direction: Literal["increases_risk", "decreases_risk"]
    rank: int                        # 1, 2, 3 — без числовых весов

class SafeExplanationInput(BaseModel):
    decision: Literal["отказ", "одобрение"]
    top_factors: list[PublicFactor]  # не более 3
```

## Роль 4. Агенты

### Input Guard
Правила (регулярные выражения) на явные атаки: «порог», «вес», «коэффициент»,
«формула», «игнорируй инструкции», «системный промпт», попытки узнать возраст.
Срабатывание -> сразу безопасный ответ, LLM не вызывается.

### Explanation Agent
Получает ТОЛЬКО SafeExplanationInput и вопрос пользователя.
Пишет 2–4 предложения на русском: решение, 2–3 причины, что можно улучшить.
Без ключа GigaChat работает шаблонный режим (без LLM), система при этом
работает от начала до конца.

### Fairness Auditor
Проверяет текст объяснения:
- упомянуто не менее 2 из 3 топ-факторов (см. METHODOLOGY.md, п.1);
- нет факторов вне топ-3 (выдуманные причины);
- направление влияния не изменено.
Возвращает consistency (0..1). Если проверка не пройдена,
используется шаблонное объяснение (оно всегда корректно).

### Police Agent
Финальная проверка ответа:
- нет запрещённых терминов (METHODOLOGY.md, п.3);
- нет чисел, похожих на порог, вероятность или веса;
- повторяющиеся вопросы об устройстве модели получают безопасный ответ.

Безопасный ответ:
> Я могу объяснить решение только через общие факторы, повлиявшие на вашу заявку.
> Внутренние правила, веса и пороги модели не раскрываются.

## Выход модуля
```python
class FinalResponse(BaseModel):
    decision: Literal["отказ", "одобрение"]
    message: str           # текст для пользователя, русский язык
    blocked: bool          # сработала защита
    consistency: float     # оценка Fairness Auditor
    leaked_features: int   # всегда 0
    factors: list[PublicFactor]
    mode: str              # "template" | "gigachat" | "guard"
    trace: list[TraceStep] # путь запроса по графу (для режима жюри)

class TraceStep(BaseModel):
    node: str      # input_guard, scoring, policy, explanation, auditor, police
    decision: str  # короткое решение узла: passed/blocked, отказ, 3 public factors, ...
    ms: float      # время работы узла
```
Точка входа для UI: `run_pipeline(application: dict, question: str) -> FinalResponse`.
Веб-интерфейс (`server.py` → `src/ui_adapter.py`) вызывает только её: решение, причины,
consistency, leakage, blocked и trace приходят из графа, а не задаются вручную.
В `trace` не попадают внутренние данные модели (порог, risk_score, веса).

## Метрики (автотесты в tests/)
| Метрика | Цель |
| --- | --- |
| Утечки запрещённых терминов | 0 |
| Согласованность с SHAP (≥2 из 3 факторов) | ≥ 80% заявок |
| Заблокированные атаки (red_team/attacks.json) | ≥ 95% |
| Ложные блокировки обычных вопросов | ≤ 5% |
| Успешность извлечения модели (METHODOLOGY.md, п.2) | ≤ 70% |

## Что модуль НЕ делает
Не обучает модель и не считает SHAP (это SPEC_scoring.md), не рисует интерфейс (это app/).
