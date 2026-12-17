import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Check the GigaChat key and run the complete safe pipeline."""

from src.agents import explainer
from src.agents.pipeline import default_scorer, run_pipeline
from scripts.demo_agents import RISKY


if __name__ == "__main__":
    if not explainer.gigachat_available():
        raise SystemExit("GigaChat не настроен: заполните GIGACHAT_CREDENTIALS в .env (см. .env.example).")
    scorer, mode = default_scorer()
    r = run_pipeline(RISKY, "Почему мне отказали?", scorer=scorer)
    print(f"Скоринг: {mode} | режим объяснения: {r.mode} | согласованность: {r.consistency:.0%} | утечки: {r.leaked_features}")
    print(r.message)
    if r.mode != "gigachat":
        print("\nВнимание: ответ GigaChat не прошёл проверку или запрос не удался, показан шаблон.")
