import os

import pytest

# Tests run offline in template mode: an empty value is not overridden by .env (load_dotenv keeps existing vars).
if not os.getenv("RUN_GIGACHAT_TESTS"):
    os.environ["GIGACHAT_CREDENTIALS"] = ""


@pytest.fixture(autouse=True)
def _reset_probing_detector():
    """The probing detector keeps per-client history in memory: start every test clean."""
    from src.agents import probing

    probing.DETECTOR.reset()
    yield
    probing.DETECTOR.reset()


@pytest.fixture(autouse=True)
def _reset_gigachat_cooldown():
    """After a GigaChat error the explainer skips it for a while: start every test with it available."""
    from src.agents import explainer

    explainer.reset_llm_cooldown()
    yield
    explainer.reset_llm_cooldown()
