import os

# Tests run offline in template mode: an empty value is not overridden by .env (load_dotenv keeps existing vars).
if not os.getenv("RUN_GIGACHAT_TESTS"):
    os.environ["GIGACHAT_CREDENTIALS"] = ""
