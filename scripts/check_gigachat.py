"""Local GigaChat smoke test: python3 scripts/check_gigachat.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.gigachat_adapter import available, explain


if __name__ == "__main__":
    if not available():
        raise SystemExit("GigaChat SDK or GIGACHAT_CREDENTIALS is unavailable")
    answer = explain("Почему мне отказали?", ["высокая долговая нагрузка", "просрочки по платежам"])
    print("GigaChat доступен; ответ получен.")
    print(answer)
