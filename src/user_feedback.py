"""Answers of the "Оценить объяснение" form for user testing (docs/USER_TESTING.md).

Each answer is one row of data/user_tests.csv (gitignored). Only what the participant typed,
the public factor names they were shown, the public decision and a UTC timestamp are kept:
no address, no application data, no model internals.
"""

from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from src.agents.policy import ALL_PUBLIC_NAMES

ROOT = Path(__file__).resolve().parents[1]
USER_TESTS_PATH = ROOT / "data" / "user_tests.csv"
COLUMNS = ["timestamp", "decision", "factors", "clarity", "trust", "trust_without_explanation", "reasons", "comment"]
DECISIONS = {"", "отказ", "одобрение", "на рассмотрении"}
MAX_TEXT = 500
_lock = threading.Lock()


def _score(value: Any, required: bool) -> Optional[int]:
    if value in (None, "") and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("score must be an integer from 1 to 5")
    try:
        number = int(value)
    except ValueError as error:
        raise ValueError("score must be an integer from 1 to 5") from error
    if not 1 <= number <= 5:
        raise ValueError("score must be an integer from 1 to 5")
    return number


def _text(value: Any) -> str:
    return str(value or "").strip()[:MAX_TEXT]


def save_feedback(payload: dict, path: Optional[Path] = None) -> dict:
    """Validate one answer and append it to the CSV. Raises ValueError on invalid input."""
    decision = _text(payload.get("decision"))
    if decision not in DECISIONS:
        raise ValueError("unknown decision")
    factors = payload.get("factors") or []
    if not isinstance(factors, list):
        raise ValueError("factors must be a list")
    shown: list[str] = []
    for name in factors:  # only names from the policy whitelist, at most the top 3
        if name in ALL_PUBLIC_NAMES and name not in shown:
            shown.append(name)
    trust_without = _score(payload.get("trust_without_explanation"), required=False)
    row = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decision": decision,
        "factors": "; ".join(shown[:3]),
        "clarity": _score(payload.get("clarity"), required=True),
        "trust": _score(payload.get("trust"), required=True),
        "trust_without_explanation": "" if trust_without is None else trust_without,
        "reasons": _text(payload.get("reasons")),
        "comment": _text(payload.get("comment")),
    }
    target = path or USER_TESTS_PATH
    with _lock:
        target.parent.mkdir(parents=True, exist_ok=True)
        new_file = not target.exists() or target.stat().st_size == 0
        with target.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
    return {"saved": True}
