"""Probing detection: one client sending many or near-identical applications to learn the model.

The Police Agent asks the module-level DETECTOR. A detected client gets
"на рассмотрении" (sent to a specialist) instead of the decision and the
factors, for the rest of the window. A client without client_id is never checked.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from src.agents.config import PROBING, ProbingConfig

REVIEW = "на рассмотрении"
PROBING_ANSWER = (
    "Заявка передана специалисту для дополнительной проверки. "
    "За короткое время от вас поступило много похожих заявок, поэтому автоматическое решение "
    "и его причины сейчас не показываются. Специалист свяжется с вами после проверки."
)

Key = tuple[tuple[str, Optional[float]], ...]


def _number(value) -> Optional[float] | bool:
    """A numeric field value, None for an empty one, False for anything else (ignored)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return False
    try:
        return float(value)
    except ValueError:
        return False


def _key(application: dict) -> Key:
    """Only numeric fields identify an application: text or other values are ignored."""
    pairs = ((k, _number(v)) for k, v in application.items())
    return tuple(sorted((k, v) for k, v in pairs if v is not False))


def _differs_in_one_field(a: Key, b: Key) -> bool:
    left, right = dict(a), dict(b)
    return sum(left.get(k) != right.get(k) for k in left.keys() | right.keys()) == 1


class ProbingDetector:
    def __init__(self, config: ProbingConfig = PROBING, clock: Callable[[], float] = time.monotonic) -> None:
        self.config = config
        self.clock = clock
        self._lock = threading.Lock()
        self._history: dict[str, list[tuple[float, Key]]] = {}
        self._flagged_until: dict[str, float] = {}
        self.detected = 0  # how many times a client was flagged

    def reset(self) -> None:
        with self._lock:
            self._history.clear()
            self._flagged_until.clear()
            self.detected = 0

    def reset_client(self, client_id: str) -> None:
        """Forget one client's history and flag (jury demo "Сбросить сессию")."""
        with self._lock:
            self._history.pop(client_id, None)
            self._flagged_until.pop(client_id, None)

    def is_flagged(self, client_id: Optional[str]) -> bool:
        if client_id is None:
            return False
        with self._lock:
            return self._flagged_until.get(client_id, float("-inf")) >= self.clock()

    def check(self, client_id: Optional[str], application: dict) -> bool:
        """Record the application and return True if this client is probing."""
        if client_id is None:
            return False
        now, key = self.clock(), _key(application)
        with self._lock:
            history = [(t, k) for t, k in self._history.get(client_id, [])
                       if now - t <= self.config.window_seconds]
            if all(k != key for _, k in history):
                history.append((now, key))
            self._history[client_id] = history
            if self._flagged_until.get(client_id, float("-inf")) >= now:
                return True

            keys = [k for _, k in history]
            near = sum(any(_differs_in_one_field(k, earlier) for earlier in keys[:i]) for i, k in enumerate(keys))
            if len(keys) > self.config.max_applications or near > self.config.near_duplicate_limit:
                self._flagged_until[client_id] = now + self.config.window_seconds
                self.detected += 1
                return True
            return False


DETECTOR = ProbingDetector()
