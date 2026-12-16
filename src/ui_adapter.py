"""Boundary between the web UI and the agent pipeline.

Every value the browser gets (decision, reasons, consistency, leakage, blocked,
trace) comes from run_pipeline(): there is no separate safety filter, LLM call
or hard-coded metric here.
"""

from __future__ import annotations

import threading
from typing import Any, Optional

from src.agents.contracts import FinalResponse
from src.agents.pipeline import default_scorer, run_pipeline

DIRECTION_TEXT = {
    "increases_risk": "Этот фактор повысил риск по заявке.",
    "decreases_risk": "Этот фактор снизил риск по заявке.",
}


class _Stats:
    """Counted from pipeline results since the server started: questions checked and blocked,
    responses sent to review because of probing."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.checked = 0
        self.blocked = 0
        self.probing = 0

    def add(self, response: FinalResponse, question: bool) -> dict[str, int]:
        with self._lock:
            self.checked += int(question)
            self.blocked += int(question and response.blocked)
            self.probing += int(response.probing_detected)
            return {"checked": self.checked, "blocked": self.blocked, "probing": self.probing}


STATS = _Stats()


def _public(response: FinalResponse) -> dict[str, Any]:
    _, scorer_mode = default_scorer()
    return {
        "decision": response.decision,
        "reasons": [
            {
                "public_name": f.public_name,
                "direction": f.direction,
                "description": DIRECTION_TEXT[f.direction],
            }
            for f in response.factors
        ],
        "consistency": response.consistency,
        "leakage": response.leaked_features,
        "mode": response.mode,
        "scorer": scorer_mode,
        "trace": [step.model_dump() for step in response.trace],
        "tokens": response.tokens.model_dump() if response.tokens else None,
        "probing": response.probing_detected,
    }


def score(application: dict[str, Any], client_id: Optional[str] = None) -> dict[str, Any]:
    """POST /api/score: decision, public reasons and the client explanation."""
    response = run_pipeline(application, "", client_id=client_id)
    return {**_public(response), "explanation": response.message, "stats": STATS.add(response, question=False)}


def ask(application: dict[str, Any], question: str, client_id: Optional[str] = None) -> dict[str, Any]:
    """POST /api/ask: answer a client question about the same application."""
    response = run_pipeline(application, question, client_id=client_id)
    return {
        **_public(response),
        "answer": response.message,
        "blocked": response.blocked,
        "stats": STATS.add(response, question=True),
    }
