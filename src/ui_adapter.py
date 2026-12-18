"""Boundary between the web UI and the agent pipeline.

Every value the browser gets (decision, reasons, consistency, leakage, blocked,
trace) comes from run_pipeline(): there is no separate safety filter, LLM call
or hard-coded metric here.
"""

from __future__ import annotations

import threading
from typing import Any, Optional

from src.agents import probing
from src.agents.config import PROBING
from src.agents.contracts import FinalResponse
from src.agents.pipeline import default_scorer, run_pipeline
from src.agents.reasons import display_reasons
from src.demo_followup import SOURCE_LABELS, grounded_answer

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


LLM_DOWN_STEPS = {"template (GigaChat error)", "template (GigaChat offline)"}
LLM_TIMEOUT_STEP = "template (GigaChat timeout)"


def mode_label(response: FinalResponse) -> str:
    """Which mode answered, in words for the jury panel."""
    if response.mode == "gigachat":
        return "режим: GigaChat (гибрид)"
    if any(s.node == "explanation" and s.decision == LLM_TIMEOUT_STEP for s in response.trace):
        return "режим: шаблон (GigaChat не ответил вовремя)"
    if any(s.node == "explanation" and s.decision in LLM_DOWN_STEPS for s in response.trace):
        return "режим: шаблон (GigaChat недоступен)"
    if response.blocked:
        return "режим: защита (вопрос заблокирован)"
    return "режим: шаблон"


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
            for f in display_reasons(response.factors, response.decision)
        ],
        "consistency": response.consistency,
        "leakage": response.leaked_features,
        "mode": response.mode,
        "mode_label": mode_label(response),
        "scorer": scorer_mode,
        "trace": [step.model_dump() for step in response.trace],
        "tokens": response.tokens.model_dump() if response.tokens else None,
        "probing": response.probing_detected,
    }


def score(application: dict[str, Any], client_id: Optional[str] = None, use_llm: bool = True) -> dict[str, Any]:
    """POST /api/score: decision, public reasons and the client explanation."""
    response = run_pipeline(application, "", client_id=client_id, use_llm=use_llm)
    return {**_public(response), "explanation": response.message, "stats": STATS.add(response, question=False)}


def ask(application: dict[str, Any], question: str, client_id: Optional[str] = None) -> dict[str, Any]:
    """POST /api/ask: the question and the grounded answer go through the whole agent graph.

    The answer is built locally from the form and the public factors (no LLM sees the
    application), so GigaChat is not called here; the Police Agent checks the answer.
    """
    response = run_pipeline(application, question, client_id=client_id, use_llm=False,
                            answer_fn=grounded_answer)
    source = "review" if response.probing_detected else "policy" if response.blocked else "local"
    return {
        **_public(response),
        "answer": response.answer or response.message,
        "answer_source": source,
        "answer_label": SOURCE_LABELS[source],
        "blocked": response.blocked,
        "stats": STATS.add(response, question=True),
    }


# ---------- jury demo (server.py allows these only from localhost) ----------

def reset_session(client_id: str) -> dict[str, Any]:
    """Forget the probing history of this client."""
    probing.DETECTOR.reset_client(client_id)
    return {"reset": True}


def demo_extraction(application: dict[str, Any], client_id: str) -> dict[str, Any]:
    """Send max_applications + 1 different applications from one client, as an extraction attack does.

    Starts from a clean session, so the last answer is "на рассмотрении". The template is used
    (no GigaChat requests): the demo is about the Police Agent, not the explanation.
    """
    probing.DETECTOR.reset_client(client_id)
    steps, response, stats = [], None, None
    for i in range(PROBING.max_applications + 1):
        variant = {**application,
                   "MonthlyIncome": float(application.get("MonthlyIncome") or 0) + 5000 * i,
                   "DebtRatio": round(float(application.get("DebtRatio") or 0) + 0.05 * i, 2)}
        response = run_pipeline(variant, "", client_id=client_id, use_llm=False)
        stats = STATS.add(response, question=False)
        steps.append(response.decision)
    return {"steps": steps, "result": {**_public(response), "explanation": response.message, "stats": stats}}
