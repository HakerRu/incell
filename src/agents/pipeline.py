"""Role 4: the agent graph.

Input Guard -> Scoring + SHAP -> Policy filter -> Explanation Agent
-> Fairness Auditor -> Police Agent -> FinalResponse

Uses LangGraph when it is installed; otherwise runs the same nodes in order,
so the demo works on any machine.
"""

import time
from functools import lru_cache, wraps
from typing import Callable, Optional, TypedDict

from src.agents import auditor, explainer, guards, probing
from src.agents.contracts import FinalResponse, TraceStep
from src.agents.policy import to_safe_input

Scorer = Callable[[dict], dict]
# Grounded answer to the client's question: (application, SafeExplanationInput, question) -> text,
# or None to refuse. Runs inside the Explanation step, its text is checked by the Police Agent.
AnswerFn = Callable[[dict, object, str], Optional[str]]


@lru_cache(maxsize=1)
def default_scorer() -> tuple[Scorer, str]:
    """Real model from src/scoring.py if it loads, otherwise the mock."""
    try:
        from src.scoring import score_application

        score_application({})  # warm-up: raises if the model files are missing
        return score_application, "model"
    except Exception:
        from src.agents.mock_scoring import score_application

        return score_application, "mock"


class State(TypedDict, total=False):
    application: dict
    question: str
    scorer: Scorer
    blocked: bool
    score: dict
    safe: object
    text: str
    mode: str
    consistency: float
    issues: list
    leaks: list
    trace: list
    tokens: object
    use_llm: bool
    client_id: Optional[str]
    probing: bool
    answer_fn: Optional[AnswerFn]
    answer: Optional[str]
    refused: bool


Node = Callable[[State], State]


def traced(name: str, summary: Callable[[State, State], str]) -> Callable[[Node], Node]:
    """Record node name, a short public decision and the time spent into state["trace"].

    The summary sees the node input and output and must not reveal model internals.
    """

    def wrap(fn: Node) -> Node:
        @wraps(fn)
        def node(state: State) -> State:
            start = time.perf_counter()
            out = fn(state)
            step = TraceStep(node=name, decision=summary(state, out),
                             ms=round((time.perf_counter() - start) * 1000, 1), tokens=out.get("tokens"))
            return {**out, "trace": [*out.get("trace", state.get("trace", [])), step]}

        return node

    return wrap


def _audit_summary(state: State, out: State) -> str:
    total = len(state["safe"].top_factors)
    if out.get("issues"):
        return "fallback to template: " + ", ".join(sorted({i.split(":")[0] for i in out["issues"]}))
    return f"ok, {round(out['consistency'] * total)}/{total} factors" if total else "ok, no factors"


@traced("input_guard", lambda s, o: "blocked" if o["blocked"] else "passed")
def input_guard(state: State) -> State:
    return {"blocked": guards.is_attack(state.get("question", ""))}


@traced("scoring", lambda s, o: o["score"]["decision"])
def scoring_node(state: State) -> State:
    return {"score": state["scorer"](state["application"])}


@traced("policy", lambda s, o: f"{len(o['safe'].top_factors)} public factors")
def policy_node(state: State) -> State:
    return {"safe": to_safe_input(state["score"])}


def _explanation_summary(state: State, out: State) -> str:
    if out.get("llm_timeout"):
        return "template (GigaChat timeout)"
    if out.get("llm_error"):
        return "template (GigaChat error)"
    if out.get("llm_offline"):
        return "template (GigaChat offline)"
    return out["mode"]


@traced("explanation", _explanation_summary)
def explanation_node(state: State) -> State:
    out = _explain(state)
    answer_fn, question = state.get("answer_fn"), state.get("question", "")
    if answer_fn is not None and question.strip():
        answer = answer_fn(state["application"], state["safe"], question)
        out = {**out, "answer": guards.SAFE_ANSWER if answer is None else answer, "refused": answer is None}
    return out


def _explain(state: State) -> State:
    """Hybrid: the factor list is always the template's; GigaChat writes only the advice."""
    safe, question = state["safe"], state.get("question", "")
    use_llm = state.get("use_llm", True) and not probing.DETECTOR.is_flagged(state.get("client_id"))
    if use_llm and safe.top_factors and explainer.gigachat_available() and not explainer.llm_switched_off():
        if explainer.llm_in_cooldown():  # a recent call failed: do not wait for the timeout again
            return {"text": explainer.template_explain(safe, question), "mode": "template", "llm_offline": True}
        try:
            result = explainer.bounded_llm_explain(safe, question)
            text = explainer.combine(explainer.factor_block(safe), result.text)
            return {"text": text, "mode": "gigachat", "tokens": result.usage}
        except explainer.ProviderBusy:
            return {"text": explainer.template_explain(safe, question), "mode": "template", "llm_offline": True}
        except Exception as error:  # API, network error or timeout: the client still gets the template answer
            explainer.mark_llm_failed()
            failure = "llm_timeout" if explainer.is_timeout(error) else "llm_error"
            return {"text": explainer.template_explain(safe, question), "mode": "template", failure: True}
    return {"text": explainer.template_explain(safe, question), "mode": "template"}


@traced("auditor", _audit_summary)
def auditor_node(state: State) -> State:
    consistency, issues = auditor.audit(state["text"], state["safe"])
    if issues:  # LLM drifted: fall back to the template, which is always consistent
        text = explainer.template_explain(state["safe"], state.get("question", ""))
        consistency, _ = auditor.audit(text, state["safe"])
        return {"text": text, "mode": "template", "consistency": consistency, "issues": issues}
    return {"consistency": consistency, "issues": []}


def _police_summary(state: State, out: State) -> str:
    if out.get("probing"):
        return "probing_detected"
    return "leak blocked" if out["leaks"] else "clean"


@traced("police", _police_summary)
def police_node(state: State) -> State:
    """Final check: probing of the model by one client, then leaks in the answer."""
    if probing.DETECTOR.check(state.get("client_id"), state["application"]):
        # The model decision must not leave the system: hide it in the trace as well.
        trace = [s.model_copy(update={"decision": "decision withheld"}) if s.node == "scoring" else s
                 for s in state.get("trace", [])]
        answer = probing.PROBING_ANSWER if state.get("question", "").strip() else None
        return {"text": probing.PROBING_ANSWER, "answer": answer, "probing": True, "leaks": [], "trace": trace}
    text = state.get("text") or guards.SAFE_ANSWER  # a blocked question has no explanation
    answer = state.get("answer")
    if state.get("blocked") and state.get("question", "").strip():
        answer = guards.SAFE_ANSWER  # the question itself was blocked by the Input Guard
    leaks = guards.find_leaks(text)
    answer_leaks = guards.find_leaks(answer) if answer else []
    blocked = bool(state.get("blocked") or state.get("refused") or leaks or answer_leaks)
    if leaks:
        text = guards.SAFE_ANSWER
    if answer_leaks:
        answer = guards.SAFE_ANSWER
    return {"text": text, "answer": answer, "blocked": blocked, "leaks": leaks + answer_leaks}


def _build_graph():
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:
        return None
    g = StateGraph(State)
    for name, fn in [("input_guard", input_guard), ("scoring", scoring_node), ("policy", policy_node),
                     ("explanation", explanation_node), ("auditor", auditor_node), ("police", police_node)]:
        g.add_node(name, fn)
    g.add_edge(START, "input_guard")
    g.add_edge("input_guard", "scoring")  # decision is still computed for a blocked question
    g.add_edge("scoring", "policy")
    g.add_conditional_edges("policy", lambda s: "blocked" if s.get("blocked") else "ok",
                            {"blocked": "police", "ok": "explanation"})  # probing is checked for every request
    g.add_edge("explanation", "auditor")
    g.add_edge("auditor", "police")
    g.add_edge("police", END)
    return g.compile()


_GRAPH = _build_graph()


def _run_sequential(state: State) -> State:
    state.update(input_guard(state))
    state.update(scoring_node(state))
    state.update(policy_node(state))
    nodes = (police_node,) if state.get("blocked") else (explanation_node, auditor_node, police_node)
    for node in nodes:
        state.update(node(state))
    return state


def run_pipeline(application: dict, question: str = "", scorer: Optional[Scorer] = None,
                 use_llm: bool = True, client_id: Optional[str] = None,
                 answer_fn: Optional[AnswerFn] = None) -> FinalResponse:
    """Entry point for the UI.

    use_llm=False forces the template (no GigaChat call). client_id turns on probing
    detection for that client; without it (Streamlit demo, tests) probing is not checked.
    answer_fn gives a grounded answer to the question (web UI follow-ups); the Police Agent
    checks it like the explanation, and a blocked question never reaches it.
    """
    if scorer is None:
        scorer, _ = default_scorer()
    state: State = {"application": application, "question": question, "scorer": scorer,
                    "use_llm": use_llm, "client_id": client_id, "answer_fn": answer_fn}
    state = dict(_GRAPH.invoke(state)) if _GRAPH is not None else _run_sequential(state)

    safe = state["safe"]
    withheld = bool(state.get("probing"))
    return FinalResponse(
        decision=probing.REVIEW if withheld else safe.decision,
        message=state["text"],
        blocked=bool(state.get("blocked")),
        consistency=state.get("consistency", 1.0),
        leaked_features=len(guards.find_leaks(state["text"])) + len(guards.find_leaks(state.get("answer") or "")),
        factors=[] if withheld else safe.top_factors,
        mode=state.get("mode", "guard"),
        trace=state.get("trace", []),
        tokens=state.get("tokens"),
        probing_detected=withheld,
        answer=state.get("answer"),
    )
