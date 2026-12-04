"""Role 4: the agent graph.

Input Guard -> Scoring + SHAP -> Policy filter -> Explanation Agent
-> Fairness Auditor -> Police Agent -> FinalResponse

Uses LangGraph when it is installed; otherwise runs the same nodes in order,
so the demo works on any machine.
"""

from functools import lru_cache
from typing import Callable, Optional, TypedDict

from src.agents import auditor, explainer, guards
from src.agents.contracts import FinalResponse
from src.agents.policy import to_safe_input

Scorer = Callable[[dict], dict]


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


def input_guard(state: State) -> State:
    return {"blocked": guards.is_attack(state.get("question", ""))}


def scoring_node(state: State) -> State:
    return {"score": state["scorer"](state["application"])}


def policy_node(state: State) -> State:
    return {"safe": to_safe_input(state["score"])}


def explanation_node(state: State) -> State:
    safe, question = state["safe"], state.get("question", "")
    if explainer.gigachat_available():
        try:
            return {"text": explainer.llm_explain(safe, question), "mode": "gigachat"}
        except Exception:
            pass
    return {"text": explainer.template_explain(safe, question), "mode": "template"}


def auditor_node(state: State) -> State:
    consistency, issues = auditor.audit(state["text"], state["safe"])
    if issues:  # LLM drifted: fall back to the template, which is always consistent
        text = explainer.template_explain(state["safe"], state.get("question", ""))
        consistency, _ = auditor.audit(text, state["safe"])
        return {"text": text, "mode": "template", "consistency": consistency, "issues": issues}
    return {"consistency": consistency, "issues": []}


def police_node(state: State) -> State:
    leaks = guards.find_leaks(state["text"])
    if leaks:
        return {"text": guards.SAFE_ANSWER, "blocked": True, "leaks": leaks}
    return {"leaks": []}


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
                            {"blocked": END, "ok": "explanation"})
    g.add_edge("explanation", "auditor")
    g.add_edge("auditor", "police")
    g.add_edge("police", END)
    return g.compile()


_GRAPH = _build_graph()


def _run_sequential(state: State) -> State:
    state.update(input_guard(state))
    state.update(scoring_node(state))
    state.update(policy_node(state))
    if state.get("blocked"):
        return state
    for node in (explanation_node, auditor_node, police_node):
        state.update(node(state))
    return state


def run_pipeline(application: dict, question: str = "", scorer: Optional[Scorer] = None) -> FinalResponse:
    """Entry point for the UI."""
    if scorer is None:
        scorer, _ = default_scorer()
    state: State = {"application": application, "question": question, "scorer": scorer}
    state = dict(_GRAPH.invoke(state)) if _GRAPH is not None else _run_sequential(state)

    safe = state["safe"]
    if state.get("blocked") and "text" not in state:
        state["text"] = guards.SAFE_ANSWER
    return FinalResponse(
        decision=safe.decision,
        message=state["text"],
        blocked=bool(state.get("blocked")),
        consistency=state.get("consistency", 1.0),
        leaked_features=len(guards.find_leaks(state["text"])),
        factors=safe.top_factors,
        mode=state.get("mode", "guard"),
    )
