"""Data contracts of the agents module (see docs/SPEC_agents.md)."""

from typing import Literal, Optional

from pydantic import BaseModel, Field

Decision = Literal["отказ", "одобрение"]  # what the model decides (docs/SPEC_scoring.md)
# What the client is told: the model decision, or "на рассмотрении" when probing was detected.
FinalDecision = Literal["отказ", "одобрение", "на рассмотрении"]
Direction = Literal["increases_risk", "decreases_risk"]


class PublicFactor(BaseModel):
    public_name: str
    direction: Direction
    rank: int = Field(ge=1, le=3)


class SafeExplanationInput(BaseModel):
    """The ONLY data the Explanation Agent is allowed to see."""

    decision: Decision
    top_factors: list[PublicFactor] = Field(max_length=3)
    warnings: list[str] = Field(default_factory=list)


class TokenUsage(BaseModel):
    """Tokens spent on one GigaChat call, as reported by the API."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    precached_prompt_tokens: int = Field(default=0, ge=0)  # prompt tokens served from GigaChat's cache


class TraceStep(BaseModel):
    """One node of the agent graph as shown in the jury panel: no model internals."""

    node: str
    decision: str
    ms: float = Field(ge=0)
    tokens: Optional[TokenUsage] = None  # only for an explanation made by GigaChat


class FinalResponse(BaseModel):
    decision: FinalDecision
    message: str
    blocked: bool = False
    consistency: float = 1.0
    leaked_features: int = 0
    factors: list[PublicFactor] = Field(default_factory=list)
    mode: str = "template"
    trace: list[TraceStep] = Field(default_factory=list)
    tokens: Optional[TokenUsage] = None  # None when no LLM was called (template or guard)
    probing_detected: bool = False
    answer: Optional[str] = None  # grounded answer to the client's question, checked by Police
