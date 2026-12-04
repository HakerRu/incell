"""Data contracts of the agents module (see docs/SPEC_agents.md)."""

from typing import Literal

from pydantic import BaseModel, Field

Decision = Literal["отказ", "одобрение"]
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


class FinalResponse(BaseModel):
    decision: Decision
    message: str
    blocked: bool = False
    consistency: float = 1.0
    leaked_features: int = 0
    factors: list[PublicFactor] = Field(default_factory=list)
    mode: str = "template"
