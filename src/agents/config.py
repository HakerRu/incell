"""Settings of the agents module that the team may tune without touching the code."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProbingConfig:
    """Thresholds of probing detection in the Police Agent (see docs/SPEC_agents.md).

    A client is probing the model if, inside one time window, it sends
    more than max_applications different applications, or more than
    near_duplicate_limit applications that differ from an earlier one in
    exactly one field. Repeating the same application (asking several
    questions about it) never counts.
    """

    window_seconds: float = 600.0
    max_applications: int = 5
    near_duplicate_limit: int = 2


PROBING = ProbingConfig()
