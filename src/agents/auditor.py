"""Fairness Auditor: checks the explanation against the real top SHAP factors."""

from src.agents.contracts import SafeExplanationInput
from src.agents.policy import ALLOWED_FEATURES


def _key(name: str) -> str:
    # Compare by the last meaningful word so "Просрочки более 90 дней" matches case-insensitively.
    return name.lower().strip()


def audit(text: str, safe: SafeExplanationInput) -> tuple[float, list[str]]:
    """Return (consistency 0..1, issues).

    consistency = share of the top factors mentioned in the text.
    An issue is raised for any allowed factor mentioned that is NOT in the top factors (invented reason).
    """
    low = text.lower()
    issues: list[str] = []
    if not safe.top_factors:
        return 1.0, issues

    top_names = {_key(f.public_name) for f in safe.top_factors}
    mentioned = [n for n in top_names if n in low]
    consistency = len(mentioned) / len(top_names)

    for name in ALLOWED_FEATURES.values():
        if _key(name) not in top_names and _key(name) in low:
            issues.append(f"invented_factor: {name}")

    if len(top_names) >= 2 and len(mentioned) < 2:
        issues.append("less_than_2_of_top_factors")
    return round(consistency, 2), issues
