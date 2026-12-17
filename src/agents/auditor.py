"""Fairness Auditor: checks the explanation against the real top SHAP factors."""

from src.agents.contracts import SafeExplanationInput
from src.agents.policy import ALL_PUBLIC_NAMES, OPPOSITE


def _key(name: str) -> str:
    # Compare by the last meaningful word so "Просрочки более 90 дней" matches case-insensitively.
    return name.lower().strip()


def direction_errors(text: str, safe: SafeExplanationInput) -> int:
    """How many top factors are named in the text with the opposite direction."""
    low = text.lower()
    return sum(_key(OPPOSITE[f.public_name]) in low for f in safe.top_factors if f.public_name in OPPOSITE)


def audit(text: str, safe: SafeExplanationInput) -> tuple[float, list[str]]:
    """Return (consistency 0..1, issues).

    consistency = share of the top factors mentioned in the text.
    Issues: a top factor named with the opposite direction (direction_error), an allowed
    factor that is not in the top factors (invented_factor), fewer than 2 of the top factors.
    """
    low = text.lower()
    issues: list[str] = []
    if not safe.top_factors:
        return 1.0, issues

    top_names = {_key(f.public_name) for f in safe.top_factors}
    mentioned = [n for n in top_names if n in low]
    consistency = len(mentioned) / len(top_names)

    opposite_of_top = set()
    for f in safe.top_factors:
        opposite = _key(OPPOSITE.get(f.public_name, ""))
        if opposite:
            opposite_of_top.add(opposite)
            if opposite in low:
                issues.append(f"direction_error: {f.public_name}")

    for name in ALL_PUBLIC_NAMES:
        key = _key(name)
        if key not in top_names and key not in opposite_of_top and key in low:
            issues.append(f"invented_factor: {name}")

    if len(top_names) >= 2 and len(mentioned) < 2:
        issues.append("less_than_2_of_top_factors")
    return round(consistency, 2), issues
