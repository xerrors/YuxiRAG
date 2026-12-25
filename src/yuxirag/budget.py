"""Shared Explore/GroupRank budget from original raw passage PPR mass."""

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from typing import Any

SHARED_BUDGET_VERSION = "raw-maxppr-nc-percent-halfup-v1"
DecimalInput = str | int | float | Decimal


def shared_maxppr_budget_details(
    raw_initial_max_ppr: DecimalInput,
    passage_count: int,
    *,
    a: DecimalInput = "0.003",
    b: DecimalInput = "0.000002",
    r_min: DecimalInput = "0.001",
    r_max: DecimalInput = "0.002",
) -> dict[str, Any]:
    """Clip the fraction, multiply by NC, then HALFUP; never clip absolute D."""
    if type(passage_count) is not int or passage_count <= 0:
        raise ValueError("passage_count must be a positive integer")
    if isinstance(raw_initial_max_ppr, bool):
        raise ValueError("Raw PPR mass must be numeric, not boolean")
    try:
        with localcontext() as context:
            context.prec = 28
            mass, intercept, slope, lower, upper = (Decimal(str(value)) for value in (raw_initial_max_ppr, a, b, r_min, r_max))
            if not all(value.is_finite() for value in (mass, intercept, slope, lower, upper)):
                raise ValueError("Budget inputs must be finite")
            if not (0 <= mass <= 1 and intercept >= 0 and slope >= 0 and 0 < lower <= upper <= 1):
                raise ValueError("Invalid raw mass or fractional budget parameters")
            signal = passage_count * mass
            fraction = min(upper, max(lower, intercept - slope * signal))
            budget = int((passage_count * fraction).to_integral_value(rounding=ROUND_HALF_UP))
            return {
                "version": SHARED_BUDGET_VERSION,
                "raw_initial_max_ppr": str(mass),
                "NC": passage_count,
                "S": str(signal),
                "fraction": str(fraction),
                "D": budget,
                "parameters": {
                    "a": str(intercept),
                    "b": str(slope),
                    "r_min": str(lower),
                    "r_max": str(upper),
                },
            }
    except InvalidOperation as error:
        raise ValueError("Invalid decimal budget parameter") from error


def shared_maxppr_budget(
    raw_initial_max_ppr: DecimalInput,
    passage_count: int,
    *,
    a: DecimalInput = "0.003",
    b: DecimalInput = "0.000002",
    r_min: DecimalInput = "0.001",
    r_max: DecimalInput = "0.002",
) -> int:
    """Integer view of the same traced shared budget calculation."""
    return shared_maxppr_budget_details(raw_initial_max_ppr, passage_count, a=a, b=b, r_min=r_min, r_max=r_max)["D"]
