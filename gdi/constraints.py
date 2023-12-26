"""Hard business constraints that apply regardless of the model's score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass
class Constraint:
    """`check(inputs)` returns True when the constraint is satisfied.

    on_fail is "decline" (the decision cannot be approved) or "review"
    (a human must look at it).
    """

    name: str
    check: Callable[[dict], bool]
    message: str
    on_fail: str = "review"

    def __post_init__(self) -> None:
        if self.on_fail not in {"decline", "review"}:
            raise ValueError("on_fail must be 'decline' or 'review'")

    def evaluate(self, inputs: dict) -> bool:
        try:
            return bool(self.check(inputs))
        except Exception:
            return False  # an unevaluable constraint counts as failed
