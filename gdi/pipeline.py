"""Decision pipeline: score -> explain -> constrain -> route -> record."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .constraints import Constraint
from .registry import DecisionRecord, DecisionRegistry
from .scorer import ExplainableScorer


@dataclass
class RiskAppetite:
    """The organization's stated tolerance, expressed as score thresholds.

    approve_below:  scores under this are approved automatically
    decline_above:  scores over this are declined; automatically only if
                    auto_decline is True, otherwise routed to a human
    max_auto_exposure / exposure_field: approvals above this exposure always
                    go to a human, whatever the score
    """

    approve_below: float = 0.15
    decline_above: float = 0.45
    auto_decline: bool = False
    max_auto_exposure: float | None = None
    exposure_field: str | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.approve_below <= self.decline_above <= 1:
            raise ValueError("need 0 <= approve_below <= decline_above <= 1")


@dataclass
class DecisionPipeline:
    scorer: ExplainableScorer
    appetite: RiskAppetite = field(default_factory=RiskAppetite)
    constraints: list[Constraint] = field(default_factory=list)
    registry: DecisionRegistry = field(default_factory=DecisionRegistry)

    def decide(self, subject_id: str, inputs: dict) -> DecisionRecord:
        if self.scorer.approved_by is None:
            raise RuntimeError(f"model {self.scorer.model_id} has not been approved for use")

        reasons: list[str] = []
        score: float | None
        try:
            score = self.scorer.score(inputs)
            for c in self.scorer.explain(inputs):
                reasons.append(f"{c.feature}={c.value:g} {c.direction} ({c.contribution:+.2f})")
        except (KeyError, ValueError, TypeError) as exc:
            score = None
            reasons.append(f"could not score: missing or invalid input ({exc})")

        failed = [c for c in self.constraints if not c.evaluate(inputs)]
        failed_tags = [f"{c.on_fail}:{c.name}" for c in failed]
        reasons.extend(f"constraint '{c.name}': {c.message}" for c in failed)

        recommended, outcome, route = self._route(score, failed, inputs)

        record = DecisionRecord(
            decision_id=uuid.uuid4().hex[:12],
            timestamp=datetime.now(timezone.utc).isoformat(),
            subject_id=subject_id,
            inputs=dict(inputs),
            inputs_hash=hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest(),
            model_id=self.scorer.model_id,
            model_approved_by=self.scorer.approved_by,
            score=score,
            recommended=recommended,
            outcome=outcome,
            route=route,
            reasons=reasons,
            constraints_failed=failed_tags,
        )
        self.registry.add(record)
        return record

    def _route(self, score: float | None, failed: list[Constraint], inputs: dict) -> tuple[str, str, str]:
        a = self.appetite
        if any(c.on_fail == "decline" for c in failed):
            return "DECLINE", "DECLINE", "auto"
        if score is None:
            return "REVIEW", "REVIEW", "human"

        midpoint = (a.approve_below + a.decline_above) / 2
        recommended = "APPROVE" if score < midpoint else "DECLINE"

        if failed:  # only review-type failures remain
            return recommended, "REVIEW", "human"
        if score < a.approve_below:
            exposure = inputs.get(a.exposure_field) if a.exposure_field else None
            if a.max_auto_exposure is not None and exposure is not None and exposure > a.max_auto_exposure:
                return "APPROVE", "REVIEW", "human"
            return "APPROVE", "APPROVE", "auto"
        if score > a.decline_above:
            return ("DECLINE", "DECLINE", "auto") if a.auto_decline else ("DECLINE", "REVIEW", "human")
        return recommended, "REVIEW", "human"
