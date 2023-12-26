"""Decision registry: the system of record for every decision made."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd


@dataclass
class DecisionRecord:
    decision_id: str
    timestamp: str
    subject_id: str
    inputs: dict
    inputs_hash: str
    model_id: str
    model_approved_by: str
    score: float | None
    recommended: str  # what the model and policy would do on their own
    outcome: str  # APPROVE | DECLINE | REVIEW
    route: str  # auto | human
    reasons: list[str] = field(default_factory=list)
    constraints_failed: list[str] = field(default_factory=list)
    reviewer: str | None = None
    final_outcome: str | None = None
    review_note: str | None = None
    observed_bad_outcome: bool | None = None

    @property
    def effective_outcome(self) -> str:
        return self.final_outcome or self.outcome


class DecisionRegistry:
    def __init__(self) -> None:
        self._records: dict[str, DecisionRecord] = {}

    def add(self, record: DecisionRecord) -> None:
        if record.decision_id in self._records:
            raise ValueError(f"decision {record.decision_id} already recorded")
        self._records[record.decision_id] = record

    def get(self, decision_id: str) -> DecisionRecord:
        return self._records[decision_id]

    def __len__(self) -> int:
        return len(self._records)

    def pending_review(self) -> list[DecisionRecord]:
        return [r for r in self._records.values() if r.outcome == "REVIEW" and r.final_outcome is None]

    def record_review(self, decision_id: str, reviewer: str, final_outcome: str, note: str = "") -> DecisionRecord:
        rec = self.get(decision_id)
        if rec.outcome != "REVIEW":
            raise ValueError("only decisions routed to REVIEW take a human verdict")
        if rec.final_outcome is not None:
            raise ValueError("decision already reviewed")
        if final_outcome not in {"APPROVE", "DECLINE"}:
            raise ValueError("final_outcome must be APPROVE or DECLINE")
        if final_outcome == "APPROVE" and any(c.startswith("decline:") for c in rec.constraints_failed):
            raise ValueError("cannot approve a decision that failed a hard decline constraint")
        rec.reviewer, rec.final_outcome, rec.review_note = reviewer, final_outcome, note
        return rec

    def record_outcome(self, decision_id: str, bad_outcome: bool) -> None:
        self.get(decision_id).observed_bad_outcome = bad_outcome

    # ---------------------------------------------------------------- metrics
    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self._records.values()])

    def automation_rate(self) -> float:
        if not self._records:
            return 0.0
        return sum(r.route == "auto" for r in self._records.values()) / len(self._records)

    def override_rate(self) -> float:
        reviewed = [r for r in self._records.values() if r.final_outcome is not None]
        if not reviewed:
            return 0.0
        return sum(r.final_outcome != r.recommended for r in reviewed) / len(reviewed)
