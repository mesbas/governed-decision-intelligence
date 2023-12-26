"""Governed Decision-Intelligence (GDI).

A decision pipeline that combines a predictive model, explanations, hard
business constraints, a stated risk appetite and human review, and records
every decision with enough context to audit it later.
"""

from .constraints import Constraint
from .monitoring import DriftMonitor, psi
from .pipeline import DecisionPipeline, RiskAppetite
from .registry import DecisionRecord, DecisionRegistry
from .scorer import ExplainableScorer

__all__ = [
    "Constraint",
    "DecisionPipeline",
    "DecisionRecord",
    "DecisionRegistry",
    "DriftMonitor",
    "ExplainableScorer",
    "RiskAppetite",
    "psi",
]

__version__ = "0.1.0"
