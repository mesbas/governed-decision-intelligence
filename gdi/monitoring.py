"""Post-deployment monitoring: input drift (PSI) and realized outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate, >0.25 major shift."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


class DriftMonitor:
    def __init__(self, reference: pd.DataFrame, features: list[str], threshold: float = 0.25):
        self.reference = reference[features].copy()
        self.features = list(features)
        self.threshold = threshold

    def check(self, current: pd.DataFrame) -> pd.DataFrame:
        rows = [
            {"feature": f, "psi": psi(self.reference[f], current[f])}
            for f in self.features
        ]
        out = pd.DataFrame(rows)
        out["drifted"] = out["psi"] > self.threshold
        return out.sort_values("psi", ascending=False).reset_index(drop=True)
