"""Synthetic B2B trade-credit data: should a customer get net-60 payment terms?"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["years_as_customer", "avg_days_late", "open_balance_ratio", "log_revenue_musd", "industry_risk"]


def generate_customers(n: int = 4000, seed: int = 7, days_late_shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    years = rng.gamma(2.0, 2.5, n).clip(0, 30)
    days_late = (rng.gamma(1.5, 6.0, n) + days_late_shift).clip(0, 120)
    open_ratio = rng.beta(2, 5, n)
    revenue = rng.lognormal(1.5, 1.0, n)  # $M annual revenue
    industry = rng.beta(2, 4, n)
    requested = (revenue * rng.uniform(0.01, 0.05, n) * 1e6).round(-3)

    logit = (
        -2.2
        - 0.12 * years
        + 0.07 * days_late
        + 2.0 * open_ratio
        - 0.35 * np.log(revenue)
        + 2.2 * industry
        + rng.normal(0, 0.6, n)
    )
    bad = rng.random(n) < 1 / (1 + np.exp(-logit))

    return pd.DataFrame(
        {
            "customer_id": [f"cust-{i:05d}" for i in range(n)],
            "years_as_customer": years.round(1),
            "avg_days_late": days_late.round(1),
            "open_balance_ratio": open_ratio.round(3),
            "log_revenue_musd": np.log(revenue).round(3),
            "industry_risk": industry.round(3),
            "requested_credit_usd": requested,
            "sanctioned": rng.random(n) < 0.003,
            "paid_late_90": bad.astype(int),
        }
    )
