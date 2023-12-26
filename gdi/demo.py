"""Demo: governed decisions on net-60 trade-credit terms.

Run with:  python -m gdi.demo
"""

from __future__ import annotations

import numpy as np

from .constraints import Constraint
from .data import FEATURES, generate_customers
from .monitoring import DriftMonitor
from .pipeline import DecisionPipeline, RiskAppetite
from .scorer import ExplainableScorer


def build_pipeline(seed: int = 7) -> tuple[DecisionPipeline, "object"]:
    data = generate_customers(seed=seed)
    train, valid = data.iloc[:3000], data.iloc[3000:]
    scorer = ExplainableScorer(FEATURES, name="net60-risk", version="2026.1").fit(train, "paid_late_90", valid)
    scorer.approve("model-risk-committee")
    pipeline = DecisionPipeline(
        scorer,
        appetite=RiskAppetite(
            approve_below=0.18, decline_above=0.40, max_auto_exposure=500_000, exposure_field="requested_credit_usd"
        ),
        constraints=[
            Constraint("sanctions", lambda x: not x["sanctioned"], "customer is on a sanctions list", on_fail="decline"),
            Constraint("tenure", lambda x: x["years_as_customer"] >= 0.5, "less than six months of history"),
        ],
    )
    return pipeline, valid


def main() -> None:
    pipeline, valid = build_pipeline()
    print(f"model {pipeline.scorer.model_id}  validation AUC={pipeline.scorer.validation_auc:.3f}  "
          f"approved by {pipeline.scorer.approved_by}\n")

    rng = np.random.default_rng(1)
    for _, row in valid.iterrows():
        rec = pipeline.decide(row["customer_id"], row.drop(["customer_id", "paid_late_90"]).to_dict())
        pipeline.registry.record_outcome(rec.decision_id, bool(row["paid_late_90"]))

    # Simulated credit analysts work the review queue; they agree with the model ~85% of the time.
    for rec in pipeline.registry.pending_review():
        hard_decline = any(c.startswith("decline:") for c in rec.constraints_failed)
        agree = rng.random() < 0.85 or hard_decline
        final = rec.recommended if agree else ("DECLINE" if rec.recommended == "APPROVE" else "APPROVE")
        pipeline.registry.record_review(rec.decision_id, "analyst-jordan", final)

    df = pipeline.registry.to_frame()
    df["final"] = df["final_outcome"].fillna(df["outcome"])
    print(df.groupby(["outcome", "route"]).size().rename("decisions").to_string(), "\n")
    print(f"automation rate: {pipeline.registry.automation_rate():.1%}")
    print(f"human override rate: {pipeline.registry.override_rate():.1%}")
    approved = df[df["final"] == "APPROVE"]
    print(f"late-payment rate among approved: {approved['observed_bad_outcome'].mean():.1%} "
          f"(portfolio base rate {df['observed_bad_outcome'].mean():.1%})\n")

    example = df[df["route"] == "human"].iloc[0]
    print("example decision routed to a human:")
    print(f"  subject {example['subject_id']}  score={example['score']:.2f}  recommended={example['recommended']}")
    for r in example["reasons"]:
        print(f"   - {r}")

    shifted = generate_customers(n=1000, seed=99, days_late_shift=5)
    print("\ndrift check vs. a later population where customers pay ~5 days later:")
    print(DriftMonitor(valid, FEATURES).check(shifted).to_string(index=False))


if __name__ == "__main__":
    main()
