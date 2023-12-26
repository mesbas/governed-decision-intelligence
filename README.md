# Governed Decision-Intelligence (GDI)

A decision pipeline for business decisions that are made at scale but still have to be explainable, bounded by policy and owned by accountable people.

This repository is a companion implementation of the paper:

> **M. H. Sazu (2023).** *Governed Decision-Intelligence (GDI).* IPHO Journal of Advance Research in Business Management and Accounting, 1(1).

A prediction is not a decision. GDI wraps a model in the parts an organization needs before it lets that model act: an approved model version, per-decision explanations, hard constraints, a stated risk appetite, routing to human review, and a registry that records every decision with its inputs, reasons, reviewer and realized outcome.

## Pipeline

```mermaid
flowchart LR
    I[Decision request<br/>+ inputs] --> G{Model approved?}
    G -->|no| X[Refuse to decide]
    G --> S[Score + exact<br/>feature contributions]
    S --> C{Hard constraints}
    C -->|decline-type fails| D[DECLINE]
    C -->|review-type fails| H[Human review]
    C --> R{Risk appetite}
    R -->|score < approve_below<br/>and exposure under cap| A[APPROVE]
    R -->|in between| H
    R -->|score > decline_above| DD{auto_decline?}
    DD -->|yes| D
    DD -->|no, default| H
    H --> F[Final verdict<br/>by named reviewer]
    A & D & F --> REG[(Decision registry)]
    REG --> M[Monitoring:<br/>automation rate, overrides,<br/>outcomes, drift PSI]
```

| Component | Module | Governance role |
|---|---|---|
| `ExplainableScorer` | `gdi/scorer.py` | Standardized logistic model. Contributions are exact, not approximated. Can't be used until a named approver signs off, and retraining clears that approval |
| `Constraint` | `gdi/constraints.py` | Business rules that apply whatever the score says (sanctions, tenure, exposure). If a rule can't be evaluated, it counts as failed |
| `RiskAppetite` | `gdi/pipeline.py` | The organization's tolerance as explicit thresholds. Adverse decisions go to a human by default |
| `DecisionRegistry` | `gdi/registry.py` | System of record: inputs hash, model version, approver, reasons, reviewer, final verdict, realized outcome. Blocks overriding a hard decline |
| `DriftMonitor` | `gdi/monitoring.py` | Population Stability Index per input feature |

## Quick start

```bash
pip install -e ".[dev]"
python -m gdi.demo
pytest
```

The demo decides whether 1,000 synthetic B2B customers get net-60 payment terms:

```
model net60-risk@2026.1  validation AUC=0.722  approved by model-risk-committee

outcome  route
APPROVE  auto     330
DECLINE  auto       5
REVIEW   human    665

automation rate: 33.5%
human override rate: 13.7%
late-payment rate among approved: 15.4% (portfolio base rate 21.4%)
```

Tune `RiskAppetite` to see the governance tradeoff directly. Widening the auto-approve band raises automation and also raises the late-payment rate among approved customers.

## Metrics to watch

- **Automation rate:** the share of decisions made without a human.
- **Override rate:** how often reviewers disagree with the recommendation. A rising rate means the model or the policy is falling out of step with expert judgment.
- **Outcome rate among approved vs. base rate:** whether the decisions are actually adding value.
- **Input drift (PSI):** below 0.1 is stable, 0.1 to 0.25 is worth watching, above 0.25 should trigger revalidation.

## License

MIT
