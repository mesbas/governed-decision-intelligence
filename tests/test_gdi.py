import numpy as np
import pytest

from gdi import Constraint, DecisionPipeline, DriftMonitor, ExplainableScorer, RiskAppetite, psi
from gdi.data import FEATURES, generate_customers
from gdi.demo import build_pipeline


@pytest.fixture(scope="module")
def data():
    return generate_customers(n=3000, seed=3)


@pytest.fixture
def scorer(data):
    s = ExplainableScorer(FEATURES).fit(data.iloc[:2000], "paid_late_90", data.iloc[2000:])
    s.approve("committee")
    return s


def base_inputs(**over):
    x = {
        "years_as_customer": 8.0,
        "avg_days_late": 2.0,
        "open_balance_ratio": 0.1,
        "log_revenue_musd": 3.0,
        "industry_risk": 0.1,
        "requested_credit_usd": 50_000,
        "sanctioned": False,
    }
    x.update(over)
    return x


def test_model_is_predictive(scorer):
    assert scorer.validation_auc > 0.7


def test_explanations_sum_to_linear_score(scorer):
    x = base_inputs()
    contribs = scorer.explain(x, top_k=len(FEATURES))
    logit = scorer._model.intercept_[0] + sum(c.contribution for c in contribs)
    assert abs(1 / (1 + np.exp(-logit)) - scorer.score(x)) < 1e-9


def test_unapproved_model_cannot_decide(data):
    s = ExplainableScorer(FEATURES).fit(data, "paid_late_90")
    with pytest.raises(RuntimeError):
        DecisionPipeline(s).decide("x", base_inputs())


def test_retraining_clears_approval(scorer, data):
    scorer.fit(data, "paid_late_90")
    assert scorer.approved_by is None


def test_low_risk_auto_approved(scorer):
    rec = DecisionPipeline(scorer).decide("good", base_inputs())
    assert (rec.outcome, rec.route) == ("APPROVE", "auto")


def test_high_risk_goes_to_human_by_default(scorer):
    risky = base_inputs(years_as_customer=0.5, avg_days_late=60, open_balance_ratio=0.9, industry_risk=0.9)
    rec = DecisionPipeline(scorer).decide("risky", risky)
    assert (rec.recommended, rec.outcome, rec.route) == ("DECLINE", "REVIEW", "human")


def test_high_risk_auto_declined_when_allowed(scorer):
    risky = base_inputs(years_as_customer=0.5, avg_days_late=60, open_balance_ratio=0.9, industry_risk=0.9)
    rec = DecisionPipeline(scorer, RiskAppetite(auto_decline=True)).decide("risky", risky)
    assert (rec.outcome, rec.route) == ("DECLINE", "auto")


def test_hard_constraint_declines_and_cannot_be_overridden(scorer):
    pipe = DecisionPipeline(
        scorer, constraints=[Constraint("sanctions", lambda x: not x["sanctioned"], "sanctioned", on_fail="decline")]
    )
    rec = pipe.decide("s", base_inputs(sanctioned=True))
    assert rec.outcome == "DECLINE"
    assert "decline:sanctions" in rec.constraints_failed


def test_review_constraint_routes_to_human_and_blocks_bad_override(scorer):
    pipe = DecisionPipeline(
        scorer, constraints=[Constraint("tenure", lambda x: x["years_as_customer"] >= 1, "new customer")]
    )
    rec = pipe.decide("new", base_inputs(years_as_customer=0.2))
    assert rec.outcome == "REVIEW"
    pipe.registry.record_review(rec.decision_id, "analyst", "APPROVE")
    with pytest.raises(ValueError):
        pipe.registry.record_review(rec.decision_id, "analyst", "DECLINE")  # already reviewed


def test_exposure_cap_forces_review(scorer):
    pipe = DecisionPipeline(scorer, RiskAppetite(max_auto_exposure=100_000, exposure_field="requested_credit_usd"))
    rec = pipe.decide("big", base_inputs(requested_credit_usd=500_000))
    assert (rec.recommended, rec.outcome) == ("APPROVE", "REVIEW")


def test_missing_input_routes_to_review(scorer):
    x = base_inputs()
    del x["avg_days_late"]
    rec = DecisionPipeline(scorer).decide("incomplete", x)
    assert rec.score is None and rec.outcome == "REVIEW"


def test_record_is_reproducible(scorer):
    pipe = DecisionPipeline(scorer)
    a = pipe.decide("a", base_inputs())
    b = pipe.decide("a", base_inputs())
    assert a.inputs_hash == b.inputs_hash and a.decision_id != b.decision_id


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.05
    assert psi(ref, rng.normal(1, 1, 5000)) > 0.25


def test_drift_monitor_flags_shifted_feature(data):
    shifted = generate_customers(n=1500, seed=11, days_late_shift=15)
    report = DriftMonitor(data, FEATURES).check(shifted)
    assert report.iloc[0]["feature"] == "avg_days_late"
    assert bool(report.iloc[0]["drifted"])


def test_demo_pipeline_builds():
    pipe, valid = build_pipeline()
    assert pipe.scorer.approved_by == "model-risk-committee"
    assert len(valid) == 1000
