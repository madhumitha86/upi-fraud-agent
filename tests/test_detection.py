"""Data generator, features, rules, scoring and the evaluation."""

import pandas as pd

from agent.data_gen import ANALYSIS_START, COLUMNS, generate
from agent.detect import RULES, apply_rules, build_features, explain_reasons
from agent.metrics import confusion
from tests.conftest import SMALL


def test_generator_is_deterministic_and_synthetic(raw):
    again = generate(SMALL)
    pd.testing.assert_frame_equal(raw, again)
    assert list(raw.columns) == COLUMNS
    assert raw["txn_id"].is_unique and raw["timestamp"].is_monotonic_increasing
    handles = pd.concat([raw["payer_vpa"], raw["payee_vpa"]]).str.split("@").str[1].unique()
    assert set(handles) <= {"okpay", "ybl-demo", "upidemo", "paydemo"}  # made-up handles only
    assert 0.002 < raw["is_fraud"].mean() < 0.05
    assert set(raw.loc[raw["is_fraud"] == 1, "fraud_scenario"]) == {
        "account_takeover", "collect_scam", "test_then_big", "fake_merchant", "mule_cashout"}


def test_features_only_look_at_the_past(raw):
    """Features for early rows must not change when later rows are removed."""
    cutoff = pd.Timestamp("2026-10-10")
    full = build_features(raw)
    early = build_features(raw[raw["timestamp"] < cutoff])
    cols = ["payer_txn_10m", "payer_txn_1h", "failed_1h", "payer_usual_amount", "is_new_payee",
            "test_payment_before", "payee_age_h", "payee_new_payers_24h", "payer_inflows_24h"]
    left = full[full["timestamp"] < cutoff].set_index("txn_id")[cols].sort_index()
    right = early.set_index("txn_id")[cols].sort_index()
    pd.testing.assert_frame_equal(left, right, check_dtype=False)


def _row(**kw):
    base = dict(amount_inr=500.0, amount_ratio=1.0, payer_txn_10m=1, failed_1h=0, is_new_device=0, is_odd_hour=0,
                is_new_payee=0, is_collect=0, test_payment_before=0, payee_type="P2M", payee_age_h=5000.0,
                payee_new_payers_24h=0, payer_inflows_24h=0)
    base.update(kw)
    return base


def test_each_rule_fires_on_its_pattern_and_not_on_a_normal_payment():
    cases = {
        "VELOCITY": _row(payer_txn_10m=5),
        "FAILED_PIN_NEW_DEVICE": _row(failed_1h=1, is_new_device=1),
        "NEW_DEVICE_HIGH": _row(is_new_device=1, amount_ratio=4),
        "ODD_HOUR_HIGH": _row(is_odd_hour=1, amount_inr=6000, amount_ratio=5),
        "NEW_PAYEE_HIGH": _row(is_new_payee=1, amount_inr=20000, amount_ratio=8),
        "YOUNG_VPA_HIGH": _row(payee_type="P2P", payee_age_h=3, amount_inr=5000),
        "COLLECT_NEW_PAYEE": _row(is_collect=1, is_new_payee=1, amount_inr=4999),
        "TEST_THEN_BIG": _row(test_payment_before=1, amount_inr=9999),
        "MERCHANT_SPIKE": _row(payee_age_h=30, payee_new_payers_24h=12),
        "MULE_INFLOW": _row(payee_type="P2P", payee_new_payers_24h=6),
        "MULE_PASSTHROUGH": _row(payer_inflows_24h=7, is_new_payee=1, amount_inr=30000, amount_ratio=3),
    }
    assert set(cases) == {r.code for r in RULES}
    hits = apply_rules(pd.DataFrame([_row()] + list(cases.values())))
    assert hits.iloc[0].sum() == 0  # a normal payment hits nothing
    for i, code in enumerate(cases, start=1):
        assert hits.iloc[i][f"rule_{code}"] == 1, code


def test_scores_and_threshold(data):
    s = data.scored
    assert s["timestamp"].min() >= ANALYSIS_START
    assert s["risk_score"].between(0, 1).all() and s["anomaly_pct"].between(0, 1).all()
    assert ((s["risk_score"] >= data.threshold) == (s["flagged"] == 1)).all()
    assert 0.05 < data.threshold < 1


def test_detector_quality_on_held_out_months(data):
    m = data.metrics
    combined = next(d for d in m["detectors"] if d["score"] == "risk_score")
    assert combined["precision"] >= 0.7 and combined["recall"] >= 0.7
    assert combined["incident_recall"] >= 0.9  # nearly every incident has at least one flagged payment


def test_every_flag_has_a_reason(data):
    for _, row in data.flagged.head(50).iterrows():
        assert explain_reasons(row), row["txn_id"]


def test_confusion_math():
    y = pd.Series([1, 1, 0, 0, 1])
    p = pd.Series([1, 0, 1, 0, 1])
    c = confusion(y, p)
    assert (c["tp"], c["fp"], c["fn"]) == (2, 1, 1)
    assert c["precision"] == round(2 / 3, 3) and c["recall"] == round(2 / 3, 3)
