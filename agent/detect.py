"""Score every transaction: behaviour features -> fraud rules + Isolation Forest -> risk score.

Every feature only looks at the past (what was known at the moment of the payment), so the
detector could run in real time. The model is unsupervised: it never sees the fraud labels.
The labels are only used to pick the flag threshold on the history month and to evaluate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .data_gen import ANALYSIS_START, HISTORY_START

# The first two weeks only warm up the features (everyone and every payee looks "new" at first).
# The model is fitted and the threshold tuned on the rest of the history month.
TUNE_START = HISTORY_START + pd.Timedelta(days=14)

MODEL_FEATURES = [
    "log_amount", "log_amount_ratio", "payer_txn_10m", "payer_txn_1h", "hour_sin", "hour_cos",
    "is_new_payee", "is_new_device", "is_collect", "log_payee_age_h", "payee_new_payers_24h",
    "failed_1h", "payer_inflows_24h",
]


@dataclass(frozen=True)
class Rule:
    code: str
    weight: float
    title: str
    description: str


RULES = [
    Rule("VELOCITY", 0.80, "Payment burst", "4 or more payments from the same account within 10 minutes"),
    Rule("FAILED_PIN_NEW_DEVICE", 0.60, "Failed PIN on new device", "a failed attempt in the last hour from a device first used in the last 24 hours"),
    Rule("NEW_DEVICE_HIGH", 0.50, "New device, high amount", "device first used in the last 24 hours, payment at least 3x the account's usual amount"),
    Rule("ODD_HOUR_HIGH", 0.30, "Odd hour, high amount", "between midnight and 5 AM, Rs 2,000+, at least 3x the usual amount"),
    Rule("NEW_PAYEE_HIGH", 0.30, "Large payment to new payee", "first payment to this payee, Rs 10,000+, at least 4x the usual amount"),
    Rule("YOUNG_VPA_HIGH", 0.50, "Large payment to a brand-new VPA", "person-to-person payment of Rs 2,000+ to a VPA first seen under 7 days ago"),
    Rule("COLLECT_NEW_PAYEE", 0.30, "Collect request from stranger", "approved a collect request of Rs 2,000+ from a payee never paid before"),
    Rule("TEST_THEN_BIG", 0.90, "Test payment, then large", "a Rs 10-or-less payment to the same payee in the previous 30 minutes, then Rs 2,000+"),
    Rule("MERCHANT_SPIKE", 0.80, "New merchant spike", "merchant first seen under 7 days ago, paid by 6+ first-time customers in 24 hours"),
    Rule("MULE_INFLOW", 0.80, "Many new senders", "person receiving money from 4+ first-time senders in 24 hours"),
    Rule("MULE_PASSTHROUGH", 0.80, "Money in, money out", "5+ credits received in 24 hours, then Rs 10,000+ sent to a new payee"),
]
RULES_BY_CODE = {r.code: r for r in RULES}
RULE_SHARE = 0.60  # risk = 60% rules + 40% anomaly model
MODEL_FLOOR = 0.99  # only the most unusual 1% of payments get any model score
DEFAULT_THRESHOLD = 0.40
NEW_ACCOUNT_USUAL = 500.0  # "usual amount" for an account with no past payments yet


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add behaviour features. Expects the columns made by data_gen.generate()."""
    out = df.sort_values("timestamp", kind="stable").reset_index(drop=True).copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    ts = out["timestamp"]
    one = pd.Series(1.0, index=out.index)
    ok = out["status"].eq("SUCCESS")

    out["payer_txn_10m"] = _rolling_count(out, "payer_vpa", one, "10min")
    out["payer_txn_1h"] = _rolling_count(out, "payer_vpa", one, "1h")
    out["failed_1h"] = _rolling_count(out, "payer_vpa", (~ok).astype(float), "1h")

    # usual amount = median of this payer's earlier successful payments
    amt_ok = out["amount_inr"].where(ok)
    prev_median = amt_ok.groupby(out["payer_vpa"]).transform(lambda s: s.expanding().median().shift(1))
    prev_median = prev_median.groupby(out["payer_vpa"]).ffill()
    out["payer_usual_amount"] = prev_median.fillna(NEW_ACCOUNT_USUAL).round(2)
    out["amount_ratio"] = (out["amount_inr"] / out["payer_usual_amount"]).round(3)
    out["payer_prior_txns"] = out.groupby("payer_vpa").cumcount()

    out["is_new_payee"] = (out.groupby(["payer_vpa", "payee_vpa"]).cumcount() == 0).astype(int)
    # new device = first used by this account in the last 24 hours, and the account existed before it
    device_first = out.groupby(["payer_vpa", "device_id"])["timestamp"].transform("min")
    payer_first = out.groupby("payer_vpa")["timestamp"].transform("min")
    out["is_new_device"] = (((ts - device_first) <= pd.Timedelta("24h")) & (device_first > payer_first)).astype(int)
    out["hour"] = ts.dt.hour
    out["is_odd_hour"] = (out["hour"] < 5).astype(int)
    out["is_collect"] = out["txn_type"].eq("COLLECT").astype(int)

    # previous payment to the same payee: was it a tiny "test" payment in the last 30 minutes?
    pair = out.groupby(["payer_vpa", "payee_vpa"])
    prev_amt, prev_ts = pair["amount_inr"].shift(1), pair["timestamp"].shift(1)
    out["test_payment_before"] = ((prev_amt <= 10) & ((ts - prev_ts) <= pd.Timedelta("30min"))).astype(int)

    # payee age: hours since this VPA first appeared anywhere (as payer or payee)
    seen = pd.concat([
        out[["payer_vpa", "timestamp"]].rename(columns={"payer_vpa": "vpa"}),
        out[["payee_vpa", "timestamp"]].rename(columns={"payee_vpa": "vpa"}),
    ])
    first_seen = seen.groupby("vpa")["timestamp"].min()
    out["payee_age_h"] = ((ts - out["payee_vpa"].map(first_seen)).dt.total_seconds() / 3600).round(1)
    out["payee_new_payers_24h"] = _rolling_count(out, "payee_vpa", out["is_new_payee"].astype(float), "24h")
    out["payer_inflows_24h"] = _inflows_before(out)

    out["log_amount"] = np.log1p(out["amount_inr"])
    out["log_amount_ratio"] = np.log(out["amount_ratio"].clip(lower=1e-3))
    out["hour_sin"] = np.sin(2 * np.pi * (ts.dt.hour + ts.dt.minute / 60) / 24)
    out["hour_cos"] = np.cos(2 * np.pi * (ts.dt.hour + ts.dt.minute / 60) / 24)
    out["log_payee_age_h"] = np.log1p(out["payee_age_h"].clip(lower=0))
    return out


def apply_rules(f: pd.DataFrame) -> pd.DataFrame:
    """One 0/1 column per rule, named rule_<CODE>."""
    amt, ratio = f["amount_inr"], f["amount_ratio"]
    hits = {
        "VELOCITY": f["payer_txn_10m"] >= 4,
        "FAILED_PIN_NEW_DEVICE": (f["failed_1h"] >= 1) & (f["is_new_device"] == 1),
        "NEW_DEVICE_HIGH": (f["is_new_device"] == 1) & (ratio >= 3),
        "ODD_HOUR_HIGH": (f["is_odd_hour"] == 1) & (amt >= 2000) & (ratio >= 3),
        "NEW_PAYEE_HIGH": (f["is_new_payee"] == 1) & (amt >= 10000) & (ratio >= 4),
        "YOUNG_VPA_HIGH": f["payee_type"].eq("P2P") & (f["payee_age_h"] < 7 * 24) & (amt >= 2000),
        "COLLECT_NEW_PAYEE": (f["is_collect"] == 1) & (f["is_new_payee"] == 1) & (amt >= 2000),
        "TEST_THEN_BIG": (f["test_payment_before"] == 1) & (amt >= 2000),
        "MERCHANT_SPIKE": f["payee_type"].eq("P2M") & (f["payee_age_h"] < 7 * 24) & (f["payee_new_payers_24h"] >= 6),
        "MULE_INFLOW": f["payee_type"].eq("P2P") & (f["payee_new_payers_24h"] >= 4),
        "MULE_PASSTHROUGH": (f["payer_inflows_24h"] >= 5) & (f["is_new_payee"] == 1) & (amt >= 10000),
    }
    return pd.DataFrame({f"rule_{code}": mask.astype(int) for code, mask in hits.items()}, index=f.index)


class FraudDetector:
    """Fit the anomaly model on the history month, then score any transactions."""

    def __init__(self, threshold: float = DEFAULT_THRESHOLD, seed: int = 0):
        self.threshold = threshold
        self.model = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed)
        self._reference: np.ndarray | None = None

    def fit(self, features: pd.DataFrame) -> "FraudDetector":
        X = features[MODEL_FEATURES].to_numpy()
        self.model.fit(X)
        self._reference = np.sort(-self.model.score_samples(X))
        return self

    def score(self, features: pd.DataFrame) -> pd.DataFrame:
        if self._reference is None:
            raise RuntimeError("call fit() first")
        out = features.copy()
        raw = -self.model.score_samples(out[MODEL_FEATURES].to_numpy())
        # percentile of the anomaly score against the history month: 0.99 = more unusual than 99%
        out["anomaly_pct"] = (np.searchsorted(self._reference, raw, side="right") / len(self._reference)).round(4)
        rules = apply_rules(out)
        out = pd.concat([out, rules], axis=1)
        weights = np.array([RULES_BY_CODE[c.removeprefix("rule_")].weight for c in rules.columns])
        rule_score = np.clip(rules.to_numpy() @ weights, 0, 1)
        model_part = np.clip((out["anomaly_pct"] - MODEL_FLOOR) / (1 - MODEL_FLOOR), 0, 1)
        out["rule_score"] = rule_score.round(3)
        out["risk_score"] = (RULE_SHARE * rule_score + (1 - RULE_SHARE) * model_part).round(3)
        out["rules_hit"] = [",".join(c.removeprefix("rule_") for c, v in zip(rules.columns, row) if v)
                            for row in rules.to_numpy()]
        out["flagged"] = (out["risk_score"] >= self.threshold).astype(int)
        return out

    def tune_threshold(self, scored: pd.DataFrame) -> float:
        """Pick the flag threshold with the best F1 on labelled history rows.

        Lower threshold = more fraud caught but more false alarms. Choosing it on the history
        month and reporting on Oct-Nov keeps the evaluation honest.
        """
        from .metrics import tune

        self.threshold = round(tune(scored["risk_score"], scored["is_fraud"]), 3)
        return self.threshold


def explain_reasons(row: pd.Series) -> list[str]:
    """Plain-English evidence for one scored transaction, with the numbers behind each rule."""
    reasons = []
    codes = [c for c in str(row.get("rules_hit") or "").split(",") if c]
    usual = f"Rs {row['payer_usual_amount']:,.0f}"
    detail = {
        "VELOCITY": f"{int(row['payer_txn_10m'])} payments from this account in the last 10 minutes",
        "FAILED_PIN_NEW_DEVICE": f"{int(row['failed_1h'])} failed attempt(s) in the last hour, from a device this account started using in the last 24 hours",
        "YOUNG_VPA_HIGH": f"{row['payee_vpa']} first appeared {row['payee_age_h']:.0f} hours ago",
        "NEW_DEVICE_HIGH": f"payment from device {row['device_id']} (new to this account), {row['amount_ratio']:.1f}x the usual {usual}",
        "ODD_HOUR_HIGH": f"made at {pd.Timestamp(row['timestamp']):%H:%M}, {row['amount_ratio']:.1f}x the usual {usual}",
        "NEW_PAYEE_HIGH": f"first ever payment to {row['payee_vpa']}, {row['amount_ratio']:.1f}x the usual {usual}",
        "COLLECT_NEW_PAYEE": f"a collect request from {row['payee_vpa']} (\"{row['payee_name']}\"), a payee never paid before",
        "TEST_THEN_BIG": "a payment of Rs 10 or less to the same payee in the previous 30 minutes",
        "MERCHANT_SPIKE": f"merchant first seen {row['payee_age_h'] / 24:.1f} days ago, {int(row['payee_new_payers_24h'])} first-time customers in 24 hours",
        "MULE_INFLOW": f"payee received money from {int(row['payee_new_payers_24h'])} first-time senders in 24 hours",
        "MULE_PASSTHROUGH": f"this account received {int(row['payer_inflows_24h'])} credits in the last 24 hours and is now sending to a new payee",
    }
    for code in codes:
        reasons.append(f"{RULES_BY_CODE[code].title}: {detail[code]}")
    if row.get("anomaly_pct", 0) >= 0.99:
        reasons.append(f"Anomaly model: more unusual than {min(row['anomaly_pct'], 0.999) * 100:.1f}% of history-month payments")
    return reasons


def score_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, FraudDetector]:
    """Full pipeline: features, fit on history, tune threshold on history, score everything."""
    feats = build_features(df)
    history = (feats["timestamp"] >= TUNE_START) & (feats["timestamp"] < ANALYSIS_START)
    detector = FraudDetector().fit(feats[history])
    scored = detector.score(feats)
    detector.tune_threshold(scored[history])
    scored["flagged"] = (scored["risk_score"] >= detector.threshold).astype(int)
    return scored, detector


def _rolling_count(df: pd.DataFrame, key: str, values: pd.Series, window: str) -> pd.Series:
    """Sum of `values` per `key` over a trailing time window (current row included)."""
    tmp = pd.DataFrame({"k": df[key].to_numpy(), "v": values.to_numpy(), "t": df["timestamp"].to_numpy(), "i": np.arange(len(df))})
    tmp = tmp.sort_values(["k", "t", "i"], kind="stable")
    rolled = tmp.groupby("k", sort=False).rolling(window, on="t")["v"].sum()
    result = np.empty(len(df))
    result[tmp["i"].to_numpy()] = rolled.to_numpy()
    return pd.Series(result, index=df.index).astype(int)


def _inflows_before(df: pd.DataFrame) -> pd.Series:
    """For each payment, how many successful credits its payer received in the 24 hours before it."""
    credits = df.loc[df["status"].eq("SUCCESS"), ["payee_vpa", "timestamp"]].rename(columns={"payee_vpa": "vpa"})
    credits = credits.assign(is_credit=1.0, i=-1)
    debits = df[["payer_vpa", "timestamp"]].rename(columns={"payer_vpa": "vpa"}).assign(is_credit=0.0, i=np.arange(len(df)))
    ev = pd.concat([credits, debits], ignore_index=True).sort_values(["vpa", "timestamp", "is_credit"], kind="stable")
    rolled = ev.groupby("vpa", sort=False).rolling("24h", on="timestamp")["is_credit"].sum().to_numpy()
    ev = ev.assign(inflow=rolled)
    deb = ev[ev["i"] >= 0]
    result = np.zeros(len(df))
    result[deb["i"].to_numpy()] = deb["inflow"].to_numpy()
    return pd.Series(result, index=df.index).astype(int)
