"""Precision / recall of the detector against the synthetic fraud labels.

Three detectors are compared. Each one's threshold is the one with the best F1 on the tuning
fortnight (Sep 15-30); all are then measured on Oct-Nov, which none of them were tuned on:
  rules only      - rule_score
  model only      - Isolation Forest percentile
  combined        - risk_score (what the app flags)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data_gen import ANALYSIS_START
from .detect import TUNE_START

DETECTORS = {"Rules only": "rule_score", "Anomaly model only": "anomaly_pct", "Combined (rules + model)": "risk_score"}


def confusion(y_true: pd.Series, y_pred: pd.Series) -> dict:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def tune(scores: pd.Series, labels: pd.Series) -> float:
    """The threshold (on a fine grid of score quantiles) with the best F1 on the labelled rows."""
    best_f1, best_t = -1.0, float(scores.max())
    for t in np.unique(np.quantile(scores, np.linspace(0.9, 1.0, 401))):
        f1 = confusion(labels, (scores >= t).astype(int))["f1"]
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def evaluate(full: pd.DataFrame, combined_threshold: float) -> dict:
    """`full` is the scored data for the whole period (history + analysis)."""
    tune_rows = full[(full["timestamp"] >= TUNE_START) & (full["timestamp"] < ANALYSIS_START)]
    test = full[full["timestamp"] >= ANALYSIS_START]
    detectors = []
    for name, col in DETECTORS.items():
        thr = combined_threshold if col == "risk_score" else tune(tune_rows[col], tune_rows["is_fraud"])
        pred = (test[col] >= thr).astype(int)
        row = {"detector": name, "score": col, "threshold": round(thr, 4), **confusion(test["is_fraud"], pred)}
        incidents = test.assign(pred=pred)[test["is_fraud"] == 1].groupby("incident_id")["pred"].max()
        row["incident_recall"] = round(float(incidents.mean()), 3) if len(incidents) else 0.0
        detectors.append(row)

    flagged = test["risk_score"] >= combined_threshold
    by_scenario = []
    for scenario, grp in test[test["is_fraud"] == 1].groupby("fraud_scenario"):
        caught = grp["risk_score"] >= combined_threshold
        inc = grp.assign(c=caught).groupby("incident_id")["c"].max()
        by_scenario.append({"scenario": scenario, "fraud_txns": len(grp), "txn_recall": round(float(caught.mean()), 3),
                            "incidents": len(inc), "incident_recall": round(float(inc.mean()), 3)})
    by_rule = []
    for col in [c for c in full.columns if c.startswith("rule_") and c != "rule_score"]:
        hits = test[test[col] == 1]
        by_rule.append({"rule": col.removeprefix("rule_"), "hits": len(hits),
                        "precision": round(float(hits["is_fraud"].mean()), 3) if len(hits) else None})
    return {
        "test_period": f"{ANALYSIS_START:%Y-%m-%d} to {test['timestamp'].max():%Y-%m-%d}",
        "test_transactions": len(test),
        "test_fraud_transactions": int(test["is_fraud"].sum()),
        "test_fraud_incidents": int(test.loc[test["is_fraud"] == 1, "incident_id"].nunique()),
        "flagged": int(flagged.sum()),
        "detectors": detectors,
        "by_scenario": by_scenario,
        "by_rule": by_rule,
    }
