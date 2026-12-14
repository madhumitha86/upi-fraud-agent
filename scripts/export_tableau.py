"""Write clean CSV extracts for a Tableau Public dashboard into tableau/.

    python scripts/export_tableau.py

See tableau/TABLEAU_GUIDE.md for building and publishing the dashboard.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import RULES, load_dataset  # noqa: E402
from agent.detect import explain_reasons  # noqa: E402

OUT = ROOT / "tableau"
TITLES = {r.code: r.title for r in RULES}


def main() -> None:
    data = load_dataset()
    s = data.scored.copy()
    s["date"] = s["timestamp"].dt.date
    s["hour"] = s["timestamp"].dt.hour
    s["weekday"] = s["timestamp"].dt.day_name()
    s["flagged_amount_inr"] = s["amount_inr"].where(s["flagged"] == 1, 0)
    OUT.mkdir(exist_ok=True)

    daily = (s.groupby(["date", "state", "city", "payee_type", "merchant_category"])
               .agg(payments=("txn_id", "size"), amount_inr=("amount_inr", "sum"),
                    flagged_payments=("flagged", "sum"), flagged_amount_inr=("flagged_amount_inr", "sum"),
                    failed_payments=("status", lambda x: int((x == "FAILED").sum())))
               .reset_index())
    daily["amount_inr"] = daily["amount_inr"].round(2)
    daily["flagged_amount_inr"] = daily["flagged_amount_inr"].round(2)

    flagged = s[s["flagged"] == 1].copy()
    flagged["rules"] = flagged["rules_hit"].apply(lambda c: "; ".join(TITLES[x] for x in c.split(",") if x) or "Anomaly model")
    flagged["evidence"] = [" | ".join(explain_reasons(r)) for _, r in flagged.iterrows()]
    flagged["risk_band"] = pd.cut(flagged["risk_score"], [0, 0.6, 0.8, 1.01], labels=["Medium", "High", "Critical"], right=False)
    flagged_out = flagged[["txn_id", "timestamp", "date", "hour", "weekday", "payer_vpa", "payee_vpa", "payee_name",
                           "payee_type", "merchant_category", "amount_inr", "txn_type", "city", "state", "status",
                           "risk_score", "risk_band", "anomaly_pct", "rules", "evidence"]]

    hits = [{"txn_id": r.txn_id, "date": r.date, "hour": r.hour, "city": r.city, "amount_inr": r.amount_inr,
             "rule_code": c, "rule": TITLES[c]} for r in flagged.itertuples() for c in r.rules_hit.split(",") if c]
    rule_hits = pd.DataFrame(hits)

    hourly = (s.groupby(["weekday", "hour"]).agg(payments=("txn_id", "size"), flagged_payments=("flagged", "sum")).reset_index())
    hourly["flag_rate"] = (hourly["flagged_payments"] / hourly["payments"]).round(5)

    merch = s[s["payee_type"] == "P2M"]
    merchant_daily = (merch.groupby(["date", "payee_vpa", "payee_name", "merchant_category"])
                           .agg(payments=("txn_id", "size"), amount_inr=("amount_inr", "sum"),
                                first_time_customers=("is_new_payee", "sum"), flagged_payments=("flagged", "sum"))
                           .reset_index())

    perf = pd.DataFrame(data.metrics["detectors"])[["detector", "threshold", "precision", "recall", "f1", "tp", "fp", "fn", "incident_recall"]]
    scen = pd.DataFrame(data.metrics["by_scenario"])

    files = {"daily_summary.csv": daily, "flagged_transactions.csv": flagged_out, "rule_hits.csv": rule_hits,
             "hourly_profile.csv": hourly, "merchant_daily.csv": merchant_daily,
             "model_performance.csv": perf, "scenario_recall.csv": scen}
    for name, df in files.items():
        df.to_csv(OUT / name, index=False)
        print(f"tableau/{name}: {len(df):,} rows, {(OUT / name).stat().st_size / 1024:,.0f} KB")


if __name__ == "__main__":
    main()
