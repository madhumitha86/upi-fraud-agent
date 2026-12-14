"""Analyst-style explanations for flagged transactions.

build_case() collects the facts. template_explanation() turns them into a note with no API
key needed. explain_with_llm() asks the model to write the note from the same facts only.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pandas as pd

from .detect import explain_reasons

if TYPE_CHECKING:
    from .store import Dataset

EXPLAIN_SYSTEM = """\
You are a fraud analyst at an Indian payments company, writing a case note on one UPI transaction \
that an automated detector scored. Write for a teammate who must decide what to do in the next five minutes.

Rules:
- Use only the facts in the case file. Do not invent customer details, history or numbers.
- Amounts in rupees with Indian digit grouping where easy (Rs 49,999).
- If the evidence is weak or could be innocent (festival shopping, a new phone, paying a new friend), say so.
- Never mention a ground-truth label: the case file has none.

Format (Markdown, under 170 words):
**Verdict:** one line: likely fraud / suspicious, needs a check / probably legitimate, and the main pattern.
**Why it was flagged:** 2 to 4 bullets, each with the number behind it.
**Possible innocent explanation:** one line.
**Recommended action:** one line (e.g. hold and call the customer, block the payee VPA, monitor).
"""


def build_case(data: "Dataset", txn_id: str) -> dict | None:
    row = data.transaction(txn_id)
    if row is None:
        return None
    scored = data.scored
    history = scored[(scored["payer_vpa"] == row["payer_vpa"]) & (scored["timestamp"] < row["timestamp"])].tail(8)
    payee_recent = scored[(scored["payee_vpa"] == row["payee_vpa"]) &
                          (scored["timestamp"] <= row["timestamp"]) &
                          (scored["timestamp"] > row["timestamp"] - pd.Timedelta("24h"))]
    return {
        "txn_id": row["txn_id"],
        "timestamp": f"{row['timestamp']:%Y-%m-%d %H:%M}",
        "payer_vpa": row["payer_vpa"],
        "payee_vpa": row["payee_vpa"],
        "payee_name": row["payee_name"],
        "payee_type": row["payee_type"],
        "category": row["merchant_category"],
        "amount_inr": float(row["amount_inr"]),
        "txn_type": row["txn_type"],
        "status": row["status"],
        "city": row["city"],
        "device_id": row["device_id"],
        "risk_score": float(row["risk_score"]),
        "flag_threshold": data.threshold,
        "flagged": bool(row["flagged"]),
        "anomaly_percentile": float(row["anomaly_pct"]),
        "rules_hit": [c for c in str(row["rules_hit"]).split(",") if c],
        "evidence": explain_reasons(row),
        "payer_baseline": {
            "usual_amount_inr": float(row["payer_usual_amount"]),
            "amount_vs_usual": float(row["amount_ratio"]),
            "payments_last_10_min": int(row["payer_txn_10m"]),
            "payments_last_hour": int(row["payer_txn_1h"]),
            "failed_last_hour": int(row["failed_1h"]),
            "first_payment_to_this_payee": bool(row["is_new_payee"]),
            "device_new_in_last_24h": bool(row["is_new_device"]),
            "credits_received_last_24h": int(row["payer_inflows_24h"]),
        },
        "payee_profile": {
            "vpa_age_hours": float(row["payee_age_h"]),
            "first_time_payers_last_24h": int(row["payee_new_payers_24h"]),
            "payments_received_last_24h": int(len(payee_recent)),
        },
        "payer_recent_payments": [
            {"time": f"{h.timestamp:%m-%d %H:%M}", "payee": h.payee_vpa, "amount_inr": float(h.amount_inr), "status": h.status}
            for h in history.itertuples()
        ],
    }


def template_explanation(case: dict) -> str:
    """A rule-based note, so the dashboard explains flags even without an API key."""
    score, thr = case["risk_score"], case["flag_threshold"]
    if score >= max(0.7, thr):
        verdict = "Likely fraud"
    elif score >= thr:
        verdict = "Suspicious, needs a check"
    else:
        verdict = "Probably legitimate (below the flag threshold)"
    lines = [
        f"**Verdict:** {verdict}. Risk score {score:.2f} (flag threshold {thr:.2f}).",
        "",
        f"Rs {case['amount_inr']:,.0f} {case['txn_type'].lower()} from `{case['payer_vpa']}` to "
        f"`{case['payee_vpa']}` ({case['payee_name']}) at {case['timestamp']}.",
        "",
        "**Why it was flagged:**",
    ]
    lines += [f"- {e}" for e in case["evidence"]] or ["- No rule fired; the score comes from the anomaly model only."]
    codes = set(case["rules_hit"])
    if codes & {"VELOCITY", "FAILED_PIN_NEW_DEVICE", "NEW_DEVICE_HIGH"}:
        action = "Hold further payments from this account and call the customer to confirm the new device."
    elif codes & {"MERCHANT_SPIKE"}:
        action = "Review the merchant's onboarding and pause settlements until it is verified."
    elif codes & {"MULE_INFLOW", "MULE_PASSTHROUGH"}:
        action = "Review the receiving account as a possible money mule; consider a debit freeze."
    elif codes & {"COLLECT_NEW_PAYEE", "TEST_THEN_BIG", "YOUNG_VPA_HIGH"}:
        action = "Contact the customer about a possible scam and report the payee VPA."
    else:
        action = "Monitor; no immediate action."
    lines += ["", f"**Recommended action:** {action}"]
    return "\n".join(lines)


def explain_with_llm(case: dict, complete) -> str:
    """`complete(system, user) -> str` is a one-shot model call from providers.make_completer()."""
    prompt = "Case file (JSON):\n" + json.dumps(case, indent=1, default=str)
    return complete(EXPLAIN_SYSTEM, prompt).strip()
