"""Tools the agent can call. Definitions are in Anthropic's format; gemini_agent.py converts them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd

from .explain import build_case
from .store import Dataset

TOOLS = [
    {
        "name": "run_sql",
        "description": (
            "Run one read-only SQLite SELECT over the transactions and rules tables and get the rows back "
            "(at most 200). Use it for counts, sums, trends, top-N lists and filters."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "A single SELECT or WITH ... SELECT statement."},
                "purpose": {"type": "string", "description": "One short line on what this query checks."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_transaction",
        "description": (
            "Get the full case file for one transaction: its details, risk score, which rules fired and why "
            "(with numbers), and the payer's recent payments. Use it before explaining why something was flagged."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"txn_id": {"type": "string", "description": "Transaction id, like T0123456."}},
            "required": ["txn_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "merchant_spikes",
        "description": (
            "Find merchants (or person payees) whose payment count in a date range is far above their usual "
            "daily level in the 14 days before it. Brand-new payees count as a spike from zero."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "start_date": {"type": "string", "description": "YYYY-MM-DD, inclusive."},
                "end_date": {"type": "string", "description": "YYYY-MM-DD, inclusive."},
                "payee_type": {"type": "string", "enum": ["P2M", "P2P", "any"], "description": "Default P2M (merchants)."},
                "top_n": {"type": "integer", "description": "How many to return, default 10."},
            },
            "required": ["start_date", "end_date"],
            "additionalProperties": False,
        },
    },
]


@dataclass
class QueryRecord:
    sql: str
    purpose: str = ""
    df: pd.DataFrame | None = None
    error: str | None = None


@dataclass
class ToolExecutor:
    data: Dataset
    queries: list[QueryRecord] = field(default_factory=list)
    txn_ids: list[str] = field(default_factory=list)  # transactions the agent looked at

    def run(self, name: str, args: dict) -> tuple[str, bool]:
        """Run one tool call. Returns (text for the model, is_error)."""
        try:
            if name == "run_sql":
                return self._run_sql(args.get("query", ""), args.get("purpose", "")), False
            if name == "get_transaction":
                return self._get_transaction(args.get("txn_id", "")), False
            if name == "merchant_spikes":
                return self._merchant_spikes(**args), False
            return f"Unknown tool {name!r}.", True
        except Exception as exc:  # the model reads the error and can fix its call
            if name == "run_sql":
                self.queries.append(QueryRecord(sql=args.get("query", ""), purpose=args.get("purpose", ""), error=str(exc)))
            return f"Error: {exc}", True

    def _run_sql(self, query: str, purpose: str) -> str:
        df = self.data.run_sql(query)
        self.queries.append(QueryRecord(sql=query, purpose=purpose, df=df))
        if df.empty:
            return "The query returned no rows."
        return f"{len(df)} row(s):\n" + df.to_csv(index=False)

    def _get_transaction(self, txn_id: str) -> str:
        case = build_case(self.data, txn_id)
        if case is None:
            raise ValueError(f"No transaction with id {txn_id!r} in Oct-Nov 2026.")
        self.txn_ids.append(case["txn_id"])
        return json.dumps(case, default=str, indent=1)

    def _merchant_spikes(self, start_date: str, end_date: str, payee_type: str = "P2M", top_n: int = 10) -> str:
        df = merchant_spikes(self.data.with_lookback, start_date, end_date, payee_type, top_n)
        if df.empty:
            return "No spikes found in that range."
        return df.to_csv(index=False)


def merchant_spikes(scored: pd.DataFrame, start_date: str, end_date: str, payee_type: str = "P2M",
                    top_n: int = 10, baseline_days: int = 14) -> pd.DataFrame:
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date) + pd.Timedelta(days=1)
    if end <= start:
        raise ValueError("end_date must be on or after start_date")
    df = scored if payee_type in (None, "", "any") else scored[scored["payee_type"] == payee_type]
    ok = df[df["status"] == "SUCCESS"]
    window = ok[(ok["timestamp"] >= start) & (ok["timestamp"] < end)]
    base = ok[(ok["timestamp"] >= start - pd.Timedelta(days=baseline_days)) & (ok["timestamp"] < start)]
    days = max((end - start).days, 1)
    cur = window.groupby(["payee_vpa", "payee_name", "merchant_category"]).agg(
        txns=("txn_id", "size"), amount_inr=("amount_inr", "sum"), flagged_txns=("flagged", "sum"),
        new_customers=("is_new_payee", "sum"))
    cur = cur.reset_index()
    usual = base.groupby("payee_vpa")["txn_id"].size() / baseline_days
    cur["usual_per_day"] = cur["payee_vpa"].map(usual).fillna(0).round(2)
    cur["per_day"] = (cur["txns"] / days).round(2)
    cur["spike_ratio"] = (cur["per_day"] / cur["usual_per_day"].clip(lower=0.25)).round(1)
    cur = cur[cur["txns"] >= 5].sort_values(["spike_ratio", "txns"], ascending=False).head(top_n)
    cur["amount_inr"] = cur["amount_inr"].round(0)
    return cur.reset_index(drop=True)
