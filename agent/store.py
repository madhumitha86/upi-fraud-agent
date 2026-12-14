"""Load (or build) the scored transactions and expose them as a read-only SQLite database."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .data_gen import ANALYSIS_START, GenConfig, generate
from .detect import RULES, score_dataset
from .metrics import evaluate

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_PATH = DATA_DIR / "upi_transactions.csv.gz"
SCORED_PATH = DATA_DIR / "scored.pkl"

# Columns the agent and the dashboard work with (features are kept for explanations).
TABLE_COLUMNS = [
    "txn_id", "timestamp", "payer_vpa", "payee_vpa", "payee_name", "payee_type", "merchant_category",
    "amount_inr", "txn_type", "device_id", "city", "state", "status",
    "payer_usual_amount", "amount_ratio", "payer_txn_10m", "payer_txn_1h", "failed_1h", "is_new_payee",
    "is_new_device", "is_odd_hour", "payee_age_h", "payee_new_payers_24h", "payer_inflows_24h",
    "anomaly_pct", "rule_score", "risk_score", "rules_hit", "flagged", "is_fraud", "fraud_scenario", "incident_id",
]
MAX_ROWS = 200


@dataclass
class Dataset:
    scored: pd.DataFrame  # analysis window only (Oct-Nov), one row per transaction
    lookback: pd.DataFrame  # the 14 days before it, only used as the baseline for spikes
    threshold: float
    db: sqlite3.Connection
    metrics: dict

    @property
    def flagged(self) -> pd.DataFrame:
        return self.scored[self.scored["flagged"] == 1]

    @property
    def with_lookback(self) -> pd.DataFrame:
        return pd.concat([self.lookback, self.scored], ignore_index=True)

    def transaction(self, txn_id: str) -> pd.Series | None:
        match = self.scored[self.scored["txn_id"] == txn_id.strip().upper()]
        return None if match.empty else match.iloc[0]

    def run_sql(self, query: str, max_rows: int = MAX_ROWS) -> pd.DataFrame:
        return run_readonly(self.db, query, max_rows)


def load_dataset(rebuild: bool = False, cache: bool = True, config: GenConfig | None = None) -> Dataset:
    """Generate, score and cache the data on first use; later calls read the cache."""
    if cache and SCORED_PATH.exists() and not rebuild:
        payload = pd.read_pickle(SCORED_PATH)
        scored, lookback = payload["scored"], payload["lookback"]
        threshold, metrics = payload["threshold"], payload["metrics"]
    else:
        raw = pd.read_csv(RAW_PATH, parse_dates=["timestamp"], keep_default_na=False) if (cache and RAW_PATH.exists() and not rebuild) else generate(config)
        if cache:
            DATA_DIR.mkdir(exist_ok=True)
            raw.to_csv(RAW_PATH, index=False)
        full, detector = score_dataset(raw)
        scored = full.loc[full["timestamp"] >= ANALYSIS_START, TABLE_COLUMNS].reset_index(drop=True)
        in_lookback = (full["timestamp"] >= ANALYSIS_START - pd.Timedelta(days=14)) & (full["timestamp"] < ANALYSIS_START)
        lookback = full.loc[in_lookback, TABLE_COLUMNS].reset_index(drop=True)
        threshold = detector.threshold
        metrics = evaluate(full, threshold)
        if cache:
            pd.to_pickle({"scored": scored, "lookback": lookback, "threshold": threshold, "metrics": metrics}, SCORED_PATH)
    return Dataset(scored=scored, lookback=lookback, threshold=threshold, db=build_db(scored), metrics=metrics)


def build_db(scored: pd.DataFrame) -> sqlite3.Connection:
    con = sqlite3.connect(":memory:", check_same_thread=False)
    table = scored.copy()
    table["timestamp"] = table["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    table["txn_date"] = scored["timestamp"].dt.strftime("%Y-%m-%d")
    # The labels exist for the evaluation only; an analyst would not have them, so the agent doesn't either.
    table = table.drop(columns=["is_fraud", "fraud_scenario", "incident_id"])
    table.to_sql("transactions", con, index=False)
    pd.DataFrame([{"code": r.code, "title": r.title, "description": r.description, "weight": r.weight} for r in RULES]).to_sql("rules", con, index=False)
    con.execute("CREATE INDEX idx_date ON transactions(txn_date)")
    con.execute("CREATE INDEX idx_payee ON transactions(payee_vpa)")
    con.execute("CREATE INDEX idx_payer ON transactions(payer_vpa)")
    con.set_authorizer(_read_only_authorizer)
    return con


_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
_FIRST_WORD = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)


def _read_only_authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def run_readonly(con: sqlite3.Connection, query: str, max_rows: int = MAX_ROWS) -> pd.DataFrame:
    """Run one SELECT. Writes, PRAGMAs and multiple statements are refused."""
    q = query.strip().rstrip(";")
    if not _FIRST_WORD.match(q) or ";" in q:
        raise ValueError("Only a single SELECT (or WITH ... SELECT) statement is allowed.")
    df = pd.read_sql_query(q, con)
    return df.head(max_rows)


def schema_summary() -> str:
    return SCHEMA_DOC


SCHEMA_DOC = """\
Table transactions (one row per UPI payment, 2026-10-01 to 2026-11-30, synthetic data):
  txn_id TEXT, timestamp TEXT 'YYYY-MM-DD HH:MM:SS', txn_date TEXT 'YYYY-MM-DD'
  payer_vpa TEXT (who paid), payee_vpa TEXT (who received), payee_name TEXT
  payee_type TEXT 'P2M' (merchant) or 'P2P' (person), merchant_category TEXT ('P2P transfer' for P2P)
  amount_inr REAL, txn_type TEXT 'PAY' or 'COLLECT', device_id TEXT, city TEXT, state TEXT
  status TEXT 'SUCCESS' or 'FAILED'
  payer_usual_amount REAL (median of the payer's earlier payments), amount_ratio REAL (amount / usual)
  payer_txn_10m INT, payer_txn_1h INT (payer's payments in the trailing window, this one included)
  failed_1h INT, is_new_payee INT 0/1, is_new_device INT 0/1, is_odd_hour INT 0/1 (00:00-04:59)
  payee_age_h REAL (hours since the payee VPA first appeared), payee_new_payers_24h INT
  payer_inflows_24h INT (credits the payer received in the 24 h before)
  anomaly_pct REAL 0-1 (Isolation Forest percentile), rule_score REAL 0-1, risk_score REAL 0-1
  rules_hit TEXT comma-separated rule codes ('' if none), flagged INT 0/1 (risk_score >= threshold)
Table rules: code, title, description, weight  (what each rule code in rules_hit means)
"""
