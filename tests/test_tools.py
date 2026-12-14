"""SQL safety, tools and explanations."""

import json

import pytest

from agent.explain import build_case, template_explanation
from agent.tools import ToolExecutor, merchant_spikes


@pytest.mark.parametrize("query", [
    "DELETE FROM transactions",
    "DROP TABLE rules",
    "SELECT 1; DROP TABLE rules",
    "PRAGMA table_info(transactions)",
    "INSERT INTO rules VALUES ('X','x','x',1)",
    "WITH x AS (SELECT 1) DELETE FROM transactions",
])
def test_sql_is_read_only(data, query):
    out, is_error = ToolExecutor(data).run("run_sql", {"query": query})
    assert is_error
    assert data.run_sql("SELECT COUNT(*) AS n FROM transactions")["n"][0] == len(data.scored)


def test_labels_are_hidden_from_the_agent(data):
    cols = data.run_sql("SELECT * FROM transactions LIMIT 1").columns
    assert not {"is_fraud", "fraud_scenario", "incident_id"} & set(cols)


def test_run_sql_returns_rows_and_records_query(data):
    ex = ToolExecutor(data)
    out, is_error = ex.run("run_sql", {"query": "SELECT city, SUM(flagged) AS flags FROM transactions GROUP BY city", "purpose": "flags by city"})
    assert not is_error and out.startswith(f"{data.scored['city'].nunique()} row(s)")
    assert ex.queries[0].purpose == "flags by city" and ex.queries[0].df is not None


def test_get_transaction_case_file(data):
    txn = data.flagged.sort_values("risk_score").iloc[-1]["txn_id"]
    out, is_error = ToolExecutor(data).run("get_transaction", {"txn_id": txn.lower()})
    case = json.loads(out)
    assert not is_error and case["txn_id"] == txn and case["flagged"] and case["evidence"]
    assert "is_fraud" not in out and "fraud_scenario" not in out
    assert ToolExecutor(data).run("get_transaction", {"txn_id": "T9999999"})[1]


def test_template_explanation(data):
    case = build_case(data, data.flagged.iloc[0]["txn_id"])
    note = template_explanation(case)
    assert "**Verdict:**" in note and "**Recommended action:**" in note
    assert f"Rs {case['amount_inr']:,.0f}" in note


def test_merchant_spikes_finds_the_fake_merchant(data):
    spikes = merchant_spikes(data.with_lookback, "2026-11-24", "2026-11-30")
    assert spikes.iloc[0]["payee_vpa"].startswith("fm")  # the planted fake merchant tops the list
    assert spikes.iloc[0]["usual_per_day"] == 0
    with pytest.raises(ValueError):
        merchant_spikes(data.scored, "2026-11-30", "2026-11-01")


def test_unknown_tool(data):
    assert ToolExecutor(data).run("nope", {})[1]


def test_eval_answer_matching():
    from evals.run_eval import answer_matches

    assert answer_matches("There were 1,234 flagged payments.", 1234)
    assert answer_matches("About Rs 57,937 was the largest.", 57937.0)
    assert answer_matches("Roughly Rs 1.2 lakh", 120000)
    assert answer_matches("Lucknow had the most.", "Lucknow")
    assert not answer_matches("There were 1,200 flagged payments.", 1234)
