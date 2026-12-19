# UPI Fraud & Anomaly Agent

An AI agent that watches UPI payments, flags suspicious ones with fraud rules and an anomaly model,
**explains each flag like a fraud analyst would**, and answers questions in plain English, such as
*"Which merchants had a spike this week?"*

Built with Python, scikit-learn, Plotly Dash and Gemini (or Claude), with a Tableau Public dashboard
for the BI view. All data is synthetic: no real people, accounts or banks.

**Live app:** [upi-fraud-agent.onrender.com](https://upi-fraud-agent.onrender.com/) (free plan: the first visit can take a minute to wake up) &nbsp;|&nbsp; **Tableau Public dashboard:** _add link here_

![Overview](docs/overview.png)

## Results

Tested on 126,274 payments from Oct-Nov 2026 containing 992 fraud payments in 92 fraud incidents.
Every threshold was chosen on 15-30 Sep, so the test months were never used for tuning.

| Detector | Precision | Recall | F1 | Incidents caught |
|---|---|---|---|---|
| Rules only | 99.2% | 83.0% | 0.903 | 100% |
| Isolation Forest only | 55.8% | 43.4% | 0.489 | 99% |
| **Combined (what the app uses)** | **97.1%** | **86.3%** | **0.914** | **100%** |

- 882 payments flagged out of 126,274 (0.7%), so an analyst queue stays manageable.
- The rules give precision; the anomaly model adds recall on payments no single rule catches.
- Every one of the 92 fraud incidents had at least one payment flagged. Recall per payment is
  lower for "test payment then large" (41%), because the Rs 1 test payments themselves look harmless.

**The LLM agent** (Gemini 3.8 Flash, first 4 questions and 4 case notes, run on 2026-12-19):

| Check | Result |
|---|---|
| Q&A accuracy: the answer contains the number or name that SQL computes | 100% (4/4) |
| Case notes that use only numbers from the case file | 75% (3/4) |

This is a small sample on the free Gemini tier, so treat it as a smoke test rather than a benchmark.

Run `python -m evals.run_eval` to reproduce the detector numbers (they can move by a few tenths of a
percent between library versions). Add `--agent` to score the LLM on all 8 questions and 10 case notes.

## What it does

1. **Detects.** Each payment gets behaviour features that only look at the past (payments in the
   last 10 minutes, amount vs the account's usual, new payee, new device, odd hour, failed PINs,
   payee VPA age, first-time senders, money received in the last 24 hours). Eleven rules and an
   Isolation Forest combine into a 0-1 risk score.
2. **Explains.** For any flagged payment the agent builds a case file (the evidence with numbers,
   the payer's baseline, recent payments) and writes a short analyst note: verdict, why, a possible
   innocent explanation and a recommended action. Without an API key a rule-based note is shown.
3. **Answers questions.** A tool-using agent with three tools: read-only SQL over the payments,
   a case-file lookup, and a merchant-spike finder. It shows the SQL it ran.
4. **Dashboards.** A Dash app (overview, flag queue, ask the agent, model performance) and CSV
   extracts plus a guide for a Tableau Public dashboard.

![Flag queue](docs/flag-queue.png)

### The fraud patterns

The synthetic data has 181,000 payments from 2,500 users and 350 merchants over Sep-Nov 2026,
including a Diwali spike, salary-day spikes, night owls and legit new phones, so the detector also has
to cope with normal unusual behaviour. Five fraud scenarios are planted, based on patterns NPCI and
banks warn about:

| Scenario | What happens | Rules that catch it |
|---|---|---|
| Account takeover | New device, failed PINs, burst of transfers to new payees, often at night | Payment burst, Failed PIN on new device, New device high amount |
| Collect-request scam | Fake "refund" or "KYC" collect request, approved by the victim | Large payment to a brand-new VPA, Collect request from stranger |
| Test then big | Rs 1 test payment, then a large one minutes later | Test payment then large |
| Fake merchant | New merchant suddenly paid by dozens of first-time customers | New merchant spike |
| Mule cash-out | Account receives many credits, then forwards them quickly | Many new senders, Money in money out |

## How it works

```
synthetic UPI data ──> features (past only) ──> 11 rules ────────┐
                                          └──> Isolation Forest ─┴─> risk score ──> flag queue
                                                                                        │
             question ──> LLM agent ──> run_sql / get_transaction / merchant_spikes ──> answer
             flagged payment ──> case file ──> LLM ──> analyst note
```

- `agent/data_gen.py` generates the data (seeded, so it is the same every run).
- `agent/detect.py` features, rules, Isolation Forest, risk score and threshold tuning.
- `agent/metrics.py` precision, recall, F1 and incident recall.
- `agent/explain.py` case files and analyst notes.
- `agent/tools.py`, `agent/agent.py` (Claude), `agent/gemini_agent.py` (Gemini): the Q&A agent.
- `app.py` the Dash app. `ask.py` the same from the terminal.
- `scripts/export_tableau.py` and `tableau/` the BI extracts and guide.

Design choices worth knowing:
- **No label leakage.** Features only use earlier payments (a test checks this), the model is
  unsupervised, and the agent's database has no fraud labels.
- **Honest evaluation.** Sep 1-14 warms up the features, Sep 15-30 is for fitting and tuning,
  Oct-Nov is the test.
- **Safe SQL.** The agent's SQL runs on an in-memory SQLite copy with an authorizer that only allows reads.
- **Grounded explanations.** The model only sees the case file and is told to use only its numbers;
  the eval counts any number in a note that isn't in the case file.

## Run it

```bash
git clone https://github.com/madhumitha86/upi-fraud-agent.git
cd upi-fraud-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # then paste a free Gemini key from aistudio.google.com/apikey
python app.py           # open http://127.0.0.1:8050
```

The first start generates and scores the data (about 20 seconds) and caches it in `data/`.
The dashboard, flag queue and rule-based notes work without a key; the chat and AI notes need one.

From the terminal:

```bash
python ask.py "Which merchants had a spike this week?"
python ask.py --explain T0166617
python -m evals.run_eval            # detector metrics
python -m evals.run_eval --agent    # + LLM Q&A accuracy and explanation faithfulness
python -m pytest -q                 # 31 tests, no API key needed
```

To use Claude instead of Gemini, set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env`.

## Deploy (free) on Render

The repo has a `render.yaml` blueprint, so deploying is a few clicks:

1. Sign up at render.com with your GitHub account.
2. **New > Blueprint**, pick this repo, and paste your Gemini key when it asks for `GEMINI_API_KEY`.
3. Wait for the first build (about 5 minutes). The app is then live at `https://upi-fraud-agent.onrender.com`
   (or similar).

On the free plan the app sleeps after 15 minutes without visitors, and the first visit after that
takes about a minute to wake it up. A `Dockerfile` is also included for any container host.

## Tableau Public dashboard

`tableau/` has seven clean CSV extracts (daily summary, flagged payments with evidence, rule hits,
hour-by-weekday profile, merchant daily, model performance, scenario recall) and
[TABLEAU_GUIDE.md](tableau/TABLEAU_GUIDE.md) with the sheets to build and how to publish.

## Limitations

- The data is synthetic, so the patterns are cleaner than real fraud. In particular, every fraud
  payee VPA is new, which makes "brand-new VPA" rules look better than they would in production.
- Real systems would add device fingerprints, location, account age, KYC and network features, and
  would train a supervised model on investigated cases. Rules plus an anomaly model is a common
  starting point when labels are scarce.

## License

MIT
