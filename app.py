"""Plotly Dash app: fraud overview, flag queue with case notes, ask-the-agent chat, model performance.

Run locally:   python app.py            (then open http://127.0.0.1:8050)
Production:    gunicorn app:server -b 0.0.0.0:7860
"""

from __future__ import annotations

import os
import uuid
from collections import OrderedDict

import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, callback_context, dash_table, dcc, html, no_update
from dotenv import load_dotenv

from agent import RULES, create_agent, get_provider, has_api_key, load_dataset, make_completer, model_name
from agent.explain import build_case, explain_with_llm, template_explanation
from agent.providers import friendly_error
from agent.tools import merchant_spikes

load_dotenv()
DATA = load_dataset()
S = DATA.scored
SPIKE_BASE = DATA.with_lookback
PROVIDER = get_provider()
MIN_DATE, MAX_DATE = S["timestamp"].min().date(), S["timestamp"].max().date()

# Chart colours: the default palette from the dataviz guide (light theme).
FONT = "system-ui, -apple-system, Segoe UI, Roboto, sans-serif"
BLUE, ORANGE, INK, INK_2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
RULE_TITLES = {r.code: r.title for r in RULES}
EXAMPLES = [
    "Which merchants had a spike in payments this week?",
    "How many payments were flagged on Diwali week compared with the week before?",
    "Which cities have the highest share of flagged payments?",
    "Show the 5 riskiest payments in November and why they were flagged.",
    "Which rule fires most often between midnight and 5 AM?",
]
AGENTS: OrderedDict[str, object] = OrderedDict()  # one conversation per browser tab, oldest dropped first
MAX_SESSIONS = 50

app = Dash(__name__, title="UPI Fraud & Anomaly Agent", suppress_callback_exceptions=True)
server = app.server  # for gunicorn


# ---------- helpers
def rupees(x: float) -> str:
    if x >= 1e7:
        return f"Rs {x / 1e7:.2f} cr"
    if x >= 1e5:
        return f"Rs {x / 1e5:.1f} lakh"
    return f"Rs {x:,.0f}"


def filtered(start, end) -> pd.DataFrame:
    df = S
    if start:
        df = df[df["timestamp"] >= pd.Timestamp(start)]
    if end:
        df = df[df["timestamp"] < pd.Timestamp(end) + pd.Timedelta(days=1)]
    return df


def flagged_view(df: pd.DataFrame, rules, min_risk) -> pd.DataFrame:
    f = df[(df["flagged"] == 1) & (df["risk_score"] >= (min_risk or 0))]
    if rules:
        f = f[f["rules_hit"].apply(lambda s: any(r in s.split(",") for r in rules))]
    return f


def short_rules(codes: str) -> str:
    titles = [RULE_TITLES.get(c, c) for c in codes.split(",") if c]
    if not titles:
        return "Anomaly model"
    return titles[0] + (f" +{len(titles) - 1} more" if len(titles) > 1 else "")


def base_layout(fig: go.Figure, title: str, height: int = 280) -> go.Figure:
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": INK}, "x": 0, "xanchor": "left"},
        height=height, margin={"l": 48, "r": 16, "t": 40, "b": 36},
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", font={"color": INK_2, "size": 12},
        showlegend=False, hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}},
        bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, ticks="")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def kpi(label: str, value: str, note: str = "") -> html.Div:
    return html.Div(className="kpi", children=[
        html.Div(label, className="kpi-label"), html.Div(value, className="kpi-value"),
        html.Div(note, className="kpi-note")])


# ---------- layout
controls = html.Div(className="controls", children=[
    html.Div([html.Label("Dates"), dcc.DatePickerRange(
        id="dates", min_date_allowed=MIN_DATE, max_date_allowed=MAX_DATE, start_date=MIN_DATE, end_date=MAX_DATE,
        display_format="D MMM YYYY")]),
    html.Div(className="grow", children=[html.Label("Rules"), dcc.Dropdown(
        id="rules", multi=True, placeholder="All rules",
        options=[{"label": r.title, "value": r.code} for r in RULES])]),
    html.Div(style={"width": "220px"}, children=[html.Label("Minimum risk score"), dcc.Slider(
        id="min-risk", min=0, max=1, step=0.05, value=0, marks={0: "0", 0.5: "0.5", 1: "1"},
        tooltip={"placement": "bottom"})]),
])

overview_tab = html.Div([
    html.Div(id="kpis", className="kpis"),
    html.Div(className="grid2", children=[
        dcc.Graph(id="daily-payments", config={"displayModeBar": False}),
        dcc.Graph(id="daily-flags", config={"displayModeBar": False}),
        dcc.Graph(id="by-rule", config={"displayModeBar": False}),
        dcc.Graph(id="by-hour", config={"displayModeBar": False}),
    ]),
    html.H3("Merchant spikes in the selected dates"),
    html.P("Payments per day compared with the merchant's usual level in the 14 days before. "
           "New merchants count as a spike from zero.", className="muted"),
    html.Div(id="spikes"),
])

queue_tab = html.Div(className="queue", children=[
    html.Div(className="queue-table", children=[
        html.P("Flagged payments, riskiest first. Click a row to open its case.", className="muted"),
        dash_table.DataTable(
            id="flag-table", page_size=15, sort_action="native", row_selectable="single",
            columns=[{"name": n, "id": i} for n, i in [
                ("Txn", "txn_id"), ("Time", "time"), ("Payer", "payer_vpa"), ("Payee", "payee_vpa"),
                ("Amount (Rs)", "amount"), ("Risk", "risk_score"), ("Rules", "rules")]],
            style_cell={"fontFamily": FONT, "fontSize": 13, "padding": "6px", "textAlign": "left"},
            style_header={"fontWeight": 600, "backgroundColor": "#f9f9f9"},
            style_table={"overflowX": "auto"},
        ),
    ]),
    html.Div(className="case", children=[
        html.Div(id="case-note", children=html.P("Select a flagged payment to see why it was flagged.", className="muted")),
        html.Button("Write AI case note", id="ai-note-btn", className="btn", n_clicks=0),
        dcc.Loading(html.Div(id="ai-note")),
    ]),
])

ask_tab = html.Div(className="ask", children=[
    html.P(f"Ask about the payments in plain English. The agent writes SQL, looks up cases and checks merchant "
           f"spikes, then answers with numbers. Model: {model_name(PROVIDER)}.", className="muted"),
    html.Div(className="chips", children=[html.Button(q, id={"type": "example", "i": i}, className="chip") for i, q in enumerate(EXAMPLES)]),
    dcc.Textarea(id="question", placeholder="e.g. Which merchants had a spike this week?", className="question"),
    html.Div(className="row", children=[
        html.Button("Ask", id="ask-btn", className="btn primary", n_clicks=0),
        html.Button("New conversation", id="reset-btn", className="btn", n_clicks=0),
    ]),
    dcc.Loading(html.Div(id="answer")),
])


def performance_tab() -> html.Div:
    m = DATA.metrics
    det = pd.DataFrame(m["detectors"])[["detector", "threshold", "precision", "recall", "f1", "tp", "fp", "fn", "incident_recall"]]
    scen = pd.DataFrame(m["by_scenario"])
    rules = pd.DataFrame(m["by_rule"]).assign(rule=lambda d: d["rule"].map(RULE_TITLES))
    fig = go.Figure(go.Bar(
        x=scen["txn_recall"], y=scen["scenario"].str.replace("_", " "), orientation="h", marker_color=BLUE,
        text=[f"{v:.0%}" for v in scen["txn_recall"]], textposition="outside",
        hovertemplate="%{y}: %{x:.0%} of fraud payments caught<extra></extra>"))
    base_layout(fig, "Share of fraud payments caught, by scenario (Oct-Nov)", 260)
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%")

    def table(df):
        return dash_table.DataTable(data=df.to_dict("records"), columns=[{"name": c.replace("_", " "), "id": c} for c in df.columns],
                                    style_cell={"fontFamily": FONT, "fontSize": 13, "padding": "6px", "textAlign": "left"},
                                    style_header={"fontWeight": 600, "backgroundColor": "#f9f9f9"})
    return html.Div([
        html.P(f"Tested on {m['test_transactions']:,} payments from {m['test_period']} containing {m['test_fraud_transactions']} "
               f"fraud payments in {m['test_fraud_incidents']} incidents. Each detector's threshold is the one with the best "
               "F1 on 15-30 Sep; none of them saw Oct-Nov while being tuned. Labels come from the synthetic "
               "data generator; the agent and the flag queue never see them.", className="muted"),
        table(det),
        dcc.Graph(figure=fig, config={"displayModeBar": False}),
        html.H3("Precision of each rule on its own"),
        table(rules),
    ])


app.layout = html.Div(className="page", children=[
    dcc.Store(id="session-id", storage_type="session"),
    html.Header(children=[
        html.H1("UPI Fraud & Anomaly Agent"),
        html.P("Rules + Isolation Forest flag suspicious UPI payments, an LLM explains each flag, and you can ask "
               "questions in plain English. All data is synthetic: no real people, accounts or banks.", className="muted"),
        html.P(f"AI features: {'on' if has_api_key(PROVIDER) else 'off (set GEMINI_API_KEY to turn them on)'}"
               f" | flag threshold {DATA.threshold:.2f}", className="status"),
    ]),
    controls,
    dcc.Tabs(id="tabs", value="overview", children=[
        dcc.Tab(label="Overview", value="overview", children=overview_tab),
        dcc.Tab(label="Flag queue", value="queue", children=queue_tab),
        dcc.Tab(label="Ask the agent", value="ask", children=ask_tab),
        dcc.Tab(label="Model performance", value="perf", children=performance_tab()),
    ]),
    html.Footer("Built with Plotly Dash, scikit-learn and Gemini / Claude. Synthetic data, for demonstration only."),
])


# ---------- callbacks
@app.callback(
    Output("kpis", "children"), Output("daily-payments", "figure"), Output("daily-flags", "figure"),
    Output("by-rule", "figure"), Output("by-hour", "figure"), Output("spikes", "children"), Output("flag-table", "data"),
    Input("dates", "start_date"), Input("dates", "end_date"), Input("rules", "value"), Input("min-risk", "value"))
def update_overview(start, end, rules, min_risk):
    df = filtered(start, end)
    fl = flagged_view(df, rules, min_risk)
    ok = df[df["status"] == "SUCCESS"]
    kpis = [
        kpi("Payments", f"{len(df):,}", f"{rupees(ok['amount_inr'].sum())} sent"),
        kpi("Flagged", f"{len(fl):,}", f"{len(fl) / max(len(df), 1):.2%} of payments"),
        kpi("Value flagged", rupees(fl["amount_inr"].sum()), "held for review"),
        kpi("Accounts involved", f"{pd.concat([fl['payer_vpa'], fl['payee_vpa']]).nunique():,}", "payers and payees"),
    ]

    day = df.groupby(df["timestamp"].dt.date).size()
    f1 = go.Figure(go.Bar(x=day.index, y=day.values, marker_color=BLUE, hovertemplate="%{x|%a %d %b}: %{y:,} payments<extra></extra>"))
    base_layout(f1, "Payments per day")

    fday = fl.groupby(fl["timestamp"].dt.date).size().reindex(day.index, fill_value=0)
    f2 = go.Figure(go.Bar(x=fday.index, y=fday.values, marker_color=ORANGE, hovertemplate="%{x|%a %d %b}: %{y} flagged<extra></extra>"))
    base_layout(f2, "Flagged payments per day")

    counts = pd.Series([c for s in fl["rules_hit"] for c in s.split(",") if c]).value_counts().sort_values()
    f3 = go.Figure(go.Bar(x=counts.values, y=[RULE_TITLES.get(c, c) for c in counts.index], orientation="h", marker_color=BLUE,
                          hovertemplate="%{y}: %{x} flagged payments<extra></extra>"))
    base_layout(f3, "Flagged payments by rule (a payment can hit several)", 320)
    f3.update_layout(margin={"l": 210})

    share = (df.assign(h=df["timestamp"].dt.hour, f=df["txn_id"].isin(fl["txn_id"]))
               .groupby("h")["f"].mean().reindex(range(24), fill_value=0))
    f4 = go.Figure(go.Bar(x=list(share.index), y=share.values, marker_color=BLUE,
                          hovertemplate="%{x}:00: %{y:.2%} of payments flagged<extra></extra>"))
    base_layout(f4, "Share of payments flagged, by hour of day", 320)
    f4.update_yaxes(tickformat=".1%")
    f4.update_xaxes(dtick=3)

    sp = merchant_spikes(SPIKE_BASE, str(start)[:10], str(end)[:10], "P2M", 8) if start and end else pd.DataFrame()
    spikes = dash_table.DataTable(
        data=sp.to_dict("records"), columns=[{"name": c.replace("_", " "), "id": c} for c in sp.columns],
        style_cell={"fontFamily": FONT, "fontSize": 13, "padding": "6px", "textAlign": "left"},
        style_header={"fontWeight": 600, "backgroundColor": "#f9f9f9"}) if not sp.empty else html.P("No spikes.", className="muted")

    table = fl.sort_values("risk_score", ascending=False).head(500)
    rows = [{"txn_id": r.txn_id, "time": f"{r.timestamp:%d %b %H:%M}", "payer_vpa": r.payer_vpa, "payee_vpa": r.payee_vpa,
             "amount": f"{r.amount_inr:,.0f}", "risk_score": f"{r.risk_score:.2f}",
             "rules": short_rules(r.rules_hit)}
            for r in table.itertuples()]
    return kpis, f1, f2, f3, f4, spikes, rows


@app.callback(Output("case-note", "children"), Output("ai-note", "children", allow_duplicate=True),
              Input("flag-table", "selected_rows"), State("flag-table", "data"), prevent_initial_call=True)
def show_case(selected, data):
    if not selected:
        return no_update, no_update
    rows = data or []
    txn = rows[selected[0]]["txn_id"] if selected[0] < len(rows) else None
    case = build_case(DATA, txn) if txn else None
    if case is None:
        return html.P("Case not found."), ""
    return [html.H3(f"Case {case['txn_id']}"), dcc.Markdown(template_explanation(case))], ""


@app.callback(Output("ai-note", "children"), Input("ai-note-btn", "n_clicks"),
              State("flag-table", "selected_rows"), State("flag-table", "data"), prevent_initial_call=True)
def ai_note(_, selected, data):
    if not selected or not data:
        return html.P("Select a payment first.", className="muted")
    if not has_api_key(PROVIDER):
        return html.P("Set GEMINI_API_KEY (or ANTHROPIC_API_KEY with LLM_PROVIDER=anthropic) to write AI case notes.", className="muted")
    case = build_case(DATA, data[selected[0]]["txn_id"])
    try:
        note = explain_with_llm(case, make_completer(PROVIDER))
    except Exception as exc:  # show a friendly message, not a stack trace
        return html.P(friendly_error(exc), className="error")
    return html.Div(className="ai", children=[html.H4(f"AI case note ({model_name(PROVIDER)})"), dcc.Markdown(note)])


@app.callback(Output("question", "value"), Input({"type": "example", "i": ALL}, "n_clicks"), prevent_initial_call=True)
def use_example(_):
    trig = callback_context.triggered_id
    return EXAMPLES[trig["i"]] if trig else no_update


@app.callback(Output("session-id", "data"), Input("session-id", "data"))
def ensure_session(sid):
    return sid or uuid.uuid4().hex


@app.callback(Output("answer", "children"), Input("ask-btn", "n_clicks"), Input("reset-btn", "n_clicks"),
              State("question", "value"), State("session-id", "data"), prevent_initial_call=True)
def ask(_, __, question, sid):
    sid = sid or "default"
    if callback_context.triggered_id == "reset-btn":
        AGENTS.pop(sid, None)
        return html.P("Started a new conversation.", className="muted")
    if not (question or "").strip():
        return html.P("Type a question first.", className="muted")
    if not has_api_key(PROVIDER):
        return html.P("The agent needs an API key: set GEMINI_API_KEY (free at aistudio.google.com/apikey).", className="muted")
    agent = AGENTS.get(sid)
    if agent is None:
        agent = create_agent(DATA, PROVIDER)
        AGENTS[sid] = agent
        while len(AGENTS) > MAX_SESSIONS:
            AGENTS.popitem(last=False)
    AGENTS.move_to_end(sid)
    try:
        result = agent.ask(question.strip())
    except Exception as exc:
        return html.P(friendly_error(exc), className="error")
    steps = [html.Li([html.Code(q.purpose or "query"), html.Pre(q.sql)]) for q in result.queries]
    return html.Div(className="ai", children=[
        dcc.Markdown(result.answer),
        html.Details([html.Summary(f"How the agent got this ({len(result.tool_calls)} tool calls, {result.model})"),
                      html.Ul(steps or [html.Li("No SQL needed.")])]),
    ])


if __name__ == "__main__":
    app.run(debug=os.getenv("DASH_DEBUG") == "1", host="127.0.0.1", port=int(os.getenv("PORT", "8050")))
