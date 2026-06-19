import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from utils import COLORS, fmt_currency, fmt_pct, gauge_chart

st.set_page_config(page_title="Revenue Growth", layout="wide")
st.title("💰 Revenue Growth")
st.markdown("MRR/ARR tracking, net revenue retention, and expansion metrics.")
st.markdown("---")

if "results" not in st.session_state:
    st.warning("Return to the Home page to load data.")
    st.stop()

results = st.session_state.results
rev = results["revenue"]

latest = rev.iloc[-1]
prev = rev.iloc[-2]
first = rev.iloc[0]

# --- KPIs ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Current MRR", fmt_currency(latest["mrr"]),
              delta=f"{((latest['mrr']/prev['mrr'])-1)*100:+.1f}% MoM")
with col2:
    st.metric("Current ARR", fmt_currency(latest["arr"]))
with col3:
    total_growth = ((latest["mrr"] / first["mrr"]) - 1) * 100
    months = len(rev)
    cagr = ((latest["mrr"] / first["mrr"]) ** (12 / months) - 1) * 100
    st.metric("24M MRR Growth", fmt_pct(total_growth),
              delta=f"{cagr:.1f}% annualized")
with col4:
    avg_nrr = rev["net_revenue_retention"].mean()
    st.metric("Avg Net Revenue Retention", fmt_pct(avg_nrr))

st.markdown("---")

# --- MRR/ARR Dual Line ---
fig_rev = go.Figure()
fig_rev.add_trace(go.Scatter(
    x=rev["month"], y=rev["mrr"],
    name="MRR", mode="lines+markers",
    line=dict(color=COLORS["accent"], width=2),
    marker=dict(size=5),
))
fig_rev.add_trace(go.Scatter(
    x=rev["month"], y=rev["arr"],
    name="ARR", mode="lines",
    line=dict(color=COLORS["primary"], width=2, dash="dot"),
    yaxis="y2",
))
fig_rev.update_layout(
    title="MRR & ARR Trend (24 Months)",
    plot_bgcolor="white", paper_bgcolor="white",
    height=320,
    yaxis=dict(title="MRR ($)", tickprefix="$"),
    yaxis2=dict(title="ARR ($)", tickprefix="$", overlaying="y", side="right"),
    legend=dict(orientation="h", y=1.1),
)

st.plotly_chart(fig_rev, use_container_width=True)

# --- Waterfall (latest month) ---
fig_wf = go.Figure(go.Waterfall(
    name="Revenue Bridge",
    orientation="v",
    measure=["absolute", "relative", "relative", "total"],
    x=["Starting MRR", "Expansion Revenue", "Churn Revenue Lost", "Ending MRR"],
    y=[prev["mrr"], latest["expansion_revenue"], -latest["churn_revenue"], 0],
    connector={"line": {"color": COLORS["muted"]}},
    increasing={"marker": {"color": COLORS["success"]}},
    decreasing={"marker": {"color": COLORS["danger"]}},
    totals={"marker": {"color": COLORS["primary"]}},
    text=[fmt_currency(prev["mrr"]),
          f"+{fmt_currency(latest['expansion_revenue'])}",
          f"-{fmt_currency(latest['churn_revenue'])}",
          fmt_currency(latest["mrr"])],
    textposition="outside",
))
fig_wf.update_layout(
    title=f"Revenue Waterfall — {pd.to_datetime(latest['month']).strftime('%b %Y')}",
    plot_bgcolor="white", paper_bgcolor="white",
    height=320, yaxis_tickprefix="$",
)

# --- NRR Gauge ---
nrr_val = latest["net_revenue_retention"]
fig_nrr = gauge_chart(nrr_val, 110, "Net Revenue Retention (%)")

col_a, col_b = st.columns([2, 1])
with col_a:
    st.plotly_chart(fig_wf, use_container_width=True)
with col_b:
    st.plotly_chart(fig_nrr, use_container_width=True)
    st.caption("Target: >110% NRR (world-class SaaS benchmark)")

# --- Expansion vs Churn Revenue ---
fig_exp = go.Figure()
fig_exp.add_trace(go.Bar(
    x=rev["month"], y=rev["expansion_revenue"],
    name="Expansion", marker_color=COLORS["success"],
))
fig_exp.add_trace(go.Bar(
    x=rev["month"], y=-rev["churn_revenue"],
    name="Churn Lost", marker_color=COLORS["danger"],
))
fig_exp.add_trace(go.Scatter(
    x=rev["month"],
    y=rev["expansion_revenue"] - rev["churn_revenue"],
    name="Net", mode="lines+markers",
    line=dict(color=COLORS["primary"], width=2),
))
fig_exp.update_layout(
    title="Expansion vs. Churn Revenue",
    barmode="relative",
    plot_bgcolor="white", paper_bgcolor="white",
    height=280,
    yaxis_tickprefix="$",
    legend=dict(orientation="h", y=1.1),
)

# --- MoM Growth Rate ---
rev["mrr_growth"] = rev["mrr"].pct_change() * 100
avg_growth = rev["mrr_growth"].mean()
fig_growth = px.bar(
    rev.dropna(subset=["mrr_growth"]),
    x="month", y="mrr_growth",
    title="Month-over-Month Revenue Growth",
    labels={"mrr_growth": "Growth (%)", "month": ""},
    color="mrr_growth",
    color_continuous_scale=["#E74C3C", "#F39C12", "#27AE60"],
)
fig_growth.add_hline(y=20, line_dash="dash", line_color=COLORS["primary"],
                     annotation_text="20% Target")
fig_growth.add_hline(y=avg_growth, line_dash="dot", line_color=COLORS["muted"],
                     annotation_text=f"Avg: {avg_growth:.1f}%")
fig_growth.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    height=280, coloraxis_showscale=False,
)

col_c, col_d = st.columns(2)
with col_c:
    st.plotly_chart(fig_exp, use_container_width=True)
with col_d:
    st.plotly_chart(fig_growth, use_container_width=True)
