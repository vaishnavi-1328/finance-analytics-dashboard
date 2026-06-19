import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from utils import COLORS, fmt_currency, fmt_pct

st.set_page_config(page_title="Executive Overview", layout="wide")
st.title("📈 Executive Overview")
st.markdown("Top-line metrics and company health at a glance.")
st.markdown("---")

if "results" not in st.session_state:
    st.warning("Return to the Home page to load data.")
    st.stop()

results = st.session_state.results
rev = results["revenue"]
aum_ts = results["aum"]
churn = results["churn"]

# --- KPI Row ---
col1, col2, col3, col4 = st.columns(4)
latest = rev.iloc[-1]
prev = rev.iloc[-2]

with col1:
    mrr_delta = ((latest["mrr"] / prev["mrr"]) - 1) * 100
    st.metric("Monthly Recurring Revenue", fmt_currency(latest["mrr"]),
              delta=f"{mrr_delta:+.1f}% MoM")
with col2:
    st.metric("Annual Run Rate", fmt_currency(latest["arr"]))
with col3:
    nrr = latest["net_revenue_retention"]
    st.metric("Net Revenue Retention", fmt_pct(nrr),
              delta=f"{nrr - 100:+.1f}pp vs 100%")
with col4:
    active = latest["active_advisors"]
    st.metric("Active Advisors", f"{active:,}")

st.markdown("---")

# --- AUM Trend ---
monthly_aum = aum_ts.groupby("month")["aum"].sum().reset_index()
monthly_aum["aum_b"] = monthly_aum["aum"] / 1e9

fig_aum = px.area(
    monthly_aum, x="month", y="aum_b",
    title="Total AUM Under Management (24 Months)",
    labels={"aum_b": "AUM ($B)", "month": ""},
    color_discrete_sequence=[COLORS["accent"]],
)
fig_aum.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    showlegend=False, height=320,
    yaxis_tickprefix="$", yaxis_ticksuffix="B",
)
fig_aum.update_traces(fillcolor="rgba(46,134,193,0.15)", line_color=COLORS["accent"])

# --- Segment Donut ---
seg_counts = churn["segment"].value_counts().reset_index()
seg_counts.columns = ["segment", "count"]
colors_list = [COLORS.get(s, COLORS["muted"]) for s in seg_counts["segment"]]

fig_seg = go.Figure(go.Pie(
    labels=seg_counts["segment"],
    values=seg_counts["count"],
    hole=0.5,
    marker_colors=colors_list,
))
fig_seg.update_layout(
    title="Advisor Segments",
    height=320,
    paper_bgcolor="white",
    legend=dict(orientation="h", y=-0.1),
)

col_a, col_b = st.columns([2, 1])
with col_a:
    st.plotly_chart(fig_aum, use_container_width=True)
with col_b:
    st.plotly_chart(fig_seg, use_container_width=True)

# --- MoM Growth Rate ---
rev["mrr_growth"] = rev["mrr"].pct_change() * 100
fig_growth = px.bar(
    rev.dropna(subset=["mrr_growth"]),
    x="month", y="mrr_growth",
    title="MoM Revenue Growth Rate (%)",
    labels={"mrr_growth": "Growth %", "month": ""},
    color="mrr_growth",
    color_continuous_scale=["#E74C3C", "#F39C12", "#27AE60"],
)
fig_growth.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    height=280, coloraxis_showscale=False,
)
fig_growth.add_hline(y=20, line_dash="dash", line_color=COLORS["primary"],
                     annotation_text="20% Target")

# --- AUM by Tier ---
tier_aum = aum_ts.groupby("tier")["aum"].sum().reset_index()
fig_tier = px.bar(
    tier_aum, x="tier", y="aum",
    title="Total AUM by Advisor Tier",
    labels={"aum": "AUM ($)", "tier": ""},
    color="tier",
    color_discrete_map={
        "Enterprise": COLORS["primary"],
        "Premium": COLORS["accent"],
        "Growth": COLORS["warning"],
        "Starter": COLORS["danger"],
    },
)
fig_tier.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    height=280, showlegend=False,
    yaxis_tickprefix="$",
)

col_c, col_d = st.columns(2)
with col_c:
    st.plotly_chart(fig_growth, use_container_width=True)
with col_d:
    st.plotly_chart(fig_tier, use_container_width=True)
