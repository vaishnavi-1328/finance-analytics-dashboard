import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from utils import COLORS, fmt_pct, gauge_chart

st.set_page_config(page_title="Operational SLAs", layout="wide")
st.title("⏱️ Operational SLAs")
st.markdown("Monitoring onboarding, support response, and billing quality SLAs.")
st.markdown("---")

if "results" not in st.session_state:
    st.warning("Return to the Home page to load data.")
    st.stop()

results = st.session_state.results
sla = results["sla"]
sla["month"] = pd.to_datetime(sla["month"])

latest = sla.iloc[-1]
SLA_TARGETS = {
    "onboarding_days": 10,
    "support_hours": 24,
    "billing_error_rate": 2.0,
}

# --- KPI Row ---
col1, col2, col3 = st.columns(3)
with col1:
    delta_ob = latest["avg_onboarding_days"] - sla.iloc[-2]["avg_onboarding_days"]
    st.metric("Avg Onboarding Days",
              f"{latest['avg_onboarding_days']:.1f} days",
              delta=f"{delta_ob:+.1f}d vs prev month",
              delta_color="inverse")
with col2:
    delta_sup = latest["avg_support_hours"] - sla.iloc[-2]["avg_support_hours"]
    st.metric("Avg Support Resolution",
              f"{latest['avg_support_hours']:.1f} hours",
              delta=f"{delta_sup:+.1f}h vs prev month",
              delta_color="inverse")
with col3:
    delta_bill = latest["billing_error_rate"] - sla.iloc[-2]["billing_error_rate"]
    st.metric("Billing Error Rate",
              fmt_pct(latest["billing_error_rate"]),
              delta=f"{delta_bill:+.2f}pp vs prev month",
              delta_color="inverse")

st.markdown("---")

# --- Gauge Row ---
g1, g2, g3 = st.columns(3)
with g1:
    # Onboarding: % of advisors onboarded within 10 days
    fig = gauge_chart(latest["pct_onboarding_met"], 80, "Onboarding SLA Compliance (%)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Target: ≥80% onboarded within 10 days")
with g2:
    fig = gauge_chart(latest["pct_support_met"], 90, "Support SLA Compliance (%)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Target: ≥90% tickets resolved within 24 hours")
with g3:
    fig = gauge_chart(latest["pct_billing_met"], 98, "Billing Accuracy (%)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Target: ≥98% invoices error-free")

# --- SLA Trend Lines ---
fig_trend = go.Figure()
fig_trend.add_trace(go.Scatter(
    x=sla["month"], y=sla["pct_onboarding_met"],
    name="Onboarding SLA %", mode="lines+markers",
    line=dict(color=COLORS["accent"], width=2),
))
fig_trend.add_trace(go.Scatter(
    x=sla["month"], y=sla["pct_support_met"],
    name="Support SLA %", mode="lines+markers",
    line=dict(color=COLORS["success"], width=2),
))
fig_trend.add_trace(go.Scatter(
    x=sla["month"], y=sla["pct_billing_met"],
    name="Billing Accuracy %", mode="lines+markers",
    line=dict(color=COLORS["warning"], width=2),
))
fig_trend.add_hline(y=90, line_dash="dash", line_color=COLORS["muted"],
                    annotation_text="90% baseline target")
fig_trend.update_layout(
    title="SLA Compliance Trends (24 Months)",
    plot_bgcolor="white", paper_bgcolor="white",
    height=320,
    yaxis=dict(title="Compliance (%)", range=[50, 105]),
    legend=dict(orientation="h", y=1.12),
)

st.plotly_chart(fig_trend, use_container_width=True)

# --- Average Days/Hours Trend ---
col_a, col_b = st.columns(2)

with col_a:
    fig_ob = px.line(
        sla, x="month", y="avg_onboarding_days",
        title="Avg Onboarding Time (Days)",
        labels={"avg_onboarding_days": "Days", "month": ""},
        markers=True,
        color_discrete_sequence=[COLORS["accent"]],
    )
    fig_ob.add_hline(y=10, line_dash="dash", line_color=COLORS["danger"],
                     annotation_text="Target: 10 days")
    fig_ob.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=280)
    st.plotly_chart(fig_ob, use_container_width=True)

with col_b:
    fig_sup = px.line(
        sla, x="month", y="avg_support_hours",
        title="Avg Support Resolution Time (Hours)",
        labels={"avg_support_hours": "Hours", "month": ""},
        markers=True,
        color_discrete_sequence=[COLORS["success"]],
    )
    fig_sup.add_hline(y=24, line_dash="dash", line_color=COLORS["danger"],
                      annotation_text="Target: 24 hours")
    fig_sup.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=280)
    st.plotly_chart(fig_sup, use_container_width=True)

# --- Billing Error Rate Trend ---
fig_bill = px.area(
    sla, x="month", y="billing_error_rate",
    title="Billing Error Rate (%) — Monthly",
    labels={"billing_error_rate": "Error Rate (%)", "month": ""},
    color_discrete_sequence=[COLORS["danger"]],
)
fig_bill.add_hline(y=2, line_dash="dash", line_color=COLORS["primary"],
                   annotation_text="Target: <2%")
fig_bill.update_traces(fillcolor="rgba(231,76,60,0.1)")
fig_bill.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=250)
st.plotly_chart(fig_bill, use_container_width=True)

# --- SLA Summary Table ---
st.subheader("SLA Performance by Month")
display_sla = sla.copy()
display_sla["month"] = display_sla["month"].dt.strftime("%b %Y")
display_sla = display_sla.rename(columns={
    "month": "Month",
    "avg_onboarding_days": "Avg Onboarding (d)",
    "pct_onboarding_met": "Onboarding SLA %",
    "avg_support_hours": "Avg Support (h)",
    "pct_support_met": "Support SLA %",
    "billing_error_rate": "Billing Error %",
    "pct_billing_met": "Billing Accuracy %",
}).sort_values("Month", ascending=False)

st.dataframe(display_sla, use_container_width=True, hide_index=True, height=350)
