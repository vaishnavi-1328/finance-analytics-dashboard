import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from utils import COLORS, fmt_pct, gauge_chart

st.set_page_config(page_title="Credit Analysis", layout="wide")
st.title("💳 Credit Risk Analysis")
st.markdown("Gradient Boosting classifier scoring credit applications by risk tier.")
st.markdown("---")

if "results" not in st.session_state:
    st.warning("Return to the Home page to load data.")
    st.stop()

results = st.session_state.results
credit = results["credit"]
importance = results["credit_importance"]
metrics = results["metrics"]

# --- KPIs ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Applications", f"{len(credit):,}")
with col2:
    approval_rate = credit["approved"].mean() * 100
    st.metric("Approval Rate", fmt_pct(approval_rate))
with col3:
    st.metric("Model AUC-ROC", f"{metrics['credit_auc']:.4f}")
with col4:
    high_risk_pct = (credit["risk_tier"] == "High").mean() * 100
    st.metric("High Risk Applications", fmt_pct(high_risk_pct))

st.markdown("---")

# --- Risk Tier Breakdown ---
tier_counts = credit["risk_tier"].value_counts().reset_index()
tier_counts.columns = ["risk_tier", "count"]
fig_tier = px.pie(
    tier_counts, names="risk_tier", values="count",
    title="Credit Risk Tier Distribution",
    color="risk_tier",
    color_discrete_map={"Low": COLORS["success"], "Medium": COLORS["warning"], "High": COLORS["danger"]},
    hole=0.4,
)
fig_tier.update_layout(paper_bgcolor="white", height=300)

# --- FICO vs DTI scatter ---
fig_scatter = px.scatter(
    credit, x="fico_score", y="dti_ratio",
    color="risk_tier",
    title="FICO Score vs. Debt-to-Income Ratio by Risk Tier",
    labels={"fico_score": "FICO Score", "dti_ratio": "DTI Ratio"},
    color_discrete_map={"Low": COLORS["success"], "Medium": COLORS["warning"], "High": COLORS["danger"]},
    opacity=0.6,
    hover_data=["loan_amount", "employment_years"],
)
fig_scatter.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=300)
fig_scatter.add_vline(x=700, line_dash="dot", line_color=COLORS["primary"],
                      annotation_text="FICO 700")
fig_scatter.add_hline(y=0.43, line_dash="dot", line_color=COLORS["danger"],
                      annotation_text="DTI Threshold 43%")

col_a, col_b = st.columns([1, 2])
with col_a:
    st.plotly_chart(fig_tier, use_container_width=True)
with col_b:
    st.plotly_chart(fig_scatter, use_container_width=True)

# --- Approval Rate by Month ---
credit["month"] = pd.to_datetime(credit["month"])
monthly_approval = credit.groupby("month").agg(
    approval_rate=("approved", "mean"),
    count=("approved", "count"),
).reset_index()
monthly_approval["approval_rate_pct"] = monthly_approval["approval_rate"] * 100

fig_monthly = px.line(
    monthly_approval, x="month", y="approval_rate_pct",
    title="Monthly Credit Approval Rate",
    labels={"approval_rate_pct": "Approval Rate (%)", "month": ""},
    markers=True,
    color_discrete_sequence=[COLORS["accent"]],
)
fig_monthly.add_hline(y=approval_rate, line_dash="dash", line_color=COLORS["muted"],
                      annotation_text=f"Overall avg: {approval_rate:.1f}%")
fig_monthly.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=280)

# --- Feature Importance ---
fig_imp = px.bar(
    importance, x="importance", y="feature",
    orientation="h",
    title="Feature Importance (Gradient Boosting)",
    labels={"importance": "Importance", "feature": ""},
    color="importance",
    color_continuous_scale=["#AED6F1", COLORS["primary"]],
)
fig_imp.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    height=280, coloraxis_showscale=False,
    yaxis=dict(categoryorder="total ascending"),
)

col_c, col_d = st.columns(2)
with col_c:
    st.plotly_chart(fig_monthly, use_container_width=True)
with col_d:
    st.plotly_chart(fig_imp, use_container_width=True)

# --- Approval Rate by Risk Tier ---
st.subheader("Approval Rate by Risk Tier")
tier_approval = credit.groupby("risk_tier").agg(
    total=("approved", "count"),
    approved=("approved", "sum"),
    avg_fico=("fico_score", "mean"),
    avg_dti=("dti_ratio", "mean"),
).reset_index()
tier_approval["approval_rate"] = (tier_approval["approved"] / tier_approval["total"] * 100).round(1)
tier_approval["avg_fico"] = tier_approval["avg_fico"].round(0).astype(int)
tier_approval["avg_dti"] = (tier_approval["avg_dti"] * 100).round(1)

st.dataframe(
    tier_approval.rename(columns={
        "risk_tier": "Risk Tier", "total": "Applications",
        "approved": "Approved", "approval_rate": "Approval Rate (%)",
        "avg_fico": "Avg FICO", "avg_dti": "Avg DTI (%)",
    }),
    use_container_width=True, hide_index=True,
)
