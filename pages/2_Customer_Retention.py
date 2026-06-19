import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from utils import COLORS, fmt_currency, fmt_pct

st.set_page_config(page_title="Customer Retention", layout="wide")
st.title("🔄 Customer Retention & Churn Analysis")
st.markdown("ML-powered churn prediction using Random Forest classification.")
st.markdown("---")

if "results" not in st.session_state:
    st.warning("Return to the Home page to load data.")
    st.stop()

results = st.session_state.results
churn = results["churn"]
importance = results["churn_importance"]
metrics = results["metrics"]

# --- Top KPIs ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Overall Churn Rate", fmt_pct(churn["churned"].mean() * 100))
with col2:
    high_risk = (churn["ml_churn_prob"] > 0.6).sum()
    st.metric("High-Risk Advisors (>60%)", f"{high_risk:,}")
with col3:
    st.metric("Model AUC-ROC", f"{metrics['churn_auc']:.4f}")
with col4:
    retained_aum = churn[churn["churned"] == 0]["last_aum"].sum()
    st.metric("AUM at Risk (Churned)", fmt_currency(churn[churn["churned"] == 1]["last_aum"].sum()))

st.markdown("---")

# --- Churn Probability Distribution ---
fig_dist = px.histogram(
    churn, x="ml_churn_prob",
    nbins=40,
    color="churned",
    barmode="overlay",
    title="Churn Probability Distribution",
    labels={"ml_churn_prob": "Predicted Churn Probability", "churned": "Churned"},
    color_discrete_map={0: COLORS["success"], 1: COLORS["danger"]},
    opacity=0.75,
)
fig_dist.add_vline(x=0.5, line_dash="dash", line_color=COLORS["primary"],
                   annotation_text="Decision Threshold (0.5)")
fig_dist.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=300)

# --- Feature Importance ---
fig_imp = px.bar(
    importance, x="importance", y="feature",
    orientation="h",
    title="Feature Importance (Random Forest)",
    labels={"importance": "Importance Score", "feature": ""},
    color="importance",
    color_continuous_scale=["#AED6F1", COLORS["primary"]],
)
fig_imp.update_layout(
    plot_bgcolor="white", paper_bgcolor="white",
    height=300, coloraxis_showscale=False,
    yaxis=dict(categoryorder="total ascending"),
)

col_a, col_b = st.columns(2)
with col_a:
    st.plotly_chart(fig_dist, use_container_width=True)
with col_b:
    st.plotly_chart(fig_imp, use_container_width=True)

# --- At-Risk Advisor Table ---
st.subheader("At-Risk Advisor Leaderboard")
st.caption("Advisors sorted by predicted churn probability — prioritize outreach.")

risk_df = churn.sort_values("ml_churn_prob", ascending=False).head(30).copy()
risk_df["last_aum"] = risk_df["last_aum"].apply(fmt_currency)
risk_df["ml_churn_prob"] = risk_df["ml_churn_prob"].apply(lambda x: f"{x:.1%}")
risk_df["aum_growth_pct"] = risk_df["aum_growth_pct"].apply(lambda x: f"{x:.1%}")

def color_risk(val):
    try:
        v = float(val.strip("%")) / 100
        if v > 0.6:
            return "background-color: #FADBD8"
        if v > 0.4:
            return "background-color: #FDEBD0"
        return ""
    except Exception:
        return ""

display_cols = {
    "advisor_id": "Advisor ID",
    "tier": "Tier",
    "segment": "Segment",
    "ml_churn_prob": "Churn Probability",
    "last_aum": "Current AUM",
    "aum_growth_pct": "AUM Growth",
    "support_tickets": "Support Tickets",
    "tenure_months": "Tenure (mo)",
}
styled = risk_df[list(display_cols.keys())].rename(columns=display_cols)
st.dataframe(
    styled.style.applymap(color_risk, subset=["Churn Probability"]),
    use_container_width=True, height=400,
)

# --- Churn by Segment ---
seg_churn = churn.groupby("segment").agg(
    total=("churned", "count"),
    churned=("churned", "sum"),
).reset_index()
seg_churn["churn_rate"] = seg_churn["churned"] / seg_churn["total"] * 100

fig_seg = px.bar(
    seg_churn, x="segment", y="churn_rate",
    title="Churn Rate by Customer Segment",
    labels={"churn_rate": "Churn Rate (%)", "segment": "Segment"},
    color="segment",
    color_discrete_map={
        k: COLORS.get(k, COLORS["muted"]) for k in seg_churn["segment"]
    },
)
fig_seg.update_layout(plot_bgcolor="white", paper_bgcolor="white", showlegend=False, height=280)
fig_seg.update_traces(text=seg_churn["churn_rate"].round(1).astype(str) + "%",
                      textposition="outside")

# --- Churn by Tier ---
tier_churn = churn.groupby("tier").agg(
    total=("churned", "count"),
    churned=("churned", "sum"),
).reset_index()
tier_churn["churn_rate"] = tier_churn["churned"] / tier_churn["total"] * 100

fig_tier = px.funnel(
    tier_churn.sort_values("total", ascending=False),
    x="total", y="tier",
    title="Advisor Count & Churn by Tier",
    labels={"total": "Total Advisors", "tier": "Tier"},
    color="churn_rate",
    color_continuous_scale=["#D5F5E3", "#E74C3C"],
)
fig_tier.update_layout(plot_bgcolor="white", paper_bgcolor="white", height=280)

col_c, col_d = st.columns(2)
with col_c:
    st.plotly_chart(fig_seg, use_container_width=True)
with col_d:
    st.plotly_chart(fig_tier, use_container_width=True)
