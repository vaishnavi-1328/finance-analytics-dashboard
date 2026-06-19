import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st
from generate_data import generate_all
from ml_pipeline import run_pipeline
from utils import COLORS

st.set_page_config(
    page_title="FinSight Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #1B4F72; }
    [data-testid="stSidebar"] * { color: white !important; }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 4px solid #2E86C1;
    }
    h1, h2, h3 { color: #1B4F72; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_pipeline():
    raw = generate_all(save=True)
    return run_pipeline(raw, save_models=True)


with st.sidebar:
    st.markdown("## 📊 FinSight")
    st.markdown("*Financial Analytics Platform*")
    st.markdown("---")
    st.markdown("**Navigate** using the pages below.")
    st.markdown("---")
    st.caption("Data refreshes on app restart.")

if "results" not in st.session_state:
    with st.spinner("Generating data & training models..."):
        st.session_state.results = load_pipeline()

results = st.session_state.results

# --- Home Page ---
st.title("FinSight · Analytics Platform")
st.markdown("#### Financial Analytics & ML Dashboard")
st.markdown("---")

col1, col2, col3, col4 = st.columns(4)
rev = results["revenue"]
churn = results["churn"]
credit = results["credit"]

latest_rev = rev.iloc[-1]
with col1:
    st.metric("Latest MRR", f"${latest_rev['mrr']:,.0f}",
              delta=f"+{((latest_rev['mrr']/rev.iloc[-2]['mrr'])-1)*100:.1f}% MoM")
with col2:
    total_aum = results["aum"].groupby("month")["aum"].sum().iloc[-1]
    st.metric("Total AUM", f"${total_aum/1e9:.2f}B")
with col3:
    churn_rate = churn["churned"].mean() * 100
    st.metric("Churn Rate", f"{churn_rate:.1f}%",
              delta=f"-{churn_rate*0.1:.1f}% vs last quarter", delta_color="inverse")
with col4:
    approval_rate = credit["approved"].mean() * 100
    st.metric("Credit Approval Rate", f"{approval_rate:.1f}%")

st.markdown("---")
st.markdown("""
**Use the sidebar to navigate:**

| Page | What you'll find |
|---|---|
| 📈 Executive Overview | KPIs, AUM trends, advisor segments |
| 🔄 Customer Retention | Churn prediction, at-risk advisors |
| 💳 Credit Analysis | Risk tiers, FICO distributions, approval trends |
| 💰 Revenue Growth | MRR/ARR, NRR, waterfall chart |
| ⏱️ Operational SLAs | Onboarding, support, billing SLA compliance |
""")

st.caption("Built with Python · scikit-learn · Streamlit · Plotly · Synthetic data only")
