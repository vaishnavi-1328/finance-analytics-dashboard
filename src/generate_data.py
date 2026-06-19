import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
RNG = np.random.default_rng(42)

N_ADVISORS = 500
N_MONTHS = 24


def _advisors() -> pd.DataFrame:
    states = ["CA", "NY", "TX", "FL", "IL", "WA", "MA", "CO", "GA", "OH"]
    tiers = RNG.choice(["Starter", "Growth", "Premium", "Enterprise"],
                       size=N_ADVISORS, p=[0.35, 0.30, 0.25, 0.10])
    tenure_months = RNG.integers(1, 72, size=N_ADVISORS)
    base_aum = {
        "Starter": 500_000, "Growth": 2_000_000,
        "Premium": 8_000_000, "Enterprise": 25_000_000,
    }
    aum_init = np.array([base_aum[t] * RNG.uniform(0.6, 1.4) for t in tiers])
    fico = np.clip(RNG.normal(680, 70, N_ADVISORS), 500, 850).astype(int)
    dti = np.clip(RNG.normal(0.32, 0.08, N_ADVISORS), 0.10, 0.60)
    support_tickets = RNG.poisson(lam=2.5, size=N_ADVISORS)

    df = pd.DataFrame({
        "advisor_id": [f"ADV{i:04d}" for i in range(N_ADVISORS)],
        "state": RNG.choice(states, size=N_ADVISORS),
        "tier": tiers,
        "tenure_months": tenure_months,
        "initial_aum": aum_init,
        "fico_score": fico,
        "dti_ratio": dti,
        "support_tickets": support_tickets,
        "has_referred": RNG.choice([0, 1], size=N_ADVISORS, p=[0.65, 0.35]),
        "login_frequency": RNG.integers(1, 30, size=N_ADVISORS),
    })
    return df


def _aum_timeseries(advisors: pd.DataFrame) -> pd.DataFrame:
    rows = []
    months = pd.date_range("2024-01-01", periods=N_MONTHS, freq="MS")
    for _, adv in advisors.iterrows():
        aum = adv["initial_aum"]
        for m in months:
            growth = RNG.normal(0.015, 0.04)
            if adv["tier"] in ("Starter", "Growth"):
                growth -= 0.005
            aum = max(0, aum * (1 + growth))
            rows.append({
                "advisor_id": adv["advisor_id"],
                "month": m,
                "aum": round(aum, 2),
                "tier": adv["tier"],
            })
    return pd.DataFrame(rows)


def _churn(advisors: pd.DataFrame, aum_ts: pd.DataFrame) -> pd.DataFrame:
    last_aum = (
        aum_ts.groupby("advisor_id")["aum"]
        .last()
        .reset_index()
        .rename(columns={"aum": "last_aum"})
    )
    first_aum = (
        aum_ts.groupby("advisor_id")["aum"]
        .first()
        .reset_index()
        .rename(columns={"aum": "first_aum"})
    )
    df = advisors.merge(last_aum, on="advisor_id").merge(first_aum, on="advisor_id")
    df["aum_growth_pct"] = (df["last_aum"] - df["first_aum"]) / df["first_aum"]

    churn_score = (
        -0.3 * df["aum_growth_pct"].clip(-1, 1)
        + 0.2 * (df["support_tickets"] / df["support_tickets"].max())
        + 0.2 * (1 - df["login_frequency"] / df["login_frequency"].max())
        + 0.15 * (1 - df["tenure_months"] / df["tenure_months"].max())
        - 0.15 * df["has_referred"]
        + RNG.normal(0, 0.05, len(df))
    )
    churn_prob = 1 / (1 + np.exp(-2.5 * churn_score))
    churned = (churn_prob > RNG.uniform(0.3, 0.7, len(df))).astype(int)

    df["churn_probability"] = churn_prob.round(4)
    df["churned"] = churned
    return df[[
        "advisor_id", "tier", "tenure_months", "last_aum", "aum_growth_pct",
        "support_tickets", "login_frequency", "has_referred",
        "fico_score", "dti_ratio", "churn_probability", "churned",
    ]]


def _credit(advisors: pd.DataFrame) -> pd.DataFrame:
    n = 800
    ids = RNG.choice(advisors["advisor_id"].values, size=n)
    fico = np.clip(RNG.normal(680, 75, n), 500, 850).astype(int)
    dti = np.clip(RNG.normal(0.33, 0.09, n), 0.08, 0.65)
    loan_amt = RNG.lognormal(mean=11.5, sigma=0.8, size=n)
    income = RNG.lognormal(mean=11.8, sigma=0.5, size=n)
    employment_years = np.clip(RNG.normal(6, 4, n), 0, 30)

    risk_score = (
        -0.4 * (fico - 500) / 350
        + 0.3 * dti
        + 0.15 * (loan_amt / income)
        - 0.15 * (employment_years / 30)
        + RNG.normal(0, 0.05, n)
    )
    approved = (risk_score < RNG.uniform(0.1, 0.4, n)).astype(int)
    risk_tier = pd.cut(risk_score, bins=[-np.inf, 0.1, 0.3, np.inf],
                       labels=["Low", "Medium", "High"])

    months = pd.date_range("2024-01-01", periods=N_MONTHS, freq="MS")
    return pd.DataFrame({
        "application_id": [f"CR{i:05d}" for i in range(n)],
        "advisor_id": ids,
        "month": RNG.choice(months, size=n),
        "fico_score": fico,
        "dti_ratio": dti.round(4),
        "loan_amount": loan_amt.round(2),
        "income": income.round(2),
        "employment_years": employment_years.round(1),
        "risk_score": risk_score.round(4),
        "risk_tier": risk_tier.astype(str),
        "approved": approved,
    })


def _sla() -> pd.DataFrame:
    months = pd.date_range("2024-01-01", periods=N_MONTHS, freq="MS")
    rows = []
    for m in months:
        # SLA improves over time as company matures
        month_idx = list(months).index(m)
        improvement = month_idx * 0.01

        onboarding_days = np.clip(RNG.normal(12 - improvement * 5, 3, 40), 2, 30)
        support_hours = np.clip(RNG.normal(28 - improvement * 8, 6, 80), 1, 72)
        billing_errors = RNG.binomial(1, max(0.04 - improvement * 0.01, 0.005), 60)

        rows.append({
            "month": m,
            "avg_onboarding_days": round(onboarding_days.mean(), 2),
            "pct_onboarding_met": round((onboarding_days <= 10).mean() * 100, 1),
            "avg_support_hours": round(support_hours.mean(), 2),
            "pct_support_met": round((support_hours <= 24).mean() * 100, 1),
            "billing_error_rate": round(billing_errors.mean() * 100, 2),
            "pct_billing_met": round((billing_errors == 0).mean() * 100, 1),
        })
    return pd.DataFrame(rows)


def _revenue(advisors: pd.DataFrame, aum_ts: pd.DataFrame) -> pd.DataFrame:
    months = pd.date_range("2024-01-01", periods=N_MONTHS, freq="MS")
    rows = []
    base_mrr = 35_000
    for i, m in enumerate(months):
        growth_factor = (1.018) ** i
        mrr = base_mrr * growth_factor * RNG.uniform(0.97, 1.03)
        expansion = mrr * RNG.uniform(0.04, 0.08)
        churn_rev = mrr * RNG.uniform(0.01, 0.03)
        nrr = ((mrr + expansion - churn_rev) / mrr) * 100

        total_aum_m = aum_ts[aum_ts["month"] == m]["aum"].sum()
        active = aum_ts[aum_ts["month"] == m]["aum"].gt(0).sum()

        rows.append({
            "month": m,
            "mrr": round(mrr, 2),
            "arr": round(mrr * 12, 2),
            "expansion_revenue": round(expansion, 2),
            "churn_revenue": round(churn_rev, 2),
            "net_revenue_retention": round(nrr, 2),
            "total_aum": round(total_aum_m, 2),
            "active_advisors": int(active),
        })
    return pd.DataFrame(rows)


def generate_all(save: bool = True) -> dict:
    advisors = _advisors()
    aum_ts = _aum_timeseries(advisors)
    churn = _churn(advisors, aum_ts)
    credit = _credit(advisors)
    sla = _sla()
    revenue = _revenue(advisors, aum_ts)

    datasets = {
        "advisors": advisors,
        "aum": aum_ts,
        "churn": churn,
        "credit": credit,
        "sla": sla,
        "revenue": revenue,
    }

    if save:
        DATA_DIR.mkdir(exist_ok=True)
        for name, df in datasets.items():
            df.to_csv(DATA_DIR / f"{name}.csv", index=False)

    return datasets


if __name__ == "__main__":
    data = generate_all()
    for k, v in data.items():
        print(f"{k}: {v.shape}")
