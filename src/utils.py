import streamlit as st
import plotly.graph_objects as go

COLORS = {
    "primary": "#1B4F72",
    "accent": "#2E86C1",
    "success": "#27AE60",
    "warning": "#F39C12",
    "danger": "#E74C3C",
    "muted": "#95A5A6",
    "bg": "#F8F9FA",
    "Premium": "#1B4F72",
    "Growth": "#2E86C1",
    "Starter": "#F39C12",
    "Dormant": "#E74C3C",
}

PLOTLY_TEMPLATE = dict(
    layout=go.Layout(
        font=dict(family="Inter, sans-serif", size=12),
        plot_bgcolor="white",
        paper_bgcolor="white",
        colorway=[COLORS["accent"], COLORS["success"], COLORS["warning"], COLORS["danger"]],
    )
)


def fmt_currency(value: float) -> str:
    if value >= 1_000_000_000:
        return f"${value/1_000_000_000:.1f}B"
    if value >= 1_000_000:
        return f"${value/1_000_000:.1f}M"
    if value >= 1_000:
        return f"${value/1_000:.1f}K"
    return f"${value:.0f}"


def fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def segment_color(segment: str) -> str:
    return COLORS.get(segment, COLORS["muted"])


def gauge_chart(value: float, target: float, title: str, fmt: str = "pct") -> go.Figure:
    label = fmt_pct(value) if fmt == "pct" else fmt_currency(value)
    color = COLORS["success"] if value >= target else COLORS["danger"]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"size": 14}},
        number={"suffix": "%" if fmt == "pct" else "", "font": {"size": 20}},
        gauge={
            "axis": {"range": [0, 100 if fmt == "pct" else target * 1.5]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, target * 0.7], "color": "#FADBD8"},
                {"range": [target * 0.7, target], "color": "#FDEBD0"},
                {"range": [target, 100 if fmt == "pct" else target * 1.5], "color": "#D5F5E3"},
            ],
            "threshold": {
                "line": {"color": COLORS["primary"], "width": 3},
                "thickness": 0.75,
                "value": target,
            },
        },
    ))
    fig.update_layout(height=200, margin=dict(t=40, b=10, l=20, r=20),
                      paper_bgcolor="white")
    return fig
