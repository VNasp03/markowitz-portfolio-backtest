"""Interactive Multi-Asset Portfolio Simulator (Streamlit).

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from markowitz_backtest import (
    DATA_CSV,
    LABELS,
    TRADING_DAYS,
    ledoit_wolf_cov,
    optimize_max_sharpe,
    optimize_min_vol,
    optimize_risk_parity,
    port_stats,
    risk_contributions,
)

st.set_page_config(page_title="Markowitz & Risk Parity Lab", page_icon="📈", layout="wide")


@st.cache_data
def load_data():
    prices = pd.read_csv(DATA_CSV, index_col="Date", parse_dates=True)
    returns = prices.pct_change().dropna()
    return prices, returns


prices, returns = load_data()
tickers = list(prices.columns)
mu = returns.mean().values * TRADING_DAYS
cov_lw, delta = ledoit_wolf_cov(returns)

st.title("Multi-Asset Portfolio Optimizer & Backtest Lab")
st.caption(
    f"Real daily ETF data ({prices.index.min().date()} → {prices.index.max().date()}, "
    f"{len(prices):,} trading days) · Ledoit-Wolf δ = {delta:.4f}"
)

presets = {
    "Custom": None,
    "Max Sharpe (LW, 40% cap)": optimize_max_sharpe(mu, cov_lw, max_weight=0.40),
    "Risk Parity (ERC)": optimize_risk_parity(cov_lw),
    "Min Volatility (LW)": optimize_min_vol(cov_lw, max_weight=0.60),
    "60/40 (SPY/IEF)": np.array([0.60, 0.0, 0.0, 0.40, 0.0]),
    "Equal-Weight (1/N)": np.ones(len(tickers)) / len(tickers),
}

with st.sidebar:
    st.header("Portfolio Controls")
    preset_name = st.selectbox("Allocation Preset", list(presets.keys()), index=1)
    rf = st.slider("Risk-Free Rate (%)", 0.0, 6.0, 3.0, 0.25) / 100.0
    capital = st.number_input("Initial Capital ($)", min_value=1000, max_value=1_000_000, value=10_000, step=1000)

    default_w = presets[preset_name] if presets[preset_name] is not None else np.array([0.30, 0.10, 0.05, 0.25, 0.30])
    raw = []
    for i, t in enumerate(tickers):
        raw.append(st.slider(f"{t} — {LABELS[t]}", 0, 100, int(round(default_w[i] * 100)), 1))
    raw_arr = np.array(raw, dtype=float)
    w = raw_arr / raw_arr.sum() if raw_arr.sum() > 0 else np.ones(len(tickers)) / len(tickers)
    st.caption(f"Normalized sum: **100.0%** (raw: {raw_arr.sum():.0f}%)")

ann_ret, ann_vol, sharpe = port_stats(w, mu, cov_lw, rf)
port_daily = pd.Series(returns.values @ w, index=returns.index)
equity = capital * (1.0 + port_daily).cumprod()
dd = (equity / equity.cummax() - 1.0) * 100.0
n_years = len(port_daily) / TRADING_DAYS
cagr = (equity.iloc[-1] / capital) ** (1.0 / n_years) - 1.0
var_95 = np.percentile(port_daily.values, 5) * 100.0
cvar_95 = port_daily.values[port_daily.values <= np.percentile(port_daily.values, 5)].mean() * 100.0
rc_pct = risk_contributions(w, cov_lw) * 100.0

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Final Value", f"${equity.iloc[-1]:,.0f}")
c2.metric("CAGR", f"{cagr * 100:.2f}%")
c3.metric("Volatility", f"{ann_vol * 100:.2f}%")
c4.metric("Sharpe Ratio", f"{sharpe:.2f}")
c5.metric("Max Drawdown", f"{dd.min():.2f}%")
c6.metric("Daily CVaR 95%", f"{cvar_95:.2f}%")

col_left, col_right = st.columns([1.45, 1])
with col_left:
    st.subheader("Growth of Initial Capital (Buy & Hold Rebalanced Daily)")
    spy_eq = capital * (1.0 + returns["SPY"]).cumprod()
    chart_df = pd.DataFrame({"Your Portfolio": equity, "100% SPY": spy_eq})
    st.line_chart(chart_df)

    st.subheader("Underwater Drawdown (%)")
    st.area_chart(dd.rename("Drawdown %"))

with col_right:
    st.subheader("Capital Weight vs. Euler Risk Contribution")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    x = np.arange(len(tickers))
    ax.bar(x - 0.18, w * 100, 0.36, label="Capital %", color="#1d4ed8")
    ax.bar(x + 0.18, rc_pct, 0.36, label="Risk Share %", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(tickers, fontweight="bold")
    ax.set_ylabel("Share (%)")
    ax.set_ylim(0, max(100.0, float(max(w.max() * 100, rc_pct.max())) + 12.0))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)

    summary_tbl = pd.DataFrame({
        "Asset": [LABELS[t] for t in tickers],
        "Weight (%)": np.round(w * 100, 1),
        "Risk Contrib (%)": np.round(rc_pct, 1),
        "Ann. Return (%)": np.round(mu * 100, 2),
        "Ann. Vol (%)": np.round(np.sqrt(np.diag(cov_lw)) * 100, 2),
    })
    st.dataframe(summary_tbl, hide_index=True, use_container_width=True)
    st.caption(f"Daily Historical VaR (95%): **{var_95:.2f}%** · Expected Shortfall / CVaR (95%): **{cvar_95:.2f}%**")
