"""Multi-Asset Portfolio Optimization & Out-of-Sample Walk-Forward Backtest (v2).

Author: Martin Apard (Mines Saint-Etienne & emlyon business school — FUSION Dual Degree)
Universe: SPY (US Equities), VGK (Europe Equities), EEM (EM Equities), IEF (US 7-10Y Treasuries), GLD (Gold)
Data: Real daily adjusted close prices (2016-01-04 to 2026-12-18) saved in ./data/etf_prices.csv

Quantitative Extensions (v2):
  1. Ledoit-Wolf shrinkage covariance estimator (reduces estimation noise & condition number).
  2. Equal Risk Contribution / Risk Parity (ERC) using Euler risk decomposition.
  3. Diversification cap comparison (60% sample vs. 40% Ledoit-Wolf Max Sharpe).
  4. Tail-risk metrics: daily historical VaR 95%, CVaR / Expected Shortfall 95%, worst month.
  5. Walk-forward sensitivity analysis (lookback 1Y-4Y x transaction cost 0-25 bps).
  6. Historical crisis stress tests (COVID-19 shock, 2022 rate-hike selloff, 2023-2026 rally).
  7. Exports simulator_data.json for the interactive browser portfolio simulator.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "data" / "etf_prices.csv"
OUT_DIR = BASE_DIR / "outputs"

TRADING_DAYS = 252
RISK_FREE_RATE = 0.03       # 3.0% annualized risk-free benchmark assumption
LOOKBACK_DAYS = 504         # 2 years rolling estimation window
REBALANCE_DAYS = 126        # Semi-annual rebalancing
TX_COST_BPS = 5.0           # 5 bps (0.05%) transaction cost per dollar traded
INITIAL_CAPITAL = 10_000.0
MC_SIMULATIONS = 10_000
RNG_SEED = 42

LABELS = {
    "SPY": "US Equities (SPY)",
    "VGK": "Europe Equities (VGK)",
    "EEM": "EM Equities (EEM)",
    "IEF": "US Treasuries 7-10Y (IEF)",
    "GLD": "Gold (GLD)",
}

PALETTE = {
    "Max Sharpe (Sample, 60%)": "#1d4ed8",
    "Max Sharpe (LW, 40%)": "#0284c7",
    "Min Vol (Sample)": "#10b981",
    "Min Vol (LW)": "#047857",
    "Risk Parity (ERC, LW)": "#7c3aed",
    "60/40 Benchmark": "#d97706",
    "Equal-Weight (1/N)": "#64748b",
}

CRISES = [
    ("COVID-19\n(Feb–Apr 2020)", "2020-02-19", "2020-04-30"),
    ("Rate Hikes\n(Jan–Oct 2022)", "2022-01-03", "2022-10-31"),
    ("2023–2026\nExpansion", "2023-01-03", "2026-12-31"),
]


def ledoit_wolf_cov(returns_window: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Annualized Ledoit-Wolf shrinkage covariance matrix and shrinkage intensity delta."""
    lw = LedoitWolf().fit(returns_window.values)
    cov_ann = lw.covariance_ * TRADING_DAYS
    return cov_ann, float(lw.shrinkage_)


def port_stats(
    weights: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float = RISK_FREE_RATE
) -> tuple[float, float, float]:
    ret = float(np.dot(weights, mu))
    vol = float(np.sqrt(max(float(weights @ cov @ weights), 0.0)))
    sharpe = (ret - rf) / vol if vol > 1e-12 else 0.0
    return ret, vol, sharpe


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Exact Euler percentage risk contribution RC_i / sigma_p (sums to 1.0)."""
    w = np.asarray(weights, dtype=float)
    port_var = float(w @ cov @ w)
    if port_var <= 1e-16:
        return np.zeros_like(w)
    port_vol = np.sqrt(port_var)
    mrc = (cov @ w) / port_vol
    rc = w * mrc
    return rc / port_vol


def optimize_max_sharpe(
    mu: np.ndarray, cov: np.ndarray, max_weight: float = 0.60, rf: float = RISK_FREE_RATE
) -> np.ndarray:
    n = len(mu)
    init = np.ones(n) / n
    bounds = tuple((0.0, max_weight) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    res = minimize(
        lambda w: -port_stats(w, mu, cov, rf)[2],
        init,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = res.x if res.success else init
    return w / w.sum()


def optimize_min_vol(cov: np.ndarray, max_weight: float = 0.60) -> np.ndarray:
    n = len(cov)
    init = np.ones(n) / n
    bounds = tuple((0.0, max_weight) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    res = minimize(
        lambda w: float(np.sqrt(max(float(w @ cov @ w), 0.0))),
        init,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = res.x if res.success else init
    return w / w.sum()


def optimize_risk_parity(cov: np.ndarray) -> np.ndarray:
    """Equal Risk Contribution (ERC): solve RC_i / sigma_p = 1/N for every asset."""
    n = len(cov)
    target = np.ones(n) / n
    vols = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    init = (1.0 / vols) / np.sum(1.0 / vols)  # Inverse-volatility warm start
    bounds = tuple((0.01, 0.90) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

    def objective(w: np.ndarray) -> float:
        rc_pct = risk_contributions(w, cov)
        return float(np.sum((rc_pct - target) ** 2)) * 10_000.0

    res = minimize(
        objective,
        init,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 600},
    )
    w = res.x if res.success else init
    return w / w.sum()


def compute_frontier(
    mu: np.ndarray, cov: np.ndarray, max_weight: float = 0.60, points: int = 45
) -> tuple[np.ndarray, np.ndarray]:
    n = len(mu)
    init = np.ones(n) / n
    bounds = tuple((0.0, max_weight) for _ in range(n))
    w_min = optimize_min_vol(cov, max_weight)
    min_r = port_stats(w_min, mu, cov)[0]
    # Maximum feasible return under max_weight cap
    sorted_mu = np.sort(mu)[::-1]
    rem = 1.0
    max_r = 0.0
    for r_i in sorted_mu:
        alloc = min(max_weight, rem)
        max_r += alloc * r_i
        rem -= alloc
        if rem <= 1e-12:
            break
    targets = np.linspace(min_r, max_r, points)
    f_vols, f_rets = [], []
    for t in targets:
        constraints = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, target=t: np.dot(w, mu) - target},
        )
        res = minimize(
            lambda w: float(np.sqrt(max(float(w @ cov @ w), 0.0))),
            init,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 400},
        )
        if res.success:
            r, v, _ = port_stats(res.x, mu, cov)
            f_rets.append(r)
            f_vols.append(v)
    return np.array(f_vols), np.array(f_rets)


def compute_metrics(
    equity: pd.Series, daily_rets: pd.Series, avg_annual_turnover: float, rf: float = RISK_FREE_RATE
) -> dict[str, float]:
    n_years = len(daily_rets) / TRADING_DAYS
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1.0 / n_years) - 1.0
    vol = daily_rets.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = (daily_rets.mean() * TRADING_DAYS - rf) / vol if vol > 1e-12 else 0.0
    downside = daily_rets[daily_rets < 0]
    down_vol = downside.std(ddof=1) * np.sqrt(TRADING_DAYS) if len(downside) > 1 else 0.0
    sortino = (daily_rets.mean() * TRADING_DAYS - rf) / down_vol if down_vol > 1e-12 else 0.0
    rolling_max = equity.cummax()
    dd = equity / rolling_max - 1.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

    # Historical daily tail risk (95% confidence)
    var_95 = float(np.percentile(daily_rets.values, 5))
    tail = daily_rets.values[daily_rets.values <= var_95]
    cvar_95 = float(tail.mean()) if len(tail) > 0 else var_95

    monthly_rets = (1.0 + daily_rets).resample("ME").prod() - 1.0
    worst_month = float(monthly_rets.min())
    pos_months_pct = float((monthly_rets > 0).mean() * 100.0)

    return {
        "ending_value_10k": round(float(equity.iloc[-1]), 2),
        "total_return_pct": round(float((equity.iloc[-1] / equity.iloc[0] - 1.0) * 100), 2),
        "cagr_pct": round(float(cagr * 100), 2),
        "volatility_pct": round(float(vol * 100), 2),
        "sharpe_ratio": round(float(sharpe), 2),
        "sortino_ratio": round(float(sortino), 2),
        "max_drawdown_pct": round(float(max_dd * 100), 2),
        "calmar_ratio": round(float(calmar), 2),
        "var_95_daily_pct": round(var_95 * 100, 2),
        "cvar_95_daily_pct": round(cvar_95 * 100, 2),
        "worst_month_pct": round(worst_month * 100, 2),
        "positive_months_pct": round(pos_months_pct, 1),
        "avg_annual_turnover_pct": round(float(avg_annual_turnover * 100), 1),
    }


def walk_forward_backtest(
    returns: pd.DataFrame,
    strategy_fn,
    lookback_days: int = LOOKBACK_DAYS,
    rebalance_days: int = REBALANCE_DAYS,
    tx_cost_bps: float = TX_COST_BPS,
    record_weights: bool = False,
):
    tickers = list(returns.columns)
    tx_rate = tx_cost_bps / 10_000.0
    n_rows = len(returns)

    rebal_indices = list(range(lookback_days, n_rows, rebalance_days))
    oos_rets = []
    oos_dates = []
    weight_history = []
    turnover_events = []

    current_w = np.zeros(len(tickers))
    for k, start_idx in enumerate(rebal_indices):
        end_idx = rebal_indices[k + 1] if k + 1 < len(rebal_indices) else n_rows
        window = returns.iloc[start_idx - lookback_days : start_idx]
        target_w = strategy_fn(window)

        turnover = float(np.sum(np.abs(target_w - current_w))) / 2.0 if k > 0 else 0.0
        turnover_events.append(turnover)
        cost = turnover * tx_rate if k > 0 else 0.0
        w = target_w.copy()

        if record_weights:
            row = {"Date": returns.index[start_idx]}
            for t, wt in zip(tickers, target_w):
                row[t] = float(wt)
            weight_history.append(row)

        for i in range(start_idx, end_idx):
            day_r = returns.iloc[i].values
            port_r = float(np.dot(w, day_r))
            if i == start_idx and cost > 0:
                port_r -= cost
            oos_rets.append(port_r)
            oos_dates.append(returns.index[i])
            grown = w * (1.0 + day_r)
            s = grown.sum()
            if s > 0:
                w = grown / s
        current_w = w

    ret_series = pd.Series(oos_rets, index=pd.DatetimeIndex(oos_dates))
    equity = INITIAL_CAPITAL * (1.0 + ret_series).cumprod()
    n_years = len(ret_series) / TRADING_DAYS
    avg_ann_turnover = sum(turnover_events) / n_years if n_years > 0 else 0.0
    weights_df = pd.DataFrame(weight_history).set_index("Date") if weight_history else pd.DataFrame()
    return equity, ret_series, avg_ann_turnover, weights_df


def setup_mpl_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
    })


def crisis_return_pct(daily_rets: pd.Series, start: str, end: str) -> float:
    sub = daily_rets.loc[start:end]
    if len(sub) == 0:
        return 0.0
    return round(float(((1.0 + sub).prod() - 1.0) * 100.0), 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_mpl_style()

    prices = pd.read_csv(DATA_CSV, index_col="Date", parse_dates=True)
    returns = prices.pct_change().dropna()
    tickers = list(prices.columns)
    n_assets = len(tickers)

    # Full-sample statistics (Sample vs Ledoit-Wolf shrinkage)
    mu = returns.mean().values * TRADING_DAYS
    cov_sample = returns.cov().values * TRADING_DAYS
    cov_lw, lw_delta_full = ledoit_wolf_cov(returns)
    corr = returns.corr()

    cond_sample = float(np.linalg.cond(cov_sample))
    cond_lw = float(np.linalg.cond(cov_lw))

    w_ms_sample = optimize_max_sharpe(mu, cov_sample, max_weight=0.60)
    w_ms_lw = optimize_max_sharpe(mu, cov_lw, max_weight=0.40)
    w_mv_sample = optimize_min_vol(cov_sample, max_weight=0.60)
    w_mv_lw = optimize_min_vol(cov_lw, max_weight=0.60)
    w_rp_lw = optimize_risk_parity(cov_lw)
    w_eq = np.ones(n_assets) / n_assets
    w_60_40 = np.zeros(n_assets)
    w_60_40[tickers.index("SPY")] = 0.60
    w_60_40[tickers.index("IEF")] = 0.40

    # Monte Carlo + Exact Efficient Frontiers (Sample 60% vs LW 40%)
    rng = np.random.default_rng(RNG_SEED)
    mc_w = rng.dirichlet(np.ones(n_assets), size=MC_SIMULATIONS)
    mc_rets = mc_w @ mu
    mc_vols = np.sqrt(np.einsum("ij,jk,ik->i", mc_w, cov_sample, mc_w))
    mc_sharpes = (mc_rets - RISK_FREE_RATE) / mc_vols
    f_vols_s, f_rets_s = compute_frontier(mu, cov_sample, max_weight=0.60)
    f_vols_lw, f_rets_lw = compute_frontier(mu, cov_lw, max_weight=0.40)

    # Save full-sample weights CSV
    opt_df = pd.DataFrame({
        "ETF": tickers,
        "Asset_Class": [LABELS[t] for t in tickers],
        "Ann_Return_pct": np.round(mu * 100, 2),
        "Ann_Vol_pct": np.round(np.sqrt(np.diag(cov_sample)) * 100, 2),
        "Max_Sharpe_Sample_60_pct": np.round(w_ms_sample * 100, 2),
        "Max_Sharpe_LW_40_pct": np.round(w_ms_lw * 100, 2),
        "Min_Vol_LW_pct": np.round(w_mv_lw * 100, 2),
        "Risk_Parity_ERC_pct": np.round(w_rp_lw * 100, 2),
    })
    opt_df.to_csv(OUT_DIR / "optimal_weights_full_sample.csv", index=False)

    # Chart 1: Efficient Frontier (Sample vs Ledoit-Wolf + Risk Parity)
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
    sc = ax.scatter(mc_vols * 100, mc_rets * 100, c=mc_sharpes, cmap="viridis", s=10, alpha=0.50, edgecolors="none")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(f"Sharpe Ratio (Rf = {RISK_FREE_RATE*100:.1f}%)")
    ax.plot(f_vols_s * 100, f_rets_s * 100, color="#0f172a", lw=2.2, ls="--", label="Frontier — Sample (60% cap)")
    ax.plot(f_vols_lw * 100, f_rets_lw * 100, color="#0284c7", lw=2.2, ls="-", label=f"Frontier — Ledoit-Wolf (40% cap, δ={lw_delta_full:.3f})")

    markers = [
        ("Max Sharpe (Sample 60%)", w_ms_sample, cov_sample, "#ef4444", "*", 270),
        ("Max Sharpe (LW 40%)", w_ms_lw, cov_lw, "#0284c7", "*", 230),
        ("Min Vol (LW)", w_mv_lw, cov_lw, "#10b981", "D", 105),
        ("Risk Parity (ERC)", w_rp_lw, cov_lw, "#7c3aed", "^", 125),
        ("Equal-Weight (1/N)", w_eq, cov_sample, "#64748b", "s", 90),
    ]
    for name, w, cmat, col, mk, sz in markers:
        r, v, s = port_stats(w, mu, cmat)
        ax.scatter(v * 100, r * 100, color=col, marker=mk, s=sz, zorder=6, edgecolor="#fff", linewidth=0.8,
                   label=f"{name} (S={s:.2f}, σ={v*100:.1f}%)")

    for i, t in enumerate(tickers):
        v_i = np.sqrt(cov_sample[i, i]) * 100
        r_i = mu[i] * 100
        ax.scatter(v_i, r_i, color="#0f172a", s=50, zorder=7)
        ax.annotate(t, (v_i, r_i), xytext=(6, 4), textcoords="offset points", fontsize=9.5, fontweight="bold", color="#0f172a")

    ax.set_title(f"Markowitz Frontier: Sample vs Ledoit-Wolf ({prices.index.min().year}–{prices.index.max().year})")
    ax.set_xlabel("Annualized Volatility (%)")
    ax.set_ylabel("Annualized Return (%)")
    ax.legend(loc="upper left", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_efficient_frontier.png")
    plt.close(fig)

    # Walk-Forward Out-of-Sample Strategies
    lw_deltas: list[float] = []

    def strat_ms_sample(win: pd.DataFrame) -> np.ndarray:
        return optimize_max_sharpe(win.mean().values * TRADING_DAYS, win.cov().values * TRADING_DAYS, max_weight=0.60)

    def strat_ms_lw(win: pd.DataFrame) -> np.ndarray:
        c_lw, d = ledoit_wolf_cov(win)
        lw_deltas.append(d)
        return optimize_max_sharpe(win.mean().values * TRADING_DAYS, c_lw, max_weight=0.40)

    def strat_mv_sample(win: pd.DataFrame) -> np.ndarray:
        return optimize_min_vol(win.cov().values * TRADING_DAYS, max_weight=0.60)

    def strat_mv_lw(win: pd.DataFrame) -> np.ndarray:
        c_lw, _ = ledoit_wolf_cov(win)
        return optimize_min_vol(c_lw, max_weight=0.60)

    def strat_rp_lw(win: pd.DataFrame) -> np.ndarray:
        c_lw, _ = ledoit_wolf_cov(win)
        return optimize_risk_parity(c_lw)

    def strat_60_40(_win: pd.DataFrame) -> np.ndarray:
        return w_60_40.copy()

    def strat_equal(_win: pd.DataFrame) -> np.ndarray:
        return w_eq.copy()

    specs = [
        ("Max Sharpe (Sample, 60%)", strat_ms_sample, True),
        ("Max Sharpe (LW, 40%)", strat_ms_lw, True),
        ("Min Vol (Sample)", strat_mv_sample, False),
        ("Min Vol (LW)", strat_mv_lw, False),
        ("Risk Parity (ERC, LW)", strat_rp_lw, True),
        ("60/40 Benchmark", strat_60_40, False),
        ("Equal-Weight (1/N)", strat_equal, False),
    ]

    results: dict[str, dict[str, float]] = {}
    equities: dict[str, pd.Series] = {}
    ret_series_map: dict[str, pd.Series] = {}
    drawdowns: dict[str, pd.Series] = {}
    weights_history_map: dict[str, pd.DataFrame] = {}

    for label, fn, rec in specs:
        eq, rets, turn, w_df = walk_forward_backtest(returns, fn, record_weights=rec)
        results[label] = compute_metrics(eq, rets, turn)
        equities[label] = eq
        ret_series_map[label] = rets
        drawdowns[label] = (eq / eq.cummax() - 1.0) * 100.0
        if rec:
            weights_history_map[label] = w_df

    # Select flagship 5 curves for readable charts 2 & 3
    plot_order = [
        "Max Sharpe (Sample, 60%)",
        "Max Sharpe (LW, 40%)",
        "Risk Parity (ERC, LW)",
        "Min Vol (LW)",
        "60/40 Benchmark",
        "Equal-Weight (1/N)",
    ]

    # Chart 2: OOS Backtest Growth of $10,000
    fig, ax = plt.subplots(figsize=(11.2, 5.9), dpi=180)
    for label in plot_order:
        eq = equities[label]
        m = results[label]
        is_bench = label in ("60/40 Benchmark", "Equal-Weight (1/N)")
        ax.plot(
            eq.index, eq.values,
            color=PALETTE[label],
            lw=1.6 if is_bench else 2.0,
            ls="--" if is_bench else "-",
            label=f"{label} — ${eq.iloc[-1]:,.0f} (CAGR {m['cagr_pct']:.1f}%, S={m['sharpe_ratio']:.2f})",
        )
    ax.axvspan(pd.Timestamp("2020-02-19"), pd.Timestamp("2020-04-30"), color="#fca5a5", alpha=0.22, label="COVID-19 Shock")
    ax.axvspan(pd.Timestamp("2022-01-03"), pd.Timestamp("2022-10-31"), color="#fcd34d", alpha=0.20, label="2022 Rate-Hike Shock")
    ax.set_title("Walk-Forward OOS Backtest: $10,000 Growth (2Y Rolling, Semi-Annual, 5 bps)")
    ax.set_ylabel("Portfolio Value ($)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", fontsize=8.1)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_out_of_sample_backtest.png")
    plt.close(fig)

    # Chart 3: Drawdowns
    fig, ax = plt.subplots(figsize=(11.2, 4.9), dpi=180)
    for label in plot_order:
        dd = drawdowns[label]
        is_bench = label in ("60/40 Benchmark", "Equal-Weight (1/N)")
        ax.plot(
            dd.index, dd.values,
            color=PALETTE[label],
            lw=1.35 if is_bench else 1.75,
            ls="--" if is_bench else "-",
            label=f"{label} (Max DD: {results[label]['max_drawdown_pct']:.1f}%, CVaR95: {results[label]['cvar_95_daily_pct']:.2f}%)",
        )
    ax.axhline(0, color="#0f172a", lw=0.8)
    ax.set_title("Underwater Drawdown Curves — Out-of-Sample Backtest (v2)")
    ax.set_ylabel("Drawdown from Peak (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left", fontsize=8.0)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_drawdowns.png")
    plt.close(fig)

    # Chart 4: Correlation Matrix + Dynamic Weights (Max Sharpe LW vs Risk Parity)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 4.8), dpi=180, gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    im = ax1.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax1.grid(False)
    ax1.set_xticks(range(n_assets))
    ax1.set_yticks(range(n_assets))
    ax1.set_xticklabels(tickers, fontweight="bold", fontsize=9)
    ax1.set_yticklabels(tickers, fontweight="bold", fontsize=9)
    for i in range(n_assets):
        for j in range(n_assets):
            val = corr.values[i, j]
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center",
                     color="#ffffff" if abs(val) > 0.55 else "#0f172a", fontsize=8.8, fontweight="bold")
    ax1.set_title("Daily Return Correlations", fontsize=11)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    stack_colors = ["#1d4ed8", "#0284c7", "#7c3aed", "#059669", "#f59e0b"]
    for ax_w, title, key in [
        (ax2, "Max Sharpe (LW, 40% Cap) Weights", "Max Sharpe (LW, 40%)"),
        (ax3, "Risk Parity (ERC, LW) Weights", "Risk Parity (ERC, LW)"),
    ]:
        wdf = weights_history_map[key]
        ax_w.stackplot(wdf.index, [wdf[t].values * 100 for t in tickers], labels=tickers, colors=stack_colors, alpha=0.88)
        ax_w.set_ylim(0, 100)
        ax_w.set_title(title, fontsize=11)
        ax_w.set_ylabel("Weight (%)")
        ax_w.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_w.legend(loc="upper center", ncol=5, fontsize=7.5, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_correlation_and_weights.png")
    plt.close(fig)

    # Chart 5: Capital Weight vs Euler Risk Contribution (Why Risk Parity Exists!)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=180)
    x = np.arange(n_assets)
    width = 0.36
    rc_60_40 = risk_contributions(w_60_40, cov_lw) * 100
    rc_rp = risk_contributions(w_rp_lw, cov_lw) * 100

    for ax_c, title, w_vec, rc_vec in [
        (ax1, "60/40 (SPY/IEF): Equities Dominate Risk", w_60_40 * 100, rc_60_40),
        (ax2, "Risk Parity (ERC): Equal 20% Risk Budgets", w_rp_lw * 100, rc_rp),
    ]:
        b1 = ax_c.bar(x - width / 2, w_vec, width, label="Capital Weight (%)", color="#1d4ed8", alpha=0.9)
        b2 = ax_c.bar(x + width / 2, rc_vec, width, label="Risk Contribution (%)", color="#ef4444", alpha=0.85)
        ax_c.set_xticks(x)
        ax_c.set_xticklabels(tickers, fontweight="bold")
        ax_c.set_ylim(0, 105)
        ax_c.set_ylabel("Share (%)")
        ax_c.set_title(title, fontsize=11.5)
        ax_c.legend(loc="upper right", fontsize=8.8)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if h >= 1.0:
                    ax_c.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.0f}%", ha="center", fontsize=8.0, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_risk_contribution.png")
    plt.close(fig)

    # Sensitivity Grid: Lookback x Transaction Costs (Sharpe Ratio for Max Sharpe LW 40%)
    lookbacks = [252, 504, 756, 1008]
    lb_labels = ["1Y (252d)", "2Y (504d)", "3Y (756d)", "4Y (1008d)"]
    tx_costs = [0.0, 5.0, 10.0, 25.0]
    tx_labels = ["0 bps", "5 bps", "10 bps", "25 bps"]
    sens_ms = np.zeros((len(lookbacks), len(tx_costs)))
    sens_rp = np.zeros((len(lookbacks), len(tx_costs)))

    for i, lb in enumerate(lookbacks):
        for j, tc in enumerate(tx_costs):
            eq_m, r_m, t_m, _ = walk_forward_backtest(returns, strat_ms_lw, lookback_days=lb, tx_cost_bps=tc)
            sens_ms[i, j] = compute_metrics(eq_m, r_m, t_m)["sharpe_ratio"]
            eq_r, r_r, t_r, _ = walk_forward_backtest(returns, strat_rp_lw, lookback_days=lb, tx_cost_bps=tc)
            sens_rp[i, j] = compute_metrics(eq_r, r_r, t_r)["sharpe_ratio"]

    # Crisis Stress Tests table
    crisis_table: dict[str, dict[str, float]] = {}
    for label in plot_order:
        rs = ret_series_map[label]
        crisis_table[label] = {c_name.replace("\n", " "): crisis_return_pct(rs, s, e) for c_name, s, e in CRISES}

    # Chart 6: Sensitivity Heatmap + Crisis Stress Test Bars
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=180, gridspec_kw={"width_ratios": [1, 1.35]})
    im2 = ax1.imshow(sens_ms, cmap="YlGnBu", aspect="auto")
    ax1.grid(False)
    ax1.set_xticks(range(len(tx_labels)))
    ax1.set_yticks(range(len(lb_labels)))
    ax1.set_xticklabels(tx_labels, fontweight="bold")
    ax1.set_yticklabels(lb_labels, fontweight="bold")
    ax1.set_xlabel("Transaction Cost (one-way)")
    ax1.set_ylabel("Rolling Lookback Window")
    ax1.set_title("OOS Sharpe Sensitivity — Max Sharpe (LW, 40%)", fontsize=11)
    for i in range(len(lookbacks)):
        for j in range(len(tx_costs)):
            val = sens_ms[i, j]
            mid = (sens_ms.max() + sens_ms.min()) / 2
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center",
                     color="#ffffff" if val > mid else "#0f172a", fontsize=10, fontweight="bold")
    fig.colorbar(im2, ax=ax1, fraction=0.046, pad=0.04)

    crisis_names = [c[0] for c in CRISES]
    short_strats = [
        ("Max Sharpe (Sample)", "Max Sharpe (Sample, 60%)"),
        ("Max Sharpe (LW 40%)", "Max Sharpe (LW, 40%)"),
        ("Risk Parity (ERC)", "Risk Parity (ERC, LW)"),
        ("Min Vol (LW)", "Min Vol (LW)"),
        ("60/40", "60/40 Benchmark"),
    ]
    xc = np.arange(len(crisis_names))
    bw = 0.155
    for idx, (short_lbl, full_lbl) in enumerate(short_strats):
        vals = [crisis_table[full_lbl][cn.replace("\n", " ")] for cn in crisis_names]
        offset = (idx - (len(short_strats) - 1) / 2) * bw
        ax2.bar(xc + offset, vals, bw, label=short_lbl, color=PALETTE[full_lbl], alpha=0.9)
    ax2.axhline(0, color="#0f172a", lw=0.9)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(crisis_names, fontweight="bold", fontsize=9)
    ax2.set_ylabel("Cumulative Return (%)")
    ax2.set_title("Regime & Crisis Stress Tests (OOS Returns)", fontsize=11)
    ax2.legend(loc="upper left", fontsize=7.8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "06_sensitivity_and_crises.png")
    plt.close(fig)

    # Save metrics CSV & JSON
    metrics_df = pd.DataFrame(results).T
    metrics_df.index.name = "Strategy"
    metrics_df.to_csv(OUT_DIR / "summary_metrics.csv")

    crisis_df = pd.DataFrame(crisis_table).T
    crisis_df.index.name = "Strategy"
    crisis_df.to_csv(OUT_DIR / "crisis_stress_tests.csv")

    summary_payload = {
        "data_range": {
            "start": str(prices.index.min().date()),
            "end": str(prices.index.max().date()),
            "trading_days": int(len(prices)),
        },
        "oos_range": {
            "start": str(equities["Max Sharpe (LW, 40%)"].index.min().date()),
            "end": str(equities["Max Sharpe (LW, 40%)"].index.max().date()),
        },
        "shrinkage_diagnostics": {
            "full_sample_delta": round(lw_delta_full, 4),
            "avg_rolling_delta": round(float(np.mean(lw_deltas)), 4),
            "condition_number_sample": round(cond_sample, 2),
            "condition_number_lw": round(cond_lw, 2),
        },
        "full_sample_optimal_weights_pct": {
            "max_sharpe_sample_60": {t: round(float(w * 100), 2) for t, w in zip(tickers, w_ms_sample)},
            "max_sharpe_lw_40": {t: round(float(w * 100), 2) for t, w in zip(tickers, w_ms_lw)},
            "min_vol_lw": {t: round(float(w * 100), 2) for t, w in zip(tickers, w_mv_lw)},
            "risk_parity_erc": {t: round(float(w * 100), 2) for t, w in zip(tickers, w_rp_lw)},
        },
        "risk_contribution_pct": {
            "60_40": {t: round(float(v), 2) for t, v in zip(tickers, rc_60_40)},
            "risk_parity_erc": {t: round(float(v), 2) for t, v in zip(tickers, rc_rp)},
        },
        "oos_metrics": results,
        "crisis_stress_tests_pct": crisis_table,
        "sensitivity_sharpe": {
            "lookbacks": lb_labels,
            "tx_costs": tx_labels,
            "max_sharpe_lw_40": [[round(float(x), 2) for x in row] for row in sens_ms],
            "risk_parity_erc": [[round(float(x), 2) for x in row] for row in sens_rp],
        },
    }
    (OUT_DIR / "summary_metrics.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Export compact real weekly returns for the standalone HTML interactive simulator
    weekly_prices = prices.resample("W-FRI").last().dropna()
    weekly_rets = weekly_prices.pct_change().dropna()
    sim_data = {
        "tickers": tickers,
        "labels": LABELS,
        "dates": [d.strftime("%Y-%m-%d") for d in weekly_rets.index],
        "weekly_returns": {t: [round(float(x), 6) for x in weekly_rets[t].values] for t in tickers},
        "ann_mu": [round(float(x), 6) for x in mu],
        "ann_cov_lw": [[round(float(x), 6) for x in row] for row in cov_lw],
        "ann_cov_sample": [[round(float(x), 6) for x in row] for row in cov_sample],
        "frontier_lw": {
            "vols": [round(float(x), 5) for x in f_vols_lw],
            "rets": [round(float(x), 5) for x in f_rets_lw],
        },
        "presets": {
            "Max Sharpe (LW 40%)": [round(float(w * 100), 1) for w in w_ms_lw],
            "Max Sharpe (Sample 60%)": [round(float(w * 100), 1) for w in w_ms_sample],
            "Risk Parity (ERC)": [round(float(w * 100), 1) for w in w_rp_lw],
            "Min Volatility (LW)": [round(float(w * 100), 1) for w in w_mv_lw],
            "60/40 (SPY/IEF)": [round(float(w * 100), 1) for w in w_60_40],
            "Equal-Weight (1/N)": [round(float(w * 100), 1) for w in w_eq],
        },
    }
    (OUT_DIR / "simulator_data.json").write_text(json.dumps(sim_data), encoding="utf-8")

    print("\n=== LEDOIT-WOLF SHRINKAGE DIAGNOSTICS ===")
    print(json.dumps(summary_payload["shrinkage_diagnostics"], indent=2))
    print("\n=== FULL-SAMPLE OPTIMAL WEIGHTS (%) ===")
    print(opt_df.to_string(index=False))
    print("\n=== EULER RISK CONTRIBUTIONS (%) — 60/40 vs RISK PARITY ===")
    print("60/40:      ", summary_payload["risk_contribution_pct"]["60_40"])
    print("Risk Parity:", summary_payload["risk_contribution_pct"]["risk_parity_erc"])
    print("\n=== OUT-OF-SAMPLE BACKTEST METRICS (v2) ===")
    print(metrics_df.to_string())
    print("\n=== CRISIS STRESS TESTS (%) ===")
    print(crisis_df.to_string())
    print(f"\nSaved 6 charts + CSV/JSON + simulator_data.json to {OUT_DIR}")


if __name__ == "__main__":
    main()
