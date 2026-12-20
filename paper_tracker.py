"""Daily Paper-Trading Portfolio Tracker (Forward Live Simulation — Zero Real Money).

Tracks three $10,000 simulated portfolios day by day on REAL closing prices:
  1. Max Sharpe (Ledoit-Wolf, 40% cap)
  2. Risk Parity (Equal Risk Contribution, LW)
  3. 60/40 Benchmark (SPY / IEF)

Important quant design:
  - Portfolio valuation (P&L, drifted weights, drawdown) updates EVERY trading day.
  - Optimization / rebalancing runs on a scheduled interval (default: every 21 trading days ≈ monthly)
    so realistic 5 bps transaction costs don't erode returns via noisy daily trading.

Usage:
  python paper_tracker.py             # Fetch latest Yahoo Finance prices & update today's ledger
  python paper_tracker.py --offline   # Update using cached data/etf_prices.csv only
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from markowitz_backtest import (
    DATA_CSV,
    INITIAL_CAPITAL,
    LOOKBACK_DAYS,
    TRADING_DAYS,
    TX_COST_BPS,
    ledoit_wolf_cov,
    optimize_max_sharpe,
    optimize_risk_parity,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LEDGER_JSON = DATA_DIR / "paper_portfolio.json"
HISTORY_CSV = DATA_DIR / "paper_history.csv"
TRADES_CSV = DATA_DIR / "paper_trades.csv"
REPORT_MD = BASE_DIR / "outputs" / "paper_status.md"

REBALANCE_EVERY_DAYS = 21  # Monthly rebalancing (~21 trading days) while tracking NAV daily
TICKERS = ["SPY", "VGK", "EEM", "IEF", "GLD"]


def refresh_prices_online(prices: pd.DataFrame) -> pd.DataFrame:
    """Append any new trading days from Yahoo Finance without overwriting cached history."""
    import yfinance as yf

    last_date = prices.index.max()
    start_str = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(TICKERS, start=start_str, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        return prices
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    close = close.reindex(columns=TICKERS).dropna()
    if close.empty:
        return prices
    close.index = pd.to_datetime(close.index).tz_localize(None)
    merged = pd.concat([prices, close]).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    merged.index.name = "Date"
    merged.to_csv(DATA_CSV)
    return merged


def target_weights_for(name: str, window_rets: pd.DataFrame) -> np.ndarray:
    if name == "Max Sharpe (LW, 40%)":
        mu = window_rets.mean().values * TRADING_DAYS
        cov_lw, _ = ledoit_wolf_cov(window_rets)
        return optimize_max_sharpe(mu, cov_lw, max_weight=0.40)
    if name == "Risk Parity (ERC, LW)":
        cov_lw, _ = ledoit_wolf_cov(window_rets)
        return optimize_risk_parity(cov_lw)
    if name == "60/40 Benchmark":
        w = np.zeros(len(TICKERS))
        w[TICKERS.index("SPY")] = 0.60
        w[TICKERS.index("IEF")] = 0.40
        return w
    raise ValueError(f"Unknown strategy: {name}")


def init_ledger(prices: pd.DataFrame) -> dict:
    returns = prices.pct_change().dropna()
    as_of = prices.index.max()
    last_prices = prices.loc[as_of, TICKERS].values.astype(float)
    window = returns.iloc[-LOOKBACK_DAYS:]
    date_str = as_of.strftime("%Y-%m-%d")

    strategies = {}
    trade_rows = []
    hist_rows = []
    for name in ("Max Sharpe (LW, 40%)", "Risk Parity (ERC, LW)", "60/40 Benchmark"):
        w = target_weights_for(name, window)
        shares = (INITIAL_CAPITAL * w) / last_prices
        strategies[name] = {
            "shares": {t: round(float(s), 8) for t, s in zip(TICKERS, shares)},
            "target_weights_pct": {t: round(float(wt * 100), 2) for t, wt in zip(TICKERS, w)},
            "cash": 0.0,
            "peak_value": INITIAL_CAPITAL,
            "last_rebalance_date": date_str,
            "days_since_rebalance": 0,
            "cumulative_costs_usd": 0.0,
        }
        for t, s, wt, px in zip(TICKERS, shares, w, last_prices):
            if wt > 0.0001:
                trade_rows.append({
                    "Date": date_str,
                    "Strategy": name,
                    "Ticker": t,
                    "Action": "BUY (INIT)",
                    "Shares_Delta": round(float(s), 6),
                    "Price": round(float(px), 4),
                    "Notional_USD": round(float(s * px), 2),
                    "Cost_USD": 0.0,
                })
        hist_rows.append({
            "Date": date_str,
            "Strategy": name,
            "Value_USD": round(INITIAL_CAPITAL, 2),
            "Daily_PnL_USD": 0.0,
            "Daily_Return_pct": 0.0,
            "Total_Return_pct": 0.0,
            "Drawdown_pct": 0.0,
            "Rebalanced": True,
        })

    ledger = {
        "mode": "PAPER_TRADING_SIMULATION_ZERO_REAL_MONEY",
        "start_date": date_str,
        "last_processed_date": date_str,
        "initial_capital_usd": INITIAL_CAPITAL,
        "rebalance_every_trading_days": REBALANCE_EVERY_DAYS,
        "tx_cost_bps": TX_COST_BPS,
        "tickers": TICKERS,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "strategies": strategies,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LEDGER_JSON.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    pd.DataFrame(hist_rows).to_csv(HISTORY_CSV, index=False)
    pd.DataFrame(trade_rows).to_csv(TRADES_CSV, index=False)
    return ledger


def step_forward(ledger: dict, prices: pd.DataFrame) -> tuple[dict, int]:
    last_done = pd.Timestamp(ledger["last_processed_date"])
    new_dates = [d for d in prices.index if d > last_done]
    if not new_dates:
        return ledger, 0

    returns = prices.pct_change().dropna()
    hist_df = pd.read_csv(HISTORY_CSV)
    trades_df = pd.read_csv(TRADES_CSV)
    new_hist_rows = []
    new_trade_rows = []
    tx_rate = ledger["tx_cost_bps"] / 10_000.0

    for dt in new_dates:
        date_str = dt.strftime("%Y-%m-%d")
        px_today = prices.loc[dt, TICKERS].values.astype(float)

        for name, st in ledger["strategies"].items():
            prev_rows = hist_df[hist_df["Strategy"] == name]
            prev_val = float(prev_rows["Value_USD"].iloc[-1]) if not prev_rows.empty else INITIAL_CAPITAL
            shares = np.array([st["shares"][t] for t in TICKERS], dtype=float)
            val = float(np.dot(shares, px_today)) + float(st.get("cash", 0.0))

            st["days_since_rebalance"] = int(st["days_since_rebalance"]) + 1
            rebalanced = False

            if st["days_since_rebalance"] >= REBALANCE_EVERY_DAYS:
                # Rebalance strictly using past returns ending BEFORE today (zero look-ahead bias)
                window = returns.loc[returns.index < dt].iloc[-LOOKBACK_DAYS:]
                if len(window) >= 126:
                    target_w = target_weights_for(name, window)
                    current_vals = shares * px_today
                    current_w = current_vals / val if val > 0 else np.zeros_like(target_w)
                    turnover = float(np.sum(np.abs(target_w - current_w))) / 2.0
                    cost_usd = turnover * val * tx_rate
                    net_val = max(val - cost_usd, 0.0)
                    new_shares = (net_val * target_w) / px_today
                    deltas = new_shares - shares
                    for t, d_s, px in zip(TICKERS, deltas, px_today):
                        if abs(d_s * px) >= 1.0:
                            new_trade_rows.append({
                                "Date": date_str,
                                "Strategy": name,
                                "Ticker": t,
                                "Action": "BUY" if d_s > 0 else "SELL",
                                "Shares_Delta": round(float(d_s), 6),
                                "Price": round(float(px), 4),
                                "Notional_USD": round(float(abs(d_s * px)), 2),
                                "Cost_USD": round(float(cost_usd / max(1, np.sum(np.abs(deltas * px_today) >= 1.0))), 4),
                            })
                    shares = new_shares
                    val = net_val
                    st["shares"] = {t: round(float(s), 8) for t, s in zip(TICKERS, shares)}
                    st["target_weights_pct"] = {t: round(float(wt * 100), 2) for t, wt in zip(TICKERS, target_w)}
                    st["last_rebalance_date"] = date_str
                    st["days_since_rebalance"] = 0
                    st["cumulative_costs_usd"] = round(float(st.get("cumulative_costs_usd", 0.0)) + cost_usd, 4)
                    rebalanced = True

            st["peak_value"] = max(float(st["peak_value"]), val)
            dd_pct = (val / st["peak_value"] - 1.0) * 100.0
            daily_pnl = val - prev_val
            daily_ret = (daily_pnl / prev_val * 100.0) if prev_val > 0 else 0.0
            total_ret = (val / INITIAL_CAPITAL - 1.0) * 100.0

            row = {
                "Date": date_str,
                "Strategy": name,
                "Value_USD": round(val, 2),
                "Daily_PnL_USD": round(daily_pnl, 2),
                "Daily_Return_pct": round(daily_ret, 3),
                "Total_Return_pct": round(total_ret, 3),
                "Drawdown_pct": round(dd_pct, 3),
                "Rebalanced": rebalanced,
            }
            new_hist_rows.append(row)
            hist_df = pd.concat([hist_df, pd.DataFrame([row])], ignore_index=True)

        ledger["last_processed_date"] = date_str

    ledger["updated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    LEDGER_JSON.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    hist_df.to_csv(HISTORY_CSV, index=False)
    if new_trade_rows:
        trades_df = pd.concat([trades_df, pd.DataFrame(new_trade_rows)], ignore_index=True)
        trades_df.to_csv(TRADES_CSV, index=False)
    return ledger, len(new_dates)


def write_markdown_report(ledger: dict, prices: pd.DataFrame) -> None:
    as_of = pd.Timestamp(ledger["last_processed_date"])
    px_map = {t: float(prices.loc[as_of, t]) for t in TICKERS}
    hist_df = pd.read_csv(HISTORY_CSV)

    lines = [
        "# Paper-Trading Portfolio — Live Daily Status",
        "",
        f"- **Mode:** Simulation 100% fictive (*zero real money, zero broker orders*)",
        f"- **Start Date:** `{ledger['start_date']}` · **Last Market Close:** `{ledger['last_processed_date']}`",
        f"- **Rebalancing:** Every `{ledger['rebalance_every_trading_days']}` trading days (~monthly) · **Costs:** `{ledger['tx_cost_bps']}` bps",
        "",
        "## Portfolio Summary ($10,000 Initial Each)",
        "",
        "| Strategy | Value ($) | Daily P&L | Total Return | Drawdown | Next Rebal. In |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, st in ledger["strategies"].items():
        latest = hist_df[hist_df["Strategy"] == name].iloc[-1]
        left = max(0, REBALANCE_EVERY_DAYS - int(st["days_since_rebalance"]))
        lines.append(
            f"| **{name}** | ${latest['Value_USD']:,.2f} | "
            f"{latest['Daily_PnL_USD']:+.2f} ({latest['Daily_Return_pct']:+.2f}%) | "
            f"{latest['Total_Return_pct']:+.2f}% | {latest['Drawdown_pct']:.2f}% | {left} trading days |"
        )

    lines.extend(["", "## Current Shares & Weights", ""])
    for name, st in ledger["strategies"].items():
        total_v = sum(st["shares"][t] * px_map[t] for t in TICKERS)
        parts = [f"`{t}`: **{st['shares'][t] * px_map[t] / total_v * 100:.1f}%** ({st['shares'][t]:.2f} sh @ ${px_map[t]:.2f})"
                 for t in TICKERS if st["shares"][t] > 0.0001]
        lines.append(f"- **{name}:** " + " · ".join(parts))

    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily Paper-Trading Portfolio Tracker")
    parser.add_argument("--offline", action="store_true", help="Skip Yahoo Finance download and use cached CSV.")
    args = parser.parse_args()

    prices = pd.read_csv(DATA_CSV, index_col="Date", parse_dates=True)
    if not args.offline:
        try:
            prices = refresh_prices_online(prices)
        except Exception as exc:
            print(f"[warn] Online refresh unavailable ({exc}); continuing with cached CSV up to {prices.index.max().date()}.")

    if not LEDGER_JSON.exists():
        ledger = init_ledger(prices)
        print(f"Initialized Day 0 paper portfolio on {ledger['start_date']} ($10,000 per strategy).")
    else:
        ledger = json.loads(LEDGER_JSON.read_text(encoding="utf-8"))
        ledger, added = step_forward(ledger, prices)
        print(f"Processed {added} new trading day(s). Latest close: {ledger['last_processed_date']}.")

    write_markdown_report(ledger, prices)
    print("\n" + REPORT_MD.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
