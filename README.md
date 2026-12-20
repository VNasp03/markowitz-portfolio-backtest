# Multi-Asset Portfolio Optimizer & Out-of-Sample Backtest (2016–2026)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![SciPy](https://img.shields.io/badge/Optimization-SLSQP-0284c7)
![Scikit-Learn](https://img.shields.io/badge/Covariance-Ledoit--Wolf-059669)
![License](https://img.shields.io/badge/License-MIT-slate)

A reproducible, **zero-look-ahead** quantitative portfolio construction and walk-forward backtesting engine across **5 global ETFs** (`2016-01-04` → `2026-12-18`, **2,757 trading days**), comparing classical Markowitz Mean-Variance optimization, **Ledoit-Wolf covariance shrinkage**, **Equal Risk Contribution (Risk Parity)**, and institutional benchmarks (`60/40`, `1/N`).

> Built by **Martin Apard** — Dual Degree FUSION (*Mines Saint-Étienne* & *emlyon business school*)

### 👉 [Launch Interactive Browser Simulator (GitHub Pages)](https://vnasp03.github.io/markowitz-portfolio-backtest/)

---

## Asset Universe
| Ticker | Asset Class | Role | Ann. Return ($\mu$) | Ann. Vol ($\sigma$) |
|---|---|---|---:|---:|
| `SPY` | US Equities (S&P 500) | Growth engine | 14.97% | 17.84% |
| `VGK` | Europe Equities | Regional equity diversification | 9.73% | 18.82% |
| `EEM` | Emerging Markets Equities | High-beta growth | 9.97% | 21.31% |
| `IEF` | US Treasuries 7–10Y | Duration / defensive ballast | 1.19% | 6.54% |
| `GLD` | Gold | Inflation / crisis hedge | 12.17% | 16.74% |

---

## Mathematical Framework

1. **Mean-Variance Portfolio Stats:**
   $$R_p = w^\top \mu, \qquad \sigma_p = \sqrt{w^\top \Sigma w}, \qquad \text{Sharpe} = \frac{R_p - R_f}{\sigma_p}$$
   Long-only constrained optimization solved with `SLSQP`: $\sum_i w_i = 1$, $0 \le w_i \le w_{\max}$.

2. **Ledoit-Wolf Shrinkage Covariance:**
   $$\hat{\Sigma}_{\text{LW}} = (1 - \delta) S + \delta F$$
   Reduces estimation noise and shrinks the covariance matrix condition number (`27.08 → 25.05`, avg. rolling $\delta = 0.0348$).

3. **Equal Risk Contribution (Risk Parity — ERC):**
   Using Euler's theorem on homogeneous functions ($\sum_i RC_i = \sigma_p$):
   $$RC_i = w_i \frac{(\Sigma w)_i}{\sigma_p} \quad \Longrightarrow \quad \min_w \sum_{i=1}^N \left(\frac{RC_i}{\sigma_p} - \frac{1}{N}\right)^2$$

4. **Walk-Forward Out-of-Sample Protocol:**
   - **Lookback:** rolling 2 years (`504` trading days) — *only past data used*.
   - **Rebalancing:** semi-annual (`126` trading days) with organic weight drift between dates.
   - **Costs:** `5 bps` (`0.05%`) one-way transaction cost on turnover.
   - **Risk-free benchmark:** `R_f = 3.0%` annualized.

---

## Key Out-of-Sample Results (`2018-01-04` → `2026-12-18`)

| Strategy | Final Value (`$10k`) | Total Return | CAGR | Vol | Sharpe | Sortino | Max DD | Calmar | Daily CVaR 95% | Turnover / yr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Max Sharpe (Sample, 60% cap)** | **$22,131** | **+120.31%** | **9.24%** | 13.47% | 0.50 | 0.64 | -23.82% | 0.39 | -2.06% | 40.9% |
| **Max Sharpe (Ledoit-Wolf, 40% cap)** | $21,430 | +113.29% | 8.85% | 12.39% | 0.51 | **0.67** | -20.84% | **0.42** | -1.86% | 31.4% |
| **Min Volatility (Sample)** | $15,690 | +56.67% | 5.15% | **7.29%** | 0.32 | 0.44 | **-17.74%** | 0.29 | **-1.05%** | 13.0% |
| **Min Volatility (Ledoit-Wolf)** | $15,607 | +55.84% | 5.09% | **7.29%** | 0.31 | 0.43 | -18.04% | 0.28 | **-1.05%** | 13.1% |
| **Risk Parity (ERC, LW)** | $17,043 | +69.88% | 6.11% | 8.43% | 0.39 | 0.54 | -20.04% | 0.30 | -1.23% | 8.7% |
| **60/40 Benchmark (`SPY/IEF`)** | $20,789 | +107.40% | 8.51% | 11.14% | **0.52** | **0.67** | -21.38% | 0.40 | -1.68% | **4.5%** |
| **Equal-Weight (`1/N`)** | $19,586 | +94.87% | 7.75% | 12.30% | 0.43 | 0.56 | -23.00% | 0.34 | -1.81% | 5.4% |

### 3 Empirical Takeaways
1. **The 60/40 Risk Illusion:** Allocating `60%` capital to `SPY` and `40%` to `IEF` puts **`96.8%` of total portfolio risk** inside equities — versus exact **`20% / 20% / 20% / 20% / 20%`** under Risk Parity (requiring `50.5%` in `IEF`).
2. **Shrinkage + Caps Work Out-of-Sample:** Moving from Sample `60%`-cap to Ledoit-Wolf `40%`-cap cuts volatility (`13.47% → 12.39%`), trims max drawdown by `3 pts` (`-23.82% → -20.84%`), reduces turnover (`40.9% → 31.4%`), and delivers the **highest Calmar ratio (`0.42`)**.
3. **2022 Rate-Hike Stress Test:** When inflation pushed stock–bond correlation positive in 2022, bond-heavy Risk Parity lost `-17.69%`, while Gold-diversified `Max Sharpe (LW, 40%)` limited the drop to **`-14.85%`**.

---

## Visualizations

![Efficient Frontier: Sample vs Ledoit-Wolf](outputs/01_efficient_frontier.png)
![Walk-Forward OOS Backtest](outputs/02_out_of_sample_backtest.png)
![Underwater Drawdown Curves](outputs/03_drawdowns.png)
![Correlation Matrix & Dynamic Weights](outputs/04_correlation_and_weights.png)
![Capital Weight vs Euler Risk Contribution](outputs/05_risk_contribution.png)
![Sensitivity Heatmap & Crisis Stress Tests](outputs/06_sensitivity_and_crises.png)

---

## Companion Study — Systematic Stock Momentum (`The Knight`, 2022–2026)

As a **separate companion experiment** — using an active, rules-based equity momentum & volatility-sizing engine across **150 global single stocks** (`50` FR/EU, `50` US, `50` Asia) in **EUR** — see [**`VNasp03/the-knight-paper-trader`**](https://github.com/VNasp03/the-knight-paper-trader) ([Live Paper-Trading Dashboard](https://vnasp03.github.io/the-knight-paper-trader/)).

![The Knight — 4Y Systematic Backtest (2022–2026, EUR)](outputs/07_the_knight_4y_backtest.png)

| Strategy (`2022-12-20` → `2026-12-18`, `€10,000` init., `5 bps`) | Final Value (`€`) | Total Return | CAGR | Vol | Sharpe | Max DD | Calmar | Trades | Fees (`€`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **The Knight — Let Winners Run** *(live rule)* | **€24,349** | **+143.49%** | **25.06%** | 18.98% | **1.12** | -24.46% | **1.02** | 141 | €51.21 |
| **The Knight — RSI > 72 Trim** *(ablation)* | €19,191 | +91.91% | 17.80% | 15.88% | 0.92 | -21.92% | 0.81 | 548 | €129.17 |
| **SPY Buy & Hold (EUR)** | €19,888 | +98.88% | 18.86% | 17.10% | 0.92 | -23.81% | 0.79 | 1 | €5.00 |
| **60/40 `SPY/IEF` (EUR)** | €16,209 | +62.09% | 12.90% | **12.80%** | 0.78 | **-19.37%** | 0.67 | 1 | €5.00 |

> **Methodological Note (No Apples-to-Oranges Mixing):** These numbers are intentionally **kept separate** from the `2018–2026` USD 5-ETF Markowitz backtest above because they differ in **time window** (`4Y` bull-tilted cycle vs `9Y` incl. 2018/2020/2022), **base currency** (`EUR` vs `USD`), and **asset universe** (`150` single stocks vs `5` ETFs). Moreover, single-stock historical simulations carry **survivorship bias** (today's 2026 universe excludes historical delistings/bankruptcies) — which is why *The Knight* now runs forward in real time via automated virtual paper trading.

---

## Interactive Apps
- **Live Browser Simulator (zero install):** Open **[vnasp03.github.io/markowitz-portfolio-backtest](https://vnasp03.github.io/markowitz-portfolio-backtest/)** to play with real weekly ETF returns, sliders, presets, Euler risk bars, and the efficient frontier.
- **Streamlit App:**
  ```bash
  streamlit run app.py
  ```

---

## Quickstart & Reproduction

```bash
git clone https://github.com/VNasp03/markowitz-portfolio-backtest.git
cd markowitz-portfolio-backtest
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# (Optional) Refresh data from Yahoo Finance
python download_data.py

# Run full v2 backtest, sensitivity grid & regenerate 6 charts + simulator JSON
python markowitz_backtest.py

# Launch interactive Streamlit app
streamlit run app.py
```

---

## Repository Structure

```text
markowitz-portfolio-backtest/
├── data/
│   └── etf_prices.csv                  # Cached real daily prices (2016–2026)
├── docs/
│   ├── interactive_simulator.html      # Zero-dependency GitHub Pages simulator
│   └── LINKEDIN_POST.md                # Ready-to-publish EN/FR post drafts
├── outputs/
│   ├── 01_efficient_frontier.png
│   ├── 02_out_of_sample_backtest.png
│   ├── 03_drawdowns.png
│   ├── 04_correlation_and_weights.png
│   ├── 05_risk_contribution.png
│   ├── 06_sensitivity_and_crises.png
│   ├── 07_the_knight_4y_backtest.png   # Companion study (separate EUR/4Y universe)
│   ├── optimal_weights_full_sample.csv
│   ├── summary_metrics.csv / .json
│   ├── crisis_stress_tests.csv
│   └── simulator_data.json
├── app.py                              # Interactive Streamlit app
├── download_data.py                    # Yahoo Finance downloader
├── markowitz_backtest.py               # v2 optimization & walk-forward engine
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Limitations & Disclaimer
- Uses a single fixed risk-free rate (`3.0%`) rather than historical time-varying Treasury bill rates.
- Excludes taxes, bid-ask slippage beyond the flat `5 bps` assumption, and management expense differences (already reflected in adjusted close ETF prices).
- Lookback sensitivity (`3Y` Sharpe `0.72` vs `2Y` `0.51`) starts on a shorter out-of-sample window due to warm-up; parameters should never be cherry-picked ex post.
- **Educational research only** — not investment advice.
