# LinkedIn Post Drafts (Review Before Publishing)

## Version Anglaise (Recommended for International Finance Recruiters)

Over the past few days, I built an open-source **Multi-Asset Portfolio Optimizer & Walk-Forward Backtest** in Python — using 10+ years of real daily market data (**2016–2026, 2,757 trading days** across `SPY`, `VGK`, `EEM`, `IEF`, and `GLD`).

Instead of stopping at the textbook efficient frontier, I wanted to test what actually holds up **out-of-sample** with **zero look-ahead bias**, rolling 2-year estimation windows, semi-annual rebalancing, and `5 bps` transaction costs.

3 results that surprised me:
1. **The 60/40 risk illusion:** Put 60% of capital in US equities (`SPY`) and 40% in Treasuries (`IEF`), and **`96.8%` of total portfolio risk** still comes from equities. True **Risk Parity (ERC)** balances risk at exact `20%` per asset — which requires `~51%` in Treasuries.
2. **Shrinkage & caps matter out-of-sample:** Adding **Ledoit-Wolf covariance shrinkage** and a `40%` single-asset cap to Max Sharpe cut volatility (`13.5% → 12.4%`), reduced max drawdown by **3 points** (`-23.8% → -20.8%`), lowered turnover (`40.9% → 31.4%`), and delivered the highest **Calmar ratio (`0.42`)**.
3. **Regime shifts humble every model:** When inflation drove stock–bond correlations positive in 2022, bond-heavy Risk Parity fell `-17.7%`, while a gold-diversified Max Sharpe (LW) limited losses to `-14.9%`.

Still, a humble `60/40` achieved a `0.52` Sharpe (vs `0.51` for LW Max Sharpe) with **7× lower turnover** — a textbook illustration of Markowitz estimation error (*DeMiguel et al., 2009*).

I also packaged an interactive browser simulator (and Streamlit app) to test custom weights, drawdowns, and Euler risk contributions live.

Code: https://github.com/VNasp03/markowitz-portfolio-backtest  
Interactive simulator: https://vnasp03.github.io/markowitz-portfolio-backtest/

Feedback from Asset Management / Quant practitioners is very welcome!

#QuantitativeFinance #AssetManagement #PortfolioOptimization #Python #RiskParity #Finance #emlyon #MinesSaintEtienne

---

## Version Française

Ces derniers jours, j'ai développé en Python un **optimiseur de portefeuille multi-actifs et moteur de backtest walk-forward** sur plus de 10 ans de données réelles (**2016–2026, 2 757 jours de bourse** sur `SPY`, `VGK`, `EEM`, `IEF` et `GLD`).

L'objectif : dépasser la frontière efficiente théorique pour tester ce qui tient réellement **hors échantillon** (*zero look-ahead bias*, fenêtre glissante 2 ans, rebalancement semestriel, `5 bps` de frais de transaction).

3 enseignements concrets :
1. **L'illusion du risque du 60/40** : avec 60 % en actions US (`SPY`) et 40 % en obligations (`IEF`), **`96,8 %` du risque total** provient des actions. La **Risk Parity (ERC)** équilibre exactement le risque à `20 %` par actif (ce qui exige ~51 % d'obligations).
2. **Ledoit-Wolf & plafond de concentration** : appliquer le *shrinkage* de Ledoit-Wolf et un cap de `40 %` par actif réduit la volatilité (`13,5 % → 12,4 %`), le drawdown max de **3 points** (`-23,8 % → -20,8 %`), le turnover (`40,9 % → 31,4 %`) et offre le meilleur **ratio de Calmar (`0,42`)**.
3. **Le choc de 2022** : quand la corrélation actions–obligations est redevenue positive, la Risk Parity a reculé de `-17,7 %`, contre `-14,9 %` pour Max Sharpe (LW) diversifié avec l'or (`GLD`).

Et un simulateur interactif (navigateur & Streamlit) permet de tester ses propres allocations en direct.

Code & graphiques : https://github.com/VNasp03/markowitz-portfolio-backtest  
Simulateur interactif : https://vnasp03.github.io/markowitz-portfolio-backtest/

Preneur de tout retour de professionnels en Asset Management / Quant !

#Finance #AssetManagement #Quant #Python #GestionDePortefeuille #RiskParity #emlyon #MinesSaintEtienne
