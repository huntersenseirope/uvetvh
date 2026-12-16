## Key Observations & Research Limitations

### 1. Survivorship Bias and Inflated Absolute Returns (D-004)
- The reported annualised returns of approximately 20% are likely inflated due to survivorship bias and hindsight.
- The stock universe was constructed using today's prominent companies rather than historical index constituents.
- This introduces selection bias because companies that performed poorly or disappeared from the index are not adequately represented.
- Consequently, absolute performance figures should not be interpreted as realistic estimates of achievable market returns.
- **Research implication:** Comparisons between strategies under identical assumptions are more meaningful than the absolute return figures.

### 2. Rebalancing: Lower Returns but Higher Risk-Adjusted Performance
- Monthly rebalancing resulted in lower overall returns but improved the Sharpe ratio.
- Rebalancing periodically reduces exposure to stocks that have appreciated significantly, such as NVDA and TSLA, while increasing allocations to relatively underperforming holdings.
- This reduces portfolio concentration and helps control volatility.
- In contrast, the buy-and-hold strategy gradually became increasingly concentrated in a small number of high-performing stocks.
- **Research implication:** Higher returns do not necessarily indicate better portfolio efficiency. Risk-adjusted performance and diversification must also be considered.

### 3. Momentum Strategy: Higher Returns with Greater Risk
- The momentum strategy generated the highest CAGR and final NAV, reaching approximately **7.7x** the initial investment.
- However, it also recorded the lowest Sharpe ratio among the three evaluated strategies.
- Its portfolio is concentrated in approximately 10 stocks, creating additional concentration risk.
- The strategy also exhibits relatively high trading activity, with approximately six portfolio turnovers per year.
- **Research implication:** Momentum generates stronger absolute returns in this experiment but does not necessarily deliver superior risk-adjusted performance.

### 4. Statistical Significance of Sharpe Ratio Differences
- Sharpe ratio differences between the evaluated strategies should be interpreted cautiously.
- Over a 10-year evaluation period, the estimated standard error of the Sharpe ratio can be approximately ±0.4, depending on the return distribution and sampling assumptions.
- Observed differences of approximately 0.05–0.10 between strategies are therefore unlikely to establish statistically meaningful superiority on their own.
- Small numerical improvements should not automatically be interpreted as evidence that one strategy consistently outperforms another.
- **Research implication:** The paper should incorporate:
  - Ablation studies to measure the contribution of individual model components.
  - Bootstrapped confidence intervals to assess the uncertainty of performance estimates.
  - Statistical comparisons across strategies.
  - Conservative and evidence-based claims when interpreting results.

### 5. Transaction Costs and Their Impact on Strategy Performance
- Transaction costs have a measurable impact on portfolio performance, even for relatively slow-trading strategies.
- For the evaluated strategy, increasing transaction costs from 0 to 50 basis points reduced the Sharpe ratio from **0.975 to 0.854**.
- Although the reduction is relatively moderate, it demonstrates that transaction costs cannot be ignored.
- Momentum strategies experience greater trading activity, making them more sensitive to transaction costs.
- An ML model forecasting 5-day returns is expected to generate substantially more frequent trading signals, potentially increasing turnover and execution costs.
- **Research implication:** The existing transaction-cost results should serve as a baseline when evaluating the economic viability of higher-frequency ML-driven strategies.

---

### Overall Research Takeaways

- Absolute returns must be interpreted in the context of survivorship bias and historical stock-universe construction.
- Risk-adjusted performance is as important as CAGR and final portfolio value.
- Higher returns can come at the expense of diversification and increased portfolio risk.
- Small Sharpe ratio differences do not establish statistical superiority.
- Transaction costs and portfolio turnover must be incorporated into realistic model evaluation.
- Future experiments should prioritise robust validation, ablation studies, statistical confidence intervals, and out-of-sample performance.

**Research Principle:** The objective is not simply to demonstrate higher historical returns, but to establish whether AI-driven features provide statistically meaningful and economically valuable improvements over traditional quantitative investment strategies.

---
## Results since the baselines (appended 2026-12-20)
Note: the sections above use the 2017-2026 window and a 0% risk-free rate. Each section below states its own window and risk-free assumption. All strategy numbers are net of 10 bps total cost unless stated. Absolute returns are inflated by the hindsight-selected universe (D-004); compare strategies, not levels.

### 6. Return forecaster gbm_v1 (MLflow: gbm_forecaster)
- Target: cross-sectional rank of 5-day forward return; features ranked per day; fixed conservative LightGBM settings; 14 walk-forward folds (3-year minimum train, 6-month test, 10-day embargo). Out-of-sample 2020-01-06 to 2026-12-18.
- Signal: mean IC 0.0169 (t 1.87, ICIR 0.096) vs best single feature mom_12_1 IC 0.0197 (t 1.16). Steadier, not stronger. Per-fold IC ranged -0.019 to +0.050 (fold noise is about +/-0.035).
- Backtest, same window, rf 0%: Sharpe EW buy-and-hold 0.914, EW monthly 0.949, Momentum top-10 0.930, ML monthly 0.916, ML weekly 0.900. All within noise (Sharpe SE about 0.5 over 7 years).
- Costs: ML weekly top-10 turns over about 53x per year. Sharpe by total cost: 0 bps 1.110, 5 bps 1.005, 10 bps 0.900, 25 bps 0.585, 50 bps 0.060.
- Null test (300 random top-10 weekly portfolios, gross): ML Sharpe 1.110 vs random mean 0.888 (sd 0.156, 5th-95th percentile 0.643 to 1.136). 8.0% of random portfolios did at least as well. Not significant at 5%.
- Takeaway: weak, unproven selection signal; unprofitable after costs at weekly frequency. Random picks earn about 0.89 gross in this universe, so absolute Sharpe is not evidence of skill.

### 7. Volatility forecasters vol_v1 (MLflow: vol_forecaster)
- Target: realised vol over days t+2..t+22; loss QLIKE; embargo 25 days. Out-of-sample 2020-01-06 to 2026-11-17, 86,350 stock-days.
- QLIKE (lower is better): naive 0.558, EWMA 0.489, HAR 0.461, GBM 0.516. HAR is 17% better than naive. R2 of log vol: 0.20 / 0.29 / 0.38 / 0.36.
- Contrast: volatility is forecastable (R2 0.38 vs naive 0.20, part of which is just "TSLA is riskier than KO") while direction is barely forecastable (IC about 0.02).
- 2020 failure: fold 1 trained on calm 2017-2019. Mean target 0.513 vs HAR 0.384 and GBM 0.362 (under-prediction); EWMA 0.504 and naive 0.488 tracked. 2020 QLIKE: naive 1.535, EWMA 1.550, HAR 1.673, GBM 2.045. GBM beat HAR in 2024-2026. Trees cannot extrapolate beyond the training vol range.

### 8. Risk sizing sizing_v1 (MLflow: risk_sizing)
- Window 2020-01-06 to 2026-11-17, monthly rebalance, rf 0%.
- Inverse-vol weights (naive / HAR / GBM): Sharpe 0.912 / 0.939 / 0.946 vs EW monthly 0.970; max drawdown about -31 to -32% vs -33.1%. No benefit: it underweights the high-vol winners of a hindsight universe. Naive forecast turns over 3.1x per year vs 1.6x for HAR/GBM.
- EW + 15% vol target: Sharpe 1.031, CAGR 14.9% (vs 18.6%), max drawdown -23.1%, Calmar 0.65 (vs 0.56). Min exposure 0.19 (2020-03-31). Cost: 2020 return +4.9% vs +23.5% (de-risked after the drop, re-invested late).

### 9. Regime model hmm_v1 and regime sizing (MLflow: regime_hmm, regime_sizing). Pre-registered as D-022, scored in D-023
- 3-state Gaussian HMM on equal-weight market return and log 10-day vol, refit per fold, FILTERED probabilities only (smoothed ones leak; tested).
- Next-21d market vol by regime: calm 0.121, normal 0.148, turbulent 0.269 (2.2x calm). Share of days: 30% / 52% / 18%.
- Spearman with next-21d vol: P(turbulent) 0.383 vs trailing 21d vol 0.512.
- Covid: peak 2020-02-19, P(turbulent) above 50% on 2020-02-24 (market -5.2%), back below 50% on 2020-07-16 (market +43.6% off the trough).
- Window 2020-01-06 to 2026-12-18, rf 0%: EW monthly Sharpe 0.949 / MaxDD -33.1%; VolTarget monthly 1.009 / -23.1%; VolTarget weekly 1.003 / -19.9%; Regime weekly 0.642 / -23.5% (CAGR 7.8%, turnover 5.9x per year).
- Hypotheses: H1 pass, H2 pass in letter only (worse risk-adjusted), H3 fail (2020: -1.9% vs +4.9%).
- Takeaway: the HMM recognises crises but, as an exposure switch, is dominated by simple vol targeting (binary exposure, late release, whipsaws in 2022 and 2025).

### 10. Cash earns interest cash_rerun_v1 (MLflow: cash_fix). Pre-registered as D-024, scored in D-025
- Rates: Yahoo ^IRX 13-week T-bill yield (FRED download was blocked). Pure T-bill CAGR over the window: 2.914%.
- Excess Sharpe: VolTarget monthly 0.827, VolTarget weekly 0.808, EW monthly 0.804, Regime weekly 0.446. Calmar: 0.645 / 0.694 / 0.548 / 0.353.
- A 0% risk-free Sharpe overstated every strategy by about 0.15 to 0.20. Interest on cash added only 0.2 to 0.4 points of CAGR.
- Takeaway: vol targeting is a drawdown tool (max drawdown -33% to -20%, costs about 4 points of CAGR), not an alpha source.

### Trial counter (for multiple-testing honesty in the paper)
Model/strategy runs logged in MLflow: gbm_v1, vol_v1, sizing_v1, hmm_v1, regime_sizing_v1 = 5 trials; cash_rerun_v1 is a measurement correction. GARCH (garch_v1, pre-registered D-026) is pending. No hyperparameter was tuned on test folds.

### Overall takeaways (update)
- Direction is hard to forecast; volatility is not. Real value so far is in risk estimation, not stock picking.
- Every "improvement" must be judged on drawdown, costs and uncertainty, not on a single Sharpe number.
- Pre-registered hypotheses were not always right (H3 failed), and the log says so. That is what makes the positive findings believable.

### 11. GARCH baseline garch_v1 (MLflow: vol_forecaster). Pre-registered as D-026, scored in D-027
- Zero-mean GARCH(1,1) per stock and fold, fitted on training returns only; same rows, folds and embargo as vol_v1. 700 fits, 17 fallbacks. Median persistence 0.957 (shock half-life about 16 trading days).
- QLIKE on identical 86,350 rows: naive 0.558, EWMA 0.489, HAR 0.461, GBM 0.516, GARCH 0.440.
- By year, GARCH best in 2024, 2025, 2026; HAR best in 2021, 2022, 2023; naive best in 2020 (1.535 vs GARCH 1.561, HAR 1.673, GBM 2.045).
- About 80% of GARCH's lead over HAR comes from 2020; fold-1 mean forecast 0.357 vs target 0.513, so GARCH under-predicted the Covid level as HAR did.
- Hypotheses: H4 pass, H5 pass. Takeaway: GARCH and HAR are comparable; no model handles a regime it has not seen. Formal significance test (Diebold-Mariano, HAC) still to do.
- Trial counter (supersedes the one above): 6 trials, 7 MLflow runs.


---

[📡 free trading signals — daily picks](https://194-242-56-10.sslip.io/m/gh)
