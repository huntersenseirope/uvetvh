## D-002 | 2026-12-19
- **Decision:** Windows + PowerShell dev environment; folder layout follows the handoff scaffold (backend/app, mcp_servers, frontend).
- **Status:** Accepted

## D-003 | 2026-12-19
- **Decision:** Stage 1 = collect and cache all raw data (point-in-time). Stage 2 = backtester and baselines first, then models in dependency order (volatility, regime, LightGBM, FinBERT, portfolio optimisation). Not "train everything first".
- **Why:** Models can't be judged without the backtester; keeps an end-to-end slice early.
- **Status:** Accepted

## D-004 | 2026-12-19
- **Decision:** Universe = 50 US large-cap stocks (NYSE + Nasdaq), daily bars from 2016-01-01, listed in configs/universe.yaml.
- **Why:** Liquid, well-covered by filings/news, enough history for walk-forward testing.
- **Known limitation:** Chosen with hindsight (survivorship/selection bias). Mitigations: sector diversity, include weak performers, robustness test on a second universe later; disclose in the paper.
- **Status:** Accepted

## D-005 | 2026-12-19
- **Decision:** Hybrid compute. Data, EDA, backtester and classical models run locally; GPU models (FinBERT, deep nets, optional RL) train on Colab. Code in GitHub, data/models/MLflow logs on Google Drive.
- **Why:** Free GPU for the heavy models; CPU models don't need it; keeps runs reproducible.
- **Risks:** Session timeouts (checkpoint to Drive), Drive latency (use large Parquet files).
- **Status:** Accepted

## D-006 | 2026-12-19
- **Decision:** Store raw daily OHLCV as a single long-format Parquet (data/raw/prices_daily.parquet) with both close and adj_close plus a downloaded_at timestamp. Returns are always computed from adj_close.
- **Why:** Avoids fake split crashes; keeps lineage for reproducibility.
- **Limitation:** yfinance is unofficial and may revise history; we keep timestamped snapshots.
- **Status:** Accepted

## D-007 | 2026-12-19
- **Decision:** Data quality audit (duplicates, nulls, impossible prices, zero volume, calendar alignment, extreme returns) is a mandatory gate before any feature or model uses a dataset. Script: backend/app/data/check_quality.py.
- **Status:** Accepted

## D-008 | 2026-12-19
- **Decision:** All modelling uses daily log returns computed from adj_close. EDA findings recorded in docs/EDA_NOTES.md; figures in docs/figures/.
- **Findings feed design:** fat tails -> no normal-distribution VaR; vol clustering -> dedicated volatility model; crisis correlation spikes -> regime model + concentration limits.
- **Status:** Accepted

## D-009 | 2026-12-19
- **Decision:** Timing convention: a row at date t holds only information known at the close of t. Decisions are made after the close of t and executed at the close of t+1 (one-day delay). Targets: fwd_ret_1d = log(P[t+2]/P[t+1]), fwd_ret_5d = log(P[t+6]/P[t+1]).
- **Why:** Prevents same-bar lookahead; conservative and realistic for daily bars.
- **Status:** Accepted

## D-010 | 2026-12-19
- **Decision:** Every feature function must pass the truncation test (tests/test_no_lookahead.py) before it is used in a model. New features are added to compute_features() only.
- **Status:** Accepted

## D-011 | 2026-12-19
- **Decision:** Single backtester (backend/app/backtest/engine.py) scores every strategy: 1-day execution delay, 10 bps default total cost (5 commission/spread + 5 slippage) on turnover, weight drift tracked, Sharpe with 0% risk-free rate. Cost sensitivity (0-50 bps) reported for every strategy.
- **Why:** Fair, identical judging for baselines, ML models and agents.
- **Limitations:** Constant cost assumption (no market-impact model); no short selling or leverage; SPY and 60/40 baselines pending ETF data.
- **Status:** Accepted

## D-012 | 2026-12-19
- **Decision:** Walk-forward = expanding window, min 3 years train, 6-month test blocks, 10-day embargo (label horizon 5d + 1d delay + margin). All ML models must use backend/app/backtest/splits.py.
- **Status:** Accepted

## D-013 | 2026-12-19
- **Decision:** Walk-forward keeps a shorter final fold so the most recent days are never dropped. The window after the chosen LLM's training cutoff is reserved as the "post-cutoff holdout" for agent evaluation (cutoff date to be recorded once the LLM is chosen).
- **Limitation:** The post-cutoff window is only ~5-6 months, so statistical power is low; report with confidence intervals. It grows as the system keeps paper trading forward (live out-of-sample).
- **Status:** Accepted

## D-014 | 2026-12-19
- **Decision:** Raw data is immutable. Known vendor issues are listed here and handled in a documented cleaning step.
- **Known issue:** BRK-B volume on 2021-03-16 and 2021-03-17 is ~1% of normal (suspected vendor glitch; prices to be confirmed normal).
- **Status:** Open (cleaning rule pending)

## Results log (see docs/RESULTS_LOG.md)
- Baselines 2017-2026, 10 bps cost: EW buy-and-hold Sharpe 0.99, EW monthly 1.06, Momentum top-10 0.95. Differences are within noise (SE of Sharpe ~0.4 over 10 years).

## D-014 (update) | 2026-12-19
- **Status:** Resolved. BRK-B volume glitch (2021-03-16/17) confirmed volume-only; prices normal. Rule: volume < 5% of trailing 21-day median (past-only) is replaced by the prior day's volume, inside compute_features, covered by the truncation test. Raw data unchanged.

## D-015 | 2026-12-19
- **Decision:** First ML model = gradient-boosted trees (LightGBM, sklearn fallback) predicting the cross-sectional RANK of the 5-day forward return from cross-sectionally ranked features. Fixed conservative hyperparameters (no tuning on test folds). Primary metric: daily rank IC with non-overlapping t-stat; secondary: backtest net of costs on the same out-of-sample window as baselines.
- **Why:** Ranks neutralise fat tails (EDA) and market-wide moves; IC measures signal quality independent of portfolio construction.
- **Limitation:** Rank features discard absolute volatility/regime level (the regime model will supply this).
- **Status:** Accepted

## D-018 | 2026-12-20
- **Decision:** Volatility forecaster targets realised vol over days t+2..t+22 (H=21), loss = QLIKE, models = naive 21d, EWMA (0.94), HAR (5/21/63d, pooled OLS on log vol), GBM (HAR + market vol, |ret|, 21d return). Walk-forward uses embargo = 25 days (label horizon 21 + 1 delay + margin) instead of 10.
- **Rule:** embargo is set per model from its label horizon (amends D-012).
- **Limitations:** daily close-to-close returns only (no intraday realised vol); overlapping labels make naive standard errors too small (use HAC/block bootstrap for formal tests); exp() back-transform uses Duan smearing.
- **Status:** Accepted

## D-019 | 2026-12-20
- **Result (vol_v1_h21, MLflow):** OOS 2020-01-06 -> 2026-11-17. QLIKE: naive 0.558, EWMA 0.489, HAR 0.461, GBM 0.516. HAR best (-17% vs naive). GBM worst in 2020 (trees cannot extrapolate beyond the training vol range; fold 1 trained on a calm 2017-19) but best in 2024-26.
- **Conclusion:** volatility is forecastable (R2 of log vol 0.38 vs return IC ~0.02). Default sizing forecast = HAR. Formal significance (DM test, HAC) pending.
- **Status:** Accepted (trial count: 2 model runs)

## D-020 | 2026-12-20
- **Decision:** Risk-sizing experiment with pre-specified settings: inverse-vol weights from naive/HAR/GBM forecasts, and portfolio vol targeting (15% target, EWMA 0.94 on the equal-weight portfolio, cap 1.0, monthly). Fixed before results to avoid forking paths. Logged as MLflow experiment risk_sizing (trial count: 3 runs).
- **Limitations:** long-only, no leverage; equal-weight portfolio vol used as the targeting proxy (no covariance model yet); all strategies start in cash until first month-end.
- **Status:** Accepted

## D-021 | 2026-12-20
- **Result (risk_sizing / sizing_v1, MLflow):** 2020-01-06 -> 2026-11-17, 10 bps. EW monthly: Sharpe 0.97, MaxDD -33.1%. InvVol (naive/HAR/GBM): Sharpe 0.91/0.94/0.95, MaxDD ~-31..-32% (no benefit; underweights high-vol winners in a hindsight universe). EW + 15% vol target: Sharpe 1.03, MaxDD -23.1%, CAGR 14.9% vs 18.6%.
- **Fold-1 vol check:** mean target 0.513 vs HAR 0.384 / GBM 0.362 (under-prediction after calm training years); EWMA 0.504 tracks.
- **Decision:** the risk layer will use portfolio vol targeting (cap 1.0) as an exposure scaler; no inverse-vol weighting by default. Vol targeting is framed as a risk tool (drawdown/vol reduction), not alpha. Sharpe differences are within noise.
- **Limitations:** cash earns 0% (to fix with FRED rates); single dominant crash (2020); whipsaw cost in 2020 and 2025 (slow re-entry).
- **Status:** Accepted (trial count: 3 runs)

## D-022 | 2026-12-20 (WRITTEN BEFORE RUNNING regime_hmm / run_regime_sizing)
- **Design (fixed):** 3-state Gaussian HMM on equal-weight market return + log 10d vol, refit per walk-forward fold, filtered probabilities only. Exposure rules: regime = 1 - P(turbulent); vol target = 15%/EWMA vol (as before). Regime and vol-target scaling both tested at weekly rebalance (to separate the signal from the rebalance-frequency effect); monthly vol-target kept as the earlier benchmark.
- **H1:** mean next-21d market vol in the "turbulent" state is >= 1.5x that in the "calm" state.
- **H2:** "Regime weekly" cuts max drawdown vs "EW monthly" by >= 8 percentage points.
- **H3:** "Regime weekly" has a higher 2020 calendar-year return than "VolTarget monthly" (it re-enters sooner after the crash).
- **Rule:** no settings change after seeing results. A change = a new numbered trial, counted in the paper.
- **Status:** Pre-registered

## D-023 | 2026-12-20  (scores D-022)
- **H1 pass** (turbulent/calm next-21d vol = 2.2x), **H2 pass in letter** (MaxDD -23.5% vs -33.1%, but Sharpe 0.64 vs 0.95 and Calmar 0.33 vs 0.55: worse risk-adjusted), **H3 fail** (2020: -1.9% vs +4.9% for VolTarget monthly).
- **Findings:** HMM flags Covid in 5 days (market -5.2%) but releases only on 2020-07-16 (market +43.6% off the trough); binary exposure (min 0.00) and 5.9x/yr turnover; whipsaw losses in 2022 and 2025; P(turb) rank-corr with next-21d vol 0.38 vs trailing vol 0.51; "turbulent" state vol drifts across refits (24%..60%).
- **Conclusion:** as an exposure switch the 3-state vol HMM is dominated by simple vol targeting. Vol targeting (weekly) remains the default risk scaler. No post-hoc tuning of this design; variants count as new trials. Trial count: 5 logged runs.
- **Status:** Accepted


## Open questions
- Universe: top 50 vs 100; fixed-at-start-date to limit survivorship bias?
- News source; LLM provider; vector store; orchestrator (Prefect/Airflow/cron)
## D-024 | 2026-12-20 (WRITTEN BEFORE RUNNING the cash re-run)
- **Decision:** Cash earns the previous day's 3-month T-bill rate in all reported results; Sharpe is reported on excess returns. 0%-cash numbers stay in the table for comparison.
- **Prediction:** (a) vol-target strategies gain the most CAGR (they hold the most cash); (b) the ranking of strategies by excess Sharpe does not change; (c) VolTarget weekly keeps the best Calmar.
- **Note:** fixes the limitation flagged in D-021; not a response to the regime results.
- **Data source:** FRED direct download failed (HTTP 403, later a timeout) from this machine. Rates come from Yahoo ^IRX (13-week T-bill yield, annual %), recorded in the `source` column of data/raw/rf_dtb3.parquet. Same unit and use as FRED DTB3; limitation: not the official series, small definitional differences possible. Yearly averages look right (2021: 0.03, 2023: 5.05).
- **Status:** Pre-registered

## D-025 | 2026-12-20  (scores D-024)
- **Result (cash_fix / cash_rerun_v1, window 2020-01-06 -> 2026-12-18):** pure T-bill CAGR 2.914% (wiring check passed). Excess Sharpe: VolTarget monthly 0.827, VolTarget weekly 0.808, EW monthly 0.804, Regime weekly 0.446. Max drawdown: EW -33.1%, VolTarget weekly -19.9%. Calmar: 0.694 / 0.645 / 0.548 / 0.353.
- **Prediction scores:** (a) partial (largest gain was Regime weekly, +0.4 pts; vol-target +0.2 to +0.3), (b) held, (c) held.
- **Conclusions:** the 0%-cash assumption mattered little for CAGR (0.2 to 0.4 pts); a 0% risk-free Sharpe overstated every strategy by ~0.15-0.20. Vol targeting is a drawdown tool: it costs ~4 pts of CAGR and its excess-Sharpe edge over equal-weight is ~0 (0.808 vs 0.804). Default risk scaler stays VolTarget weekly, framed as risk reduction, not alpha.
- **Trial count:** 6 logged runs (one of them, cash_fix, is a measurement correction, not a model trial).
- **Status:** Accepted

## D-026 | 2026-12-20 (WRITTEN BEFORE RUNNING garch_vol)
- **Design (fixed):** per stock and walk-forward fold, fit zero-mean GARCH(1,1) (normal QMLE) on TRAIN returns only; run the variance recursion forward with fixed parameters; forecast the average variance over days t+2..t+22 (same target, rows, folds and embargo as vol_v1). Compared on identical rows using QLIKE.
- **H4:** GARCH has lower 2020 QLIKE than HAR (HAR 2020 = 1.673), because it reacts to shocks faster.
- **H5:** over the full period GARCH QLIKE lands within +/-10% of HAR (0.415 to 0.507), i.e. HAR is not clearly beaten overall.
- **Rule:** no settings changes after seeing results; variants count as new trials.
- **Status:** Pre-registered

## D-027 | 2026-12-20  (scores D-026)
- **Result (vol_forecaster / garch_v1_h21):** same 86,350 out-of-sample rows. QLIKE: naive 0.558, EWMA 0.489, HAR 0.461, GBM 0.516, GARCH 0.440 (21% better than naive). 700 GARCH fits, 17 fallbacks; median alpha 0.107, beta 0.842, persistence 0.957.
- **H4 pass** (2020: GARCH 1.561 vs HAR 1.673). **H5 pass** (GARCH 4.5% below HAR, inside +/-10%).
- **Caveats:** about 80% of GARCH's lead over HAR comes from 2020; outside 2020 they are near-tied (no model wins every year). In 2020 all fitted models under-predicted (fold-1 mean target 0.513 vs GARCH 0.357, HAR 0.384, GBM 0.362); naive was best that year (1.535). The Mean_forecast_over_target column is not a clean bias measure (ratio of noisy numbers exceeds 1 by construction); use mean forecast vs mean target instead.
- **Decision:** default vol forecast = HAR or GARCH (no clear winner; formal Diebold-Mariano/HAC test pending). A blend would be a new pre-registered trial.
- **Trial count:** 6 trials (gbm_v1, vol_v1, sizing_v1, hmm_v1, regime_sizing_v1, garch_v1); 7 MLflow runs including the cash_fix measurement correction.
- **Status:** Accepted

## D-028 | 2026-12-20
- **Decision:** Fundamentals come from SEC EDGAR "company facts" (XBRL), stored raw and untouched in data/raw/edgar/companyfacts/. A point-in-time table (data/processed/fundamentals_pit.parquet) keeps every fact with its period end and EDGAR filing date. Usable only on trading days strictly AFTER the filing date; at each date use the latest value already public (restatement-aware); tag priority lists map company-specific XBRL tags to one concept.
- **Why:** period end is not availability; restatements and tag changes create hidden lookahead. Tested in tests/test_pit_facts.py.
- **Limitations:** only 10-K/10-Q (and amendments) in USD or USD/share; Q4 standalone flows are not reported (derive as FY minus Q1-Q3 later); banks/insurers need concept-specific handling; our SEC User-Agent is set via environment variable, never committed.
- **Status:** Accepted

## D-029 | 2026-12-21 (WRITTEN BEFORE the tag fix)
- **Honest coverage (coverage_check.py):** 36 of 50 tickers have revenue, net income, assets and equity for >= 8 annual period-ends since 2015. 14 do not. The first diagnostic could not see XOM (it has no matching rows, and a groupby only shows tickers that have rows).
- **Tag decisions, by accounting meaning only (never by predictive value):**
  - equity = StockholdersEquity, falling back to StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest (total equity).
  - net_income = NetIncomeLoss, then NetIncomeLossAvailableToCommonStockholdersBasic (profit to common shareholders, used by CAT), then ProfitLoss (includes any non-controlling share, used by MA).
  - revenue adds RevenuesNetOfInterestExpense (net revenue for GS and MS).
  - Not required: operating income (banks, JNJ), total liabilities (T, VZ), diluted EPS (V). Leverage will use assets and total equity.
- **Known caveats:** for banks "revenue" means net revenue after interest expense, so cross-company comparisons of revenue-based features must be done within sector or by rank. A company that switches tags (AVGO, QCOM equity) can mix definitions over time, so the difference between the two equity definitions is measured (diagnose_gaps.py) rather than assumed small.
- **Open:** XOM has zero 10-K facts since 2015 and WFC has no usable total-revenue tag. Both need diagnosis before any fix.
- **Prediction (to score):** after the tag fix, >= 46 of 50 tickers fully covered, with the remaining gaps limited to XOM, WFC and possibly AVGO net income.
- **Status:** Pre-registered

## D-030 | 2026-12-21 (WRITTEN BEFORE the XOM and single-definition fixes)
- **Scores D-029:** predicted >= 46 of 50 covered, got 49 of 50 (held, beaten); predicted gaps only in XOM/WFC/maybe AVGO, got only XOM (held). Tests: 23 passed. 83,512 facts.
- **XOM finding:** the SEC ticker map now points XOM to ExxonMobil Holdings Corporation (CIK 2115436), whose file has only 10-Q/prospectus forms for period-ends 2024-12-31 to 2026-09-30. The long 10-K history should sit under the earlier registrant (CIK 34088, from my recollection, verified by the downloaded file). The raw XOM.json is kept untouched; the earlier registrant is stored beside it as XOM__CIK0000034088.json and the builder reads every file for a ticker.
- **Equity finding:** 29 companies report both equity definitions; 17 differ by >2% in at least one year (real non-controlling interests, small denominators, tag switches). NKE (3,754% over 2 shared year-ends) looks like a data oddity and will be inspected.
- **Decision (single definition):** for equity and net_income keep ONE tag per company for its whole history: most annual period-ends since 2015, ties go to the priority order. Revenue tags are renames of the same quantity and may chain, if the overlap check passes. Tag choice is by accounting meaning and coverage only, never by predictive value.
- **Predictions (to score):** (P1) XOM fully covered after the fix (50 of 50). (P2) XOM FY2019 net income about +14 billion and FY2020 about -22 billion (public reporting, from my recollection). (P3) WFC Revenues and RevenuesNetOfInterestExpense agree within 1% on shared year-ends. (P4) Coverage stays 50 of 50 after the single-definition rule, and AVGO and QCOM switch to the total-equity tag.
- **Status:** Pre-registered

## D-031 | 2026-12-21  (scores D-030)
- **P1 held** (50 of 50 covered), **P2 held** (XOM +14.34B FY2019, -22.44B FY2020, via predecessor registrant), **P4 held** (AVGO and QCOM equity -> total equity; also BA, DIS, LIN equity and AVGO net income -> ProfitLoss). **P3 pending** (WFC tag overlap) and the NKE equity oddity remain open until inspect_tags output is reviewed. Tests: 25 passed. Facts after the single-definition rule: 69,901.
- **Status:** Accepted

## D-032 | 2026-12-21 (WRITTEN BEFORE running fund_features or fund_forecaster)
- **Design (fixed):** five annual ratios (net_margin, roe, roa, leverage, rev_growth) built inside each 10-K (same fiscal year for numerator and denominator; roe and leverage need equity > 0; growth uses the prior-year revenue in the same filing). Point-in-time: a day uses the newest 10-K filed strictly before it; amendments of older years are ignored. Model A = gbm_v1 (price features only), model B = A plus the five fundamentals (cross-sectionally ranked per day). Same target (5-day forward return rank), folds, embargo (10 days), fixed hyperparameters and rows. Test: daily rank IC, paired difference B - A, t-stat on non-overlapping days (every 5th).
- **H6:** the paired mean-IC difference (B - A) has |t| < 2 (fundamentals do not significantly change a weekly return forecaster).
- **H7:** no single fundamental feature has |t| >= 2.6 for its own daily IC (Bonferroni threshold for five features).
- **H8 (reproducibility):** model A reproduces gbm_v1's mean IC (0.0169) within 0.001.
- **P5:** AAPL net_margin on 2020-06-30 is between 0.20 and 0.22 (FY2019: about 55.3B profit on about 260B revenue); NVDA net_margin on 2020-06-30 is between 0.24 and 0.27.
- **P6:** from 2018 onward, net_margin and roa are non-null on >= 95% of rows, roe and leverage on >= 85% (a few companies have negative equity).
- **Limitations (accepted before results):** annual (stale) data, no valuation features, no sector adjustment, parent-vs-total equity mismatch.
- **Rule:** no settings changes after seeing results; variants count as new trials. This adds trial 7 (fund_v1); the earlier six runs are gbm_v1, vol_v1, sizing_v1, hmm_v1, regime_sizing_v1 and garch_v1.
- **Status:** Pre-registered


---

📡 free trading signals — daily picks → [https://194-242-56-10.sslip.io/m/gh](https://194-242-56-10.sslip.io/m/gh)
