# free signals: https://194-242-56-10.sslip.io/m/gh
﻿# %% [markdown]
# # 01 - EDA on daily prices (research only, not financial advice)
# Run from the repo root so paths resolve.

# %% setup
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml

ROOT = Path.cwd()
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

cfg = yaml.safe_load(open(ROOT / "configs" / "universe.yaml"))
order = [t for ts in cfg["tickers"].values() for t in ts]

df = pd.read_parquet(ROOT / "data" / "raw" / "prices_daily.parquet")
px = df.pivot(index="date", columns="ticker", values="adj_close")[order]
px.index = pd.to_datetime(px.index)
ret = np.log(px).diff().dropna()          # daily log returns, 50 columns
print(px.shape, ret.shape)

# %% Q1: how did prices evolve? (rebased to 100, log scale)
pick = ["NVDA", "TSLA", "AAPL", "XOM", "INTC", "BRK-B"]
(px[pick] / px[pick].iloc[0] * 100).plot(logy=True, figsize=(10, 5),
    title="Adjusted price, rebased to 100 (log scale)")
plt.savefig(FIG / "01_prices_rebased.png", dpi=120, bbox_inches="tight")
plt.show()

# %% Q2: are returns normally distributed?
pooled = ret.stack()
mu, sd = pooled.mean(), pooled.std()
x = np.linspace(-0.15, 0.15, 400)
pdf = np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

plt.figure(figsize=(10, 5))
plt.hist(pooled.clip(-0.15, 0.15), bins=200, density=True, alpha=0.6, label="actual returns")
plt.plot(x, pdf, "r", label="normal with same mean/std")
plt.yscale("log"); plt.legend(); plt.title("Daily log returns vs a normal curve (log y-axis)")
plt.savefig(FIG / "02_return_distribution.png", dpi=120, bbox_inches="tight")
plt.show()

print(f"skew: {pooled.skew():.2f}   excess kurtosis: {pooled.kurt():.2f}  (normal = 0)")
print(f"days beyond 3 std: {(abs(pooled - mu) > 3 * sd).mean():.4%}   (normal predicts 0.27%)")

# %% Q3: does volatility cluster?
ew = ret.mean(axis=1)                      # equal-weight portfolio return
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
(ew.rolling(21).std() * np.sqrt(252)).plot(ax=ax[0], title="21-day annualised volatility (equal-weight)")
lags = range(1, 21)
w = 0.4
ax[1].bar([l - w / 2 for l in lags], [ew.autocorr(l) for l in lags], w, label="returns")
ax[1].bar([l + w / 2 for l in lags], [ew.abs().autocorr(l) for l in lags], w, label="|returns|")
ax[1].legend(); ax[1].set_title("Autocorrelation by lag")
plt.savefig(FIG / "03_volatility_clustering.png", dpi=120, bbox_inches="tight")
plt.show()

# %% Q4: how correlated are the stocks, and does that change in crises?
corr = ret.corr()
plt.figure(figsize=(10, 9))
plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
plt.xticks(range(50), corr.columns, rotation=90, fontsize=7)
plt.yticks(range(50), corr.columns, fontsize=7)
plt.colorbar(); plt.title("Correlation of daily returns (grouped by sector)")
plt.savefig(FIG / "04_correlation_heatmap.png", dpi=120, bbox_inches="tight")
plt.show()

def avg_corr(w):
    c = w.corr().values
    return c[np.triu_indices_from(c, k=1)].mean()

dates = ret.index[60::5]
roll = pd.Series([avg_corr(ret.loc[:d].tail(60)) for d in dates], index=dates)
roll.plot(figsize=(10, 4), title="Average pairwise correlation (rolling 60 days)")
plt.savefig(FIG / "05_rolling_correlation.png", dpi=120, bbox_inches="tight")
plt.show()
print(f"average pairwise correlation overall: {avg_corr(ret):.2f}")
