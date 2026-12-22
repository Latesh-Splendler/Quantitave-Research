
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "processed" / "v75_m1.csv"

RESULTS_DIR = BASE_DIR / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MAX_LAG = 30


# ==========================================
# LOAD DATA
# ==========================================

print("\nLOADING V75 DATASET...")

df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])

df = df.sort_values("timestamp").reset_index(drop=True)

df["return"] = pd.to_numeric(df["return"], errors="coerce")

returns = df["return"].dropna()

# Absolute returns represent movement magnitude.
absolute_returns = returns.abs()

# Squared returns are another volatility proxy.
squared_returns = returns ** 2


# ==========================================
# DATA QUALITY CHECK
# ==========================================

print("\n" + "=" * 55)
print("EXPERIMENT 002: DATA QUALITY")
print("=" * 55)

print(f"Total candles: {len(df):,}")
print(f"Valid returns: {len(returns):,}")

print("\nTick counts below 30:")

incomplete = df[df["tick_count"] < 30]

print(f"Number of candles: {len(incomplete)}")

if not incomplete.empty:
    print(incomplete[["timestamp", "tick_count"]].to_string(index=False))

print("\nTick-count completeness:")
print(f"30 ticks: {(df['tick_count'] == 30).sum():,}")
print(f"Below 30 ticks: {(df['tick_count'] < 30).sum():,}")


# ==========================================
# RETURN AUTOCORRELATION
# ==========================================

print("\n" + "=" * 55)
print("EXPERIMENT 003: RETURN AUTOCORRELATION")
print("=" * 55)

return_acf = [
    returns.autocorr(lag=lag)
    for lag in range(1, MAX_LAG + 1)
]

for lag, value in enumerate(return_acf, start=1):
    print(f"Lag {lag:02d}: {value:.6f}")

# Ljung-Box test checks whether several autocorrelations
# are jointly different from zero.

lb_returns = acorr_ljungbox(
    returns,
    lags=[5, 10, 20, 30],
    return_df=True
)

print("\nLjung-Box test on returns:")
print(lb_returns)


# ==========================================
# VOLATILITY AUTOCORRELATION
# ==========================================

print("\n" + "=" * 55)
print("EXPERIMENT 004: VOLATILITY CLUSTERING")
print("=" * 55)

abs_acf = [
    absolute_returns.autocorr(lag=lag)
    for lag in range(1, MAX_LAG + 1)
]

sq_acf = [
    squared_returns.autocorr(lag=lag)
    for lag in range(1, MAX_LAG + 1)
]

print("\nAbsolute-return autocorrelation:")

for lag, value in enumerate(abs_acf, start=1):
    print(f"Lag {lag:02d}: {value:.6f}")

print("\nSquared-return autocorrelation:")

for lag, value in enumerate(sq_acf, start=1):
    print(f"Lag {lag:02d}: {value:.6f}")

lb_volatility = acorr_ljungbox(
    absolute_returns,
    lags=[5, 10, 20, 30],
    return_df=True
)

print("\nLjung-Box test on absolute returns:")
print(lb_volatility)


# ==========================================
# LARGE MOVEMENT FOLLOWED BY LARGE MOVEMENT
# ==========================================

print("\n" + "=" * 55)
print("EXPERIMENT 005: LARGE MOVEMENT PERSISTENCE")
print("=" * 55)

threshold = absolute_returns.quantile(0.90)

large_movement = (absolute_returns >= threshold).astype(int)

next_large_movement = large_movement.shift(-1)

valid = pd.DataFrame({
    "current_large": large_movement,
    "next_large": next_large_movement
}).dropna()

large_follow_probability = (
    valid.loc[valid["current_large"] == 1, "next_large"].mean()
)

overall_probability = valid["next_large"].mean()

print(f"90th percentile threshold: {threshold:.8f}")

print(
    "Probability of another large movement "
    f"after a large movement: {large_follow_probability:.4%}"
)

print(
    "Overall probability of a large movement: "
    f"{overall_probability:.4%}"
)

print(
    "Difference: "
    f"{large_follow_probability - overall_probability:.4%}"
)


# ==========================================
# CHART 1: RETURN AUTOCORRELATION
# ==========================================

plt.figure(figsize=(12, 6))

plot_acf(returns, lags=MAX_LAG, zero=False)

plt.title("V75 M1 Return Autocorrelation")
plt.xlabel("Lag (minutes)")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "return_autocorrelation.png",
    dpi=150
)

plt.close()


# ==========================================
# CHART 2: VOLATILITY AUTOCORRELATION
# ==========================================

plt.figure(figsize=(12, 6))

plot_acf(absolute_returns, lags=MAX_LAG, zero=False)

plt.title("V75 M1 Absolute Return Autocorrelation")
plt.xlabel("Lag (minutes)")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "volatility_autocorrelation.png",
    dpi=150
)

plt.close()


# ==========================================
# CHART 3: SQUARED RETURN AUTOCORRELATION
# ==========================================

plt.figure(figsize=(12, 6))

plot_acf(squared_returns, lags=MAX_LAG, zero=False)

plt.title("V75 M1 Squared Return Autocorrelation")
plt.xlabel("Lag (minutes)")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "squared_return_autocorrelation.png",
    dpi=150
)

plt.close()


# ==========================================
# SAVE RESULTS
# ==========================================

summary = pd.DataFrame({
    "lag": range(1, MAX_LAG + 1),
    "return_autocorrelation": return_acf,
    "absolute_return_autocorrelation": abs_acf,
    "squared_return_autocorrelation": sq_acf
})

summary.to_csv(
    RESULTS_DIR / "experiment_002_autocorrelation.csv",
    index=False
)


# ==========================================
# COMPLETION
# ==========================================

print("\n" + "=" * 55)
print("EXPERIMENT 002 COMPLETED")
print("=" * 55)

print(f"\nCharts and results saved in: {RESULTS_DIR}")
