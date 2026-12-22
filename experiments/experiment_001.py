
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = (
    BASE_DIR / "data" / "processed" / "v75_m1.csv"
)

OUTPUT_DIR = BASE_DIR / "experiments" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATA
# ==========================================

print("\nLOADING V75 DATASET...")

df = pd.read_csv(
    DATA_FILE,
    parse_dates=["timestamp"]
)

df = df.sort_values("timestamp")

df["return"] = pd.to_numeric(
    df["return"], errors="coerce"
)

returns = df["return"].dropna()

if len(returns) < 100:
    raise ValueError("Insufficient observations.")


# ==========================================
# EXPERIMENT 1: DATA QUALITY
# ==========================================

print("\n" + "=" * 55)
print("EXPERIMENT 001: DATA QUALITY")
print("=" * 55)

print(f"Total candles: {len(df):,}")
print(f"Valid returns: {len(returns):,}")

print(f"First timestamp: {df['timestamp'].min()}")
print(f"Last timestamp: {df['timestamp'].max()}")

print(f"Missing OHLC values: {df[['open', 'high', 'low', 'close']].isna().any(axis=1).sum()}")

print(f"Missing tick counts: {df['tick_count'].isna().sum()}")

print("\nTick count distribution:")
print(df["tick_count"].describe())

print("\nMost common tick counts:")
print(df["tick_count"].value_counts().head(10))

# Check missing minute intervals.
time_diffs = df["timestamp"].diff()

print(
    "\nIntervals longer than one minute:",
    (time_diffs > pd.Timedelta(minutes=1)).sum()
)


# ==========================================
# EXPERIMENT 2: RETURN DISTRIBUTION
# ==========================================

print("\n" + "=" * 55)
print("EXPERIMENT 002: RETURN DISTRIBUTION")
print("=" * 55)

up = (returns > 0).sum()
down = (returns < 0).sum()
flat = (returns == 0).sum()

total = len(returns)

print(f"\nUp candles: {up:,} ({up / total * 100:.2f}%)")
print(f"Down candles: {down:,} ({down / total * 100:.2f}%)")
print(f"Flat candles: {flat:,} ({flat / total * 100:.2f}%)")

print(f"\nMean return: {returns.mean():.8f}")
print(f"Median return: {returns.median():.8f}")

print(f"Standard deviation: {returns.std():.8f}")

print(f"Skewness: {stats.skew(returns):.4f}")

print(
    f"Excess kurtosis: "
    f"{stats.kurtosis(returns, fisher=True):.4f}"
)


# ==========================================
# EXPERIMENT 3: RETURN QUANTILES
# ==========================================

print("\n" + "=" * 55)
print("EXPERIMENT 003: RETURN QUANTILES")
print("=" * 55)

quantiles = returns.quantile([
    0.001,
    0.01,
    0.05,
    0.25,
    0.50,
    0.75,
    0.95,
    0.99,
    0.999
])

print(quantiles)


# ==========================================
# EXPERIMENT 4: EXTREME MOVEMENTS
# ==========================================

print("\n" + "=" * 55)
print("EXPERIMENT 004: EXTREME MOVEMENTS")
print("=" * 55)

mean = returns.mean()
std = returns.std()

z_scores = (returns - mean) / std

for threshold in [1, 1.5, 2, 3]:

    count = (z_scores.abs() > threshold).sum()

    percentage = count / total * 100

    print(
        f"Movements above {threshold} SD: "
        f"{count:,} ({percentage:.3f}%)"
    )


# ==========================================
# EXPERIMENT 5: NORMALITY TEST
# ==========================================

print("\n" + "=" * 55)
print("EXPERIMENT 005: NORMALITY TEST")
print("=" * 55)

# Jarque-Bera test.
jb_stat, jb_pvalue = stats.jarque_bera(returns)

print(f"Jarque-Bera statistic: {jb_stat:.4f}")
print(f"Jarque-Bera p-value: {jb_pvalue:.8g}")

if jb_pvalue < 0.05:
    print("Result: Reject normality at the 5% level.")
else:
    print("Result: Do not reject normality at the 5% level.")


# ==========================================
# EXPERIMENT 6: VISUALIZATIONS
# ==========================================

print("\nGENERATING RESEARCH CHARTS...")

# Return histogram.
plt.figure(figsize=(11, 6))

plt.hist(
    returns,
    bins=100,
    density=True,
    alpha=0.7
)

plt.title("V75 M1 Return Distribution")
plt.xlabel("Log return")
plt.ylabel("Density")

plt.savefig(
    OUTPUT_DIR / "return_distribution.png",
    dpi=150
)

plt.close()


# Return distribution versus normal distribution.
plt.figure(figsize=(11, 6))

x = np.linspace(
    returns.quantile(0.001),
    returns.quantile(0.999),
    500
)

plt.hist(
    returns,
    bins=100,
    density=True,
    alpha=0.5,
    label="Actual V75 returns"
)

plt.plot(
    x,
    stats.norm.pdf(x, mean, std),
    label="Normal distribution"
)

plt.title("V75 Returns vs Normal Distribution")
plt.xlabel("Log return")
plt.ylabel("Density")
plt.legend()

plt.savefig(
    OUTPUT_DIR / "normal_comparison.png",
    dpi=150
)

plt.close()


# Absolute returns over time.
plt.figure(figsize=(12, 5))

plt.plot(
    df["timestamp"],
    df["return"].abs()
)

plt.title("V75 Absolute M1 Returns Over Time")
plt.xlabel("Time")
plt.ylabel("Absolute return")

plt.savefig(
    OUTPUT_DIR / "absolute_returns.png",
    dpi=150
)

plt.close()


# ==========================================
# SAVE SUMMARY
# ==========================================

summary = {
    "total_candles": len(df),
    "valid_returns": total,
    "up_percentage": up / total * 100,
    "down_percentage": down / total * 100,
    "flat_percentage": flat / total * 100,
    "mean_return": returns.mean(),
    "median_return": returns.median(),
    "standard_deviation": returns.std(),
    "skewness": stats.skew(returns),
    "excess_kurtosis": stats.kurtosis(returns),
    "jarque_bera_pvalue": jb_pvalue
}

pd.Series(summary).to_csv(
    OUTPUT_DIR / "experiment_001_summary.csv"
)

print("\n" + "=" * 55)
print("EXPERIMENT 001 COMPLETED")
print("=" * 55)

print("\nCharts saved in:")
print(OUTPUT_DIR)

print("\nSummary:")
for key, value in summary.items():
    print(f"{key}: {value}")
