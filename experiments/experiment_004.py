
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "processed" / "v75_m1.csv"

RESULTS_DIR = BASE_DIR / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PERCENTILES = [0.90, 0.95, 0.99]

HORIZONS = [1, 3, 5, 10]


# ==========================================
# LOAD DATA
# ==========================================

print("\nLOADING V75 DATASET...")

df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])

df = df.sort_values("timestamp").reset_index(drop=True)

for column in ["open", "high", "low", "close", "tick_count"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df = df.dropna(
    subset=["timestamp", "open", "high", "low", "close", "tick_count"]
).reset_index(drop=True)

# Candle direction and candle size.
df["return"] = np.log(df["close"] / df["open"])
df["body_size"] = df["return"].abs()

# Require complete candles.
df["complete"] = df["tick_count"] == 30

# Verify consecutive timestamps.
df["consecutive"] = (
    df["timestamp"].diff() == pd.Timedelta(minutes=1)
)

print("\nDataset loaded.")
print(f"Total candles: {len(df):,}")
print(f"Complete candles: {df['complete'].sum():,}")


# ==========================================
# DEFINE FUTURE MOVEMENT
# ==========================================

results = []

for percentile in PERCENTILES:

    threshold = df.loc[
        df["complete"], "body_size"
    ].quantile(percentile)

    large_mask = (
        (df["body_size"] >= threshold)
        & df["complete"]
    )

    large_indices = np.flatnonzero(large_mask.to_numpy())

    print("\n" + "=" * 65)
    print(f"TESTING TOP {(1 - percentile) * 100:.0f}% LARGE CANDLES")
    print("=" * 65)

    print(f"Movement threshold: {threshold:.8f}")
    print(f"Large candle count: {len(large_indices):,}")

    for direction, direction_name in [
        (1, "Bullish"),
        (-1, "Bearish")
    ]:

        selected = []

        for i in large_indices:

            # Skip flat candles.
            candle_direction = np.sign(df.loc[i, "return"])

            if candle_direction != direction:
                continue

            # Exclude incomplete or interrupted sequences.
            if i + max(HORIZONS) >= len(df):
                continue

            if not df.loc[i, "complete"]:
                continue

            future_rows = df.iloc[
                i + 1:i + max(HORIZONS) + 1
            ]

            if not future_rows["complete"].all():
                continue

            if not future_rows["consecutive"].all():
                continue

            selected.append(i)

        print(f"\n{direction_name} large candles: {len(selected):,}")

        for horizon in HORIZONS:

            continuations = []
            reversals = []
            signed_returns = []

            for i in selected:

                current_close = df.loc[i, "close"]

                future_close = df.loc[
                    i + horizon, "close"
                ]

                future_return = np.log(
                    future_close / current_close
                )

                directional_return = (
                    direction * future_return
                )

                signed_returns.append(directional_return)

                if directional_return > 0:
                    continuations.append(1)

                elif directional_return < 0:
                    reversals.append(1)

            n = len(signed_returns)

            if n == 0:
                continue

            continuation_rate = (
                len(continuations) / n
            )

            reversal_rate = (
                len(reversals) / n
            )

            mean_movement = np.mean(signed_returns)

            median_movement = np.median(signed_returns)

            results.append({
                "percentile": percentile,
                "direction": direction_name,
                "horizon_minutes": horizon,
                "observations": n,
                "continuation_rate": continuation_rate,
                "reversal_rate": reversal_rate,
                "mean_directional_return": mean_movement,
                "median_directional_return": median_movement
            })

            print(f"\nHorizon: {horizon} minute(s)")
            print(f"Observations: {n:,}")
            print(f"Continuation: {continuation_rate:.2%}")
            print(f"Reversal: {reversal_rate:.2%}")
            print(f"Mean directional return: {mean_movement:.8f}")
            print(f"Median directional return: {median_movement:.8f}")


# ==========================================
# SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

output_file = (
    RESULTS_DIR / "experiment_004_large_candle_behavior.csv"
)

results_df.to_csv(output_file, index=False)


# ==========================================
# VISUALIZE CONTINUATION
# ==========================================

if not results_df.empty:

    for percentile in PERCENTILES:

        subset = results_df[
            results_df["percentile"] == percentile
        ]

        plt.figure(figsize=(11, 6))

        for direction in ["Bullish", "Bearish"]:

            direction_data = subset[
                subset["direction"] == direction
            ]

            if not direction_data.empty:

                plt.plot(
                    direction_data["horizon_minutes"],
                    direction_data["continuation_rate"] * 100,
                    marker="o",
                    label=direction
                )

        plt.axhline(
            50,
            linestyle="--",
            label="50% reference"
        )

        plt.title(
            f"Continuation After Large Candles "
            f"({(1 - percentile) * 100:.0f}% Threshold)"
        )

        plt.xlabel("Minutes after large candle")
        plt.ylabel("Continuation probability (%)")

        plt.xticks(HORIZONS)
        plt.ylim(0, 100)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR /
            f"experiment_004_continuation_{int(percentile * 100)}.png",
            dpi=150
        )

        plt.close()


# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("EXPERIMENT 004 COMPLETED")
print("=" * 65)

print(f"\nResults saved to: {output_file}")

print("\nInterpretation guide:")
print("Continuation above 50%: possible momentum.")
print("Continuation below 50%: possible reversal.")
print("Check mean and median directional returns too.")
print("Compare against unconditional baseline probabilities.")
print("Do not treat these results as proof of a trading edge.")
