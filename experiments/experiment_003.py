
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.stats.proportion import proportion_confint


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data" / "processed" / "v75_m1.csv"

RESULTS_DIR = BASE_DIR / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MAX_STREAK = 5


# ==========================================
# LOAD DATA
# ==========================================

print("\nLOADING V75 DATASET...")

df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])

df = df.sort_values("timestamp").reset_index(drop=True)

df["close"] = pd.to_numeric(df["close"], errors="coerce")
df["tick_count"] = pd.to_numeric(df["tick_count"], errors="coerce")

df["return"] = np.log(df["close"] / df["close"].shift(1))

df = df.dropna(subset=["timestamp", "close", "return", "tick_count"])

df["direction"] = np.sign(df["return"])

timestamps = df["timestamp"].to_numpy()
directions = df["direction"].to_numpy()
complete = (df["tick_count"].to_numpy() == 30)

# Baseline probability, using complete candles only.
# A return also depends on the previous candle's close.
baseline_mask = (
    complete[1:]
    & complete[:-1]
    & (directions[1:] != 0)
)

baseline_up = np.mean(directions[1:][baseline_mask] > 0)

print("\n" + "=" * 60)
print("EXPERIMENT 003: CONSECUTIVE CANDLE BEHAVIOUR")
print("=" * 60)

print(f"Total candles: {len(df):,}")
print(f"Complete candles: {complete.sum():,}")
print(f"Baseline bullish probability: {baseline_up:.4%}")
print(f"Baseline bearish probability: {1 - baseline_up:.4%}")


# ==========================================
# ANALYSE CONSECUTIVE CANDLES
# ==========================================

results = []

for streak_length in range(1, MAX_STREAK + 1):

    for streak_direction, label in [(1, "Bullish"), (-1, "Bearish")]:

        total = 0
        continuations = 0
        reversals = 0

        # j is the index of the candle AFTER the streak.
        for j in range(streak_length + 1, len(df)):

            # Include the candle before the streak because
            # the first streak return depends on its close.
            start = j - streak_length - 1

            window = np.arange(start, j + 1)

            # Require complete candles throughout the window.
            if not complete[window].all():
                continue

            # Require consecutive one-minute timestamps.
            window_times = pd.to_datetime(timestamps[window])

            time_differences = (
                window_times[1:] - window_times[:-1]
            )

            if not (time_differences == pd.Timedelta(minutes=1)).all():
                continue

            previous_directions = directions[j - streak_length:j]

            # All preceding candles must have the same direction.
            if not np.all(previous_directions == streak_direction):
                continue

            next_direction = directions[j]

            if next_direction == 0:
                continue

            total += 1

            if next_direction == streak_direction:
                continuations += 1
            else:
                reversals += 1

        continuation_rate = (
            continuations / total if total else np.nan
        )

        reversal_rate = (
            reversals / total if total else np.nan
        )

        if total:
            ci_low, ci_high = proportion_confint(
                continuations,
                total,
                method="wilson"
            )
        else:
            ci_low, ci_high = np.nan, np.nan

        results.append({
            "streak_length": streak_length,
            "streak_direction": label,
            "observations": total,
            "continuations": continuations,
            "reversals": reversals,
            "continuation_rate": continuation_rate,
            "reversal_rate": reversal_rate,
            "ci_lower": ci_low,
            "ci_upper": ci_high
        })


# ==========================================
# DISPLAY RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("CONTINUATION AND REVERSAL RESULTS")
print("=" * 60)

for _, row in results_df.iterrows():

    print(f"\n{int(row['streak_length'])} consecutive "
          f"{row['streak_direction']} candles")

    print(f"Observations: {int(row['observations']):,}")
    print(f"Continuation: {row['continuation_rate']:.4%}")
    print(f"Reversal: {row['reversal_rate']:.4%}")

    print(
        "95% Wilson confidence interval for continuation: "
        f"{row['ci_lower']:.4%} to {row['ci_upper']:.4%}"
    )


# ==========================================
# SAVE RESULTS
# ==========================================

output_file = RESULTS_DIR / "experiment_003_candle_sequences.csv"

results_df.to_csv(output_file, index=False)


# ==========================================
# VISUALIZE RESULTS
# ==========================================

plt.figure(figsize=(11, 6))

for direction in ["Bullish", "Bearish"]:

    subset = results_df[
        results_df["streak_direction"] == direction
    ]

    plt.plot(
        subset["streak_length"],
        subset["continuation_rate"] * 100,
        marker="o",
        label=direction
    )

plt.axhline(
    50,
    linestyle="--",
    label="50% reference"
)

plt.xlabel("Number of consecutive candles")
plt.ylabel("Continuation probability (%)")
plt.title("V75: Continuation After Consecutive Candles")

plt.xticks(range(1, MAX_STREAK + 1))
plt.ylim(0, 100)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "experiment_003_candle_sequences.png",
    dpi=150
)

plt.close()


# ==========================================
# COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("EXPERIMENT 003 COMPLETED")
print("=" * 60)

print(f"\nCSV saved to: {output_file}")

print(
    "\nChart saved to: "
    f"{RESULTS_DIR / 'experiment_003_candle_sequences.png'}"
)

print("\nRemember: These are exploratory statistics,")
print("not proof of a profitable trading strategy.")
