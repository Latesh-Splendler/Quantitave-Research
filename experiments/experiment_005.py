
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from statsmodels.stats.proportion import (
    proportion_confint,
    proportions_ztest,
)
from statsmodels.stats.multitest import multipletests


# ============================================================
# EXPERIMENT 005
# LARGE CANDLES VS ORDINARY CANDLES
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "processed" / "v75_m1.csv"

TRAIN_RATIO = 0.70
PERCENTILES = {
    "Top 10%": 0.90,
    "Top 5%": 0.95,
    "Top 1%": 0.99,
}
HORIZONS = [1, 3, 5, 10]

MIN_TICK_COUNT = 30


def load_data():
    print("\nLOADING V75 DATASET...")

    df = pd.read_csv(DATA_FILE)

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    numeric_columns = [
        "open", "high", "low", "close", "tick_count"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["timestamp"] + numeric_columns)
    df = df.sort_values("timestamp").reset_index(drop=True)

    df["complete"] = df["tick_count"] == MIN_TICK_COUNT

    # Candle body return and size.
    df["body_return"] = np.log(df["close"] / df["open"])
    df["body_size"] = df["body_return"].abs()

    # Direction: +1 bullish, -1 bearish, 0 flat.
    df["direction"] = np.sign(df["body_return"])

    print(f"Total candles: {len(df):,}")
    print(f"Complete candles: {df['complete'].sum():,}")
    print(f"Incomplete candles: {(~df['complete']).sum():,}")

    return df


def get_confidence_interval(successes, total):
    if total == 0:
        return np.nan, np.nan

    low, high = proportion_confint(
        count=successes,
        nobs=total,
        alpha=0.05,
        method="wilson",
    )

    return low * 100, high * 100


def get_non_overlapping_events(events, horizon):
    """
    Keep events whose future observation windows do not overlap
    within the same comparison group.
    """

    selected = []
    last_position = -1

    for position in sorted(events):
        if position > last_position + horizon:
            selected.append(position)
            last_position = position

    return selected


def get_event_outcomes(df, event_positions, horizon):
    """
    Measure movement from the event candle close to the
    close after the selected future horizon.

    Only accept events with complete, consecutive candles.
    """

    outcomes = []

    timestamps = df["timestamp"].tolist()
    closes = df["close"].to_numpy()
    directions = df["direction"].to_numpy()
    complete = df["complete"].to_numpy()

    for position in event_positions:

        future_position = position + horizon

        if future_position >= len(df):
            continue

        # Event candle and every future candle must be complete.
        if not complete[position:future_position + 1].all():
            continue

        # Check that every candle is exactly one minute apart.
        expected_timestamps = pd.date_range(
            start=timestamps[position],
            periods=horizon + 1,
            freq="1min",
        )

        actual_timestamps = timestamps[
            position:future_position + 1
        ]

        if list(actual_timestamps) != list(expected_timestamps):
            continue

        direction = directions[position]

        if direction == 0:
            continue

        future_return = np.log(
            closes[future_position] / closes[position]
        )

        # Positive = continuation.
        # Negative = reversal.
        directional_return = direction * future_return

        outcomes.append(directional_return)

    return np.array(outcomes, dtype=float)


def analyse_group(df, positions, horizon):
    """
    Apply non-overlap filtering and calculate group statistics.
    """

    selected = get_non_overlapping_events(positions, horizon)

    outcomes = get_event_outcomes(
        df,
        selected,
        horizon,
    )

    if len(outcomes) == 0:
        return None

    continuation = outcomes > 0
    reversals = outcomes < 0

    continuation_count = int(continuation.sum())
    total = len(outcomes)

    ci_low, ci_high = get_confidence_interval(
        continuation_count,
        total,
    )

    return {
        "n": total,
        "continuation": continuation_count / total,
        "reversal": reversals.sum() / total,
        "mean": outcomes.mean(),
        "median": np.median(outcomes),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "outcomes": outcomes,
    }


def format_percent(value):
    if pd.isna(value):
        return "N/A"

    return f"{value * 100:.2f}%"


def run_experiment():

    df = load_data()

    if len(df) < 100:
        raise ValueError("Not enough data to run this experiment.")

    # --------------------------------------------------------
    # CHRONOLOGICAL TRAIN / TEST SPLIT
    # --------------------------------------------------------

    split_position = int(len(df) * TRAIN_RATIO)

    train = df.iloc[:split_position].copy()

    print("\n" + "=" * 75)
    print("CHRONOLOGICAL DATA SPLIT")
    print("=" * 75)

    print(f"Training candles: {len(train):,}")
    print(f"Testing candles:  {len(df) - split_position:,}")

    print(
        "Training period:",
        df.iloc[0]["timestamp"],
        "to",
        df.iloc[split_position - 1]["timestamp"],
    )

    print(
        "Testing period: ",
        df.iloc[split_position]["timestamp"],
        "to",
        df.iloc[-1]["timestamp"],
    )

    # Thresholds are calculated using training data only.
    training_sizes = train.loc[
        train["complete"] & (train["direction"] != 0),
        "body_size",
    ]

    thresholds = {}

    for label, quantile in PERCENTILES.items():
        thresholds[label] = training_sizes.quantile(quantile)

    print("\n" + "=" * 75)
    print("LARGE CANDLE THRESHOLDS")
    print("=" * 75)

    for label, threshold in thresholds.items():
        print(f"{label}: {threshold:.8f}")

    # --------------------------------------------------------
    # HELD-OUT TEST DATA
    # --------------------------------------------------------

    test_positions = np.arange(split_position, len(df))

    test_complete = (
        df["complete"].to_numpy()
        & (df["direction"].to_numpy() != 0)
    )

    results = []

    # --------------------------------------------------------
    # TEST EACH LARGE CANDLE THRESHOLD
    # --------------------------------------------------------

    for threshold_label, threshold in thresholds.items():

        print("\n\n" + "#" * 75)
        print(f"TESTING {threshold_label.upper()} LARGE CANDLES")
        print("#" * 75)

        body_sizes = df["body_size"].to_numpy()
        directions = df["direction"].to_numpy()

        large_mask = body_sizes >= threshold

        groups = {
            "Large Bullish": (
                test_positions[
                    test_complete[test_positions]
                    & large_mask[test_positions]
                    & (directions[test_positions] == 1)
                ]
            ),
            "Ordinary Bullish": (
                test_positions[
                    test_complete[test_positions]
                    & (~large_mask[test_positions])
                    & (directions[test_positions] == 1)
                ]
            ),
            "Large Bearish": (
                test_positions[
                    test_complete[test_positions]
                    & large_mask[test_positions]
                    & (directions[test_positions] == -1)
                ]
            ),
            "Ordinary Bearish": (
                test_positions[
                    test_complete[test_positions]
                    & (~large_mask[test_positions])
                    & (directions[test_positions] == -1)
                ]
            ),
        }

        for group_name, positions in groups.items():
            print(f"{group_name}: {len(positions):,} candidate events")

        # ----------------------------------------------------
        # COMPARE LARGE VS ORDINARY CANDLES
        # ----------------------------------------------------

        comparisons = [
            ("Bullish", "Large Bullish", "Ordinary Bullish"),
            ("Bearish", "Large Bearish", "Ordinary Bearish"),
        ]

        for direction_label, large_name, ordinary_name in comparisons:

            for horizon in HORIZONS:

                large_result = analyse_group(
                    df,
                    groups[large_name],
                    horizon,
                )

                ordinary_result = analyse_group(
                    df,
                    groups[ordinary_name],
                    horizon,
                )

                if large_result is None or ordinary_result is None:
                    print(
                        f"\n{direction_label} | {horizon} min: "
                        "Insufficient valid observations."
                    )
                    continue

                # Difference in continuation probabilities.
                rate_difference = (
                    large_result["continuation"]
                    - ordinary_result["continuation"]
                )

                # Two-proportion test.
                count = np.array([
                    int(round(
                        large_result["continuation"] * large_result["n"]
                    )),
                    int(round(
                        ordinary_result["continuation"]
                        * ordinary_result["n"]
                    )),
                ])

                sample_sizes = np.array([
                    large_result["n"],
                    ordinary_result["n"],
                ])

                _, rate_p_value = proportions_ztest(
                    count,
                    sample_sizes,
                )

                # Welch's t-test for mean directional returns.
                _, mean_p_value = ttest_ind(
                    large_result["outcomes"],
                    ordinary_result["outcomes"],
                    equal_var=False,
                )

                results.append({
                    "threshold": threshold_label,
                    "direction": direction_label,
                    "horizon": horizon,
                    "large_n": large_result["n"],
                    "ordinary_n": ordinary_result["n"],
                    "large_cont": large_result["continuation"],
                    "ordinary_cont": ordinary_result["continuation"],
                    "large_ci_low": large_result["ci_low"],
                    "large_ci_high": large_result["ci_high"],
                    "ordinary_ci_low": ordinary_result["ci_low"],
                    "ordinary_ci_high": ordinary_result["ci_high"],
                    "rate_diff": rate_difference,
                    "large_mean": large_result["mean"],
                    "ordinary_mean": ordinary_result["mean"],
                    "mean_diff": (
                        large_result["mean"] - ordinary_result["mean"]
                    ),
                    "large_median": large_result["median"],
                    "ordinary_median": ordinary_result["median"],
                    "rate_p": rate_p_value,
                    "mean_p": mean_p_value,
                })

                print("\n" + "-" * 75)
                print(
                    f"{direction_label.upper()} | "
                    f"{horizon}-MINUTE HORIZON"
                )
                print("-" * 75)

                print(
                    f"Large candles:    n={large_result['n']:,} | "
                    f"Continuation={format_percent(large_result['continuation'])}"
                )

                print(
                    f"Ordinary candles: n={ordinary_result['n']:,} | "
                    f"Continuation={format_percent(ordinary_result['continuation'])}"
                )

                print(
                    "Large continuation 95% CI: "
                    f"{large_result['ci_low']:.2f}% - "
                    f"{large_result['ci_high']:.2f}%"
                )

                print(
                    "Ordinary continuation 95% CI: "
                    f"{ordinary_result['ci_low']:.2f}% - "
                    f"{ordinary_result['ci_high']:.2f}%"
                )

                print(
                    f"Continuation difference: "
                    f"{rate_difference * 100:+.2f} percentage points"
                )

                print(
                    f"Mean directional return - large: "
                    f"{large_result['mean']:+.8f}"
                )

                print(
                    f"Mean directional return - ordinary: "
                    f"{ordinary_result['mean']:+.8f}"
                )

                print(
                    f"Mean return difference: "
                    f"{large_result['mean'] - ordinary_result['mean']:+.8f}"
                )

                print(
                    f"Median return - large: "
                    f"{large_result['median']:+.8f}"
                )

                print(
                    f"Median return - ordinary: "
                    f"{ordinary_result['median']:+.8f}"
                )

                print(f"Rate test p-value: {rate_p_value:.6f}")
                print(f"Mean test p-value: {mean_p_value:.6f}")

    # --------------------------------------------------------
    # MULTIPLE-TESTING CORRECTION
    # --------------------------------------------------------

    if not results:
        print("\nNo valid comparisons were produced.")
        return

    results_df = pd.DataFrame(results)

    results_df["rate_p_adjusted"] = multipletests(
        results_df["rate_p"],
        method="fdr_bh",
    )[1]

    results_df["mean_p_adjusted"] = multipletests(
        results_df["mean_p"],
        method="fdr_bh",
    )[1]

    results_df["rate_significant"] = (
        results_df["rate_p_adjusted"] < 0.05
    )

    results_df["mean_significant"] = (
        results_df["mean_p_adjusted"] < 0.05
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n\n" + "=" * 90)
    print("EXPERIMENT 005: FINAL SUMMARY")
    print("=" * 90)

    display_columns = [
        "threshold",
        "direction",
        "horizon",
        "large_n",
        "ordinary_n",
        "rate_diff",
        "mean_diff",
        "rate_p_adjusted",
        "mean_p_adjusted",
    ]

    summary = results_df[display_columns].copy()

    summary["rate_diff"] *= 100

    print(
        summary.to_string(
            index=False,
            formatters={
                "rate_diff": lambda x: f"{x:+.2f} pp",
                "mean_diff": lambda x: f"{x:+.8f}",
                "rate_p_adjusted": lambda x: f"{x:.6f}",
                "mean_p_adjusted": lambda x: f"{x:.6f}",
            },
        )
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    output_dir = BASE_DIR / "experiments" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "experiment_005_results.csv"

    results_df.to_csv(output_file, index=False)

    print("\n" + "=" * 75)
    print("RESEARCH COMPLETE")
    print("=" * 75)

    print(f"Results saved to:\n{output_file}")

    print("\nIMPORTANT:")
    print("- This is a statistical comparison, not a trading strategy.")
    print("- P-values are adjusted for multiple comparisons.")
    print("- Statistical significance does not prove a profitable edge.")
    print("- Spread, execution costs and out-of-sample replication remain untested.")


if __name__ == "__main__":
    run_experiment()
