
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_FILE = BASE_DIR / "data" / "raw" / "v75_ticks.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def process_ticks():

    df = pd.read_csv(RAW_FILE)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True
    )

    df["price"] = pd.to_numeric(
        df["price"], errors="coerce"
    )

    df = df.dropna(subset=["timestamp", "price"])
    df = df.sort_values("timestamp")

    df = df.set_index("timestamp")

    # Calculate tick-level returns.
    df["tick_return"] = np.log(
        df["price"] / df["price"].shift(1)
    )

    # Build one-minute OHLC candles.
    candles = df["price"].resample("1min").ohlc()

    candles["tick_count"] = (
        df["price"].resample("1min").count()
    )

    candles["return"] = np.log(
        candles["close"] / candles["close"].shift(1)
    )

    candles["range"] = candles["high"] - candles["low"]

    candles = candles.dropna(subset=["open", "close"])

    output = PROCESSED_DIR / "v75_m1.csv"
    candles.to_csv(output)

    print("\nPROCESSING COMPLETE")
    print(f"M1 candles: {len(candles):,}")
    print(f"Saved to: {output}")

    print("\nDataset preview:")
    print(candles.head())

    return candles


if __name__ == "__main__":
    process_ticks()
